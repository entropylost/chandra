use std::ops::Deref;

use keter::graph::CommandTreeView;
use yesod::rand::r2;
use yesod::utils::{dispatch2, dispatch4};

use super::*;
use crate::utils::sample_bounce;

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(default)]
pub struct PtConfig {
    pub samples_per_pixel: u32,
    pub bounce_chunks: u32,
    pub max_bounces: u32,
    pub min_ray_count: u32,
    pub accurate: bool,
}
impl PtConfig {
    pub fn single_bounce() -> Self {
        Self {
            samples_per_pixel: 16,
            bounce_chunks: 1,
            max_bounces: 1,
            min_ray_count: 0,
            accurate: false,
        }
    }
}
impl Default for PtConfig {
    fn default() -> Self {
        Self {
            samples_per_pixel: 16,
            bounce_chunks: 4,
            max_bounces: 64,
            min_ray_count: 128,
            accurate: false,
        }
    }
}

#[derive(Debug, Clone, Copy, Value)]
#[repr(C)]
pub struct Ray {
    origin_pixel_index: u32,
    radiance: Radiance,
    transmission: Vec3<f32>,
    pos: Vec3<f32>,
    dir: Vec3<f32>,
}

pub struct PtData {
    total_radiance: Tex2d<Vec4<f32>>,
    ray_radiance: Buffer<Radiance>,
    intermediate_rays: [Buffer<Ray>; 2],
    next_ray: Singleton<u32>,
    config: PtConfig,
}
impl Deref for PtData {
    type Target = PtConfig;
    fn deref(&self) -> &Self::Target {
        &self.config
    }
}

impl PtData {
    pub fn new(core: &CoreData, config: PtConfig) -> Self {
        let num_rays = (core.num_pixels() * config.samples_per_pixel) as usize;
        Self {
            total_radiance: DEVICE.create_tex2d(
                PixelStorage::Float4,
                core.screen_size().x,
                core.screen_size().y,
                1,
            ),
            ray_radiance: DEVICE
                .create_buffer_from_fn(num_rays, |_| Vec3::splat(f32::NEG_INFINITY)),
            intermediate_rays: std::array::from_fn(|_| DEVICE.create_buffer(num_rays)),
            next_ray: Singleton::new(0),
            config,
        }
    }
    pub fn init_trace(&self, core: &CoreData, tick: u32) -> Node {
        (
            self.next_ray.write_host(0),
            dispatch2(
                [
                    core.screen_size().x,
                    core.screen_size().y,
                    self.samples_per_pixel,
                ],
                &(tick * self.max_bounces),
                &self.intermediate_rays[0],
                track!(|tick, rays: BufferVar<Ray>| {
                    // TODO: This currently doesn't antialias.
                    let pixel = dispatch_id().xy();

                    let normal = core.read_normal(pixel);
                    let pos = if self.accurate {
                        core.get_world_pos_accurate(pixel)
                    } else {
                        core.get_world_pos(pixel)
                    };

                    let i = dispatch_id().z;
                    let index = core.pixel_to_linear(pixel) * self.samples_per_pixel + i;
                    let dir = sample_bounce(
                        normal,
                        (r2(tick * self.samples_per_pixel + i) + pcg3df(pixel.extend(968)).xy())
                            .fract(),
                    );
                    rays.write(
                        self.next_ray.atomic().fetch_add(1),
                        Ray::from_comps_expr(RayComps {
                            origin_pixel_index: index,
                            radiance: Vec3::splat_expr(0.0),
                            transmission: Vec3::splat_expr(1.0),
                            pos,
                            dir,
                        }),
                    );
                }),
            )
            .name("Begin"),
        )
            .into_node()
    }
    pub fn run_trace(&mut self, commands: &mut CommandTreeView, core: &CoreData, tick: u32) {
        for current_bounce in (0..self.max_bounces).step_by(self.bounce_chunks as usize) {
            commands.execute();
            let num_rays = self.next_ray.read_blocking();
            println!("Bounce {}, {} rays remaining", current_bounce, num_rays);
            if num_rays <= self.min_ray_count {
                return;
            }
            *commands += self.next_ray.write_host(0);
            *commands += dispatch4(
                [num_rays, 1, 1],
                &(tick * self.max_bounces + current_bounce),
                &self.intermediate_rays[0],
                &self.intermediate_rays[1],
                &(self.max_bounces - current_bounce - 1),
                track!(|tick, rays, out_rays, last_bounce| {
                    let index = dispatch_id().x;
                    let ray = rays.read(index).var();
                    let terminated = false.var();
                    for i in 0..self.bounce_chunks {
                        let hit = if self.accurate {
                            core.world.trace_accurate(**ray.pos, **ray.dir)
                        } else {
                            core.world.trace(**ray.pos, **ray.dir)
                        };
                        *ray.radiance +=
                            ray.transmission * core.get_radiance(None, **ray.dir, hit, true);
                        if i >= last_bounce || hit.miss() {
                            *terminated = true;
                            break;
                        }
                        let diffuse = core.world.get_diffuse(hit);

                        // russian roulette
                        let keep_prob = diffuse.reduce_max();
                        let rng = pcg3df(Vec3::expr(index, tick + i, 372));
                        if rng.x > keep_prob {
                            *terminated = true;
                            break;
                        }
                        *ray.transmission *= diffuse / keep_prob;

                        let hit_data = core.world.get_hit_data(hit, **ray.dir);
                        *ray.pos = if self.accurate {
                            hit_data.position
                        } else {
                            hit_data.offset_position
                        };
                        *ray.dir = sample_bounce(hit_data.normal, rng.yz());
                    }
                    if terminated {
                        // honestly could just do this at every step but it's a little messier.
                        self.ray_radiance
                            .write(ray.origin_pixel_index, ray.radiance);
                    } else {
                        out_rays.write(self.next_ray.atomic().fetch_add(1), ray);
                    }
                }),
            )
            .name(format!("Bounce {}", current_bounce));
            let [x, y] = &mut self.intermediate_rays;
            std::mem::swap(x, y);
        }
    }
    pub fn finish_trace(&self, core: &CoreData) -> Node {
        // could do warp-wide accumulate but I really don't want to bother.
        dispatch0(
            core.screen_dispatch_size(),
            track!(|| {
                let pixel = dispatch_id().xy();
                let total_radiance = Vec3::splat(0.0f32).var();
                let valid_rays = 0_u32.var();
                for i in 0..self.samples_per_pixel {
                    let index = core.pixel_to_linear(pixel) * self.samples_per_pixel + i;
                    let radiance = self.ray_radiance.read(index);
                    if radiance.is_finite().all() {
                        *total_radiance += radiance;
                        *valid_rays += 1;
                    }
                    self.ray_radiance
                        .write(index, Vec3::splat(f32::NEG_INFINITY));
                }
                let total_radiance = total_radiance / valid_rays.cast_f32();
                self.total_radiance.write(
                    pixel,
                    self.total_radiance.read(pixel) + total_radiance.extend(1.0),
                );
            }),
        )
        .name("Finish")
    }
    // when camera moves
    pub fn reset(&self, core: &CoreData) -> Node {
        dispatch0(
            core.screen_dispatch_size(),
            track!(|| {
                self.total_radiance
                    .write(dispatch_id().xy(), Vec4::splat(0.0))
            }),
        )
    }
    #[tracked]
    pub fn get_radiance(&self, pixel: Expr<Vec2<u32>>) -> Expr<Vec3<f32>> {
        let radiance = self.total_radiance.read(pixel);
        radiance.xyz() / radiance.w
    }
}
