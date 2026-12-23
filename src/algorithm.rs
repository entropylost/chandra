use std::collections::HashMap;
use std::path::PathBuf;

use keter::bindless::{BINDLESS, Tex2dHandle};
use keter::graph::Node;
use keter::lang::types::shared::Shared;
use keter::lang::types::vector::{Vec2, Vec3, Vec4};
use keter::prelude::*;
use serde::Deserialize;
use yesod::camera::View;
use yesod::device_println;
use yesod::direction::{DirectionEncoder, EquirectangularEncoder, SphericalEncoder};
use yesod::rand::pcg3df;
use yesod::utils::{dispatch0, dispatch1, memo};

use crate::algorithm::rc::RcData;
use crate::cache::{Fluence, Probe, Radiance};

#[cfg(not(feature = "voxel"))]
type World = crate::world::TriangleWorld;
#[cfg(not(feature = "voxel"))]
type Hit = keter::rtx::SurfaceHit;
#[cfg(feature = "voxel")]
type World = crate::world::VoxelWorld;
#[cfg(feature = "voxel")]
type Hit = keter::rtx::CommittedHit;

// Z-up to Y-up
fn default_transform() -> glam::Mat3 {
    glam::Mat3::from_cols_array(&[0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0])
}

fn default_scale() -> f32 {
    1.0
}

#[derive(Debug, Clone, Deserialize)]
pub struct TriangleWorldData {
    pub path: PathBuf,
    #[serde(default = "default_transform")]
    pub transform: glam::Mat3,
    #[serde(default = "default_scale")]
    pub scale: f32,
    #[serde(default)]
    pub material_override: Option<glam::Vec3>,
}

#[derive(Debug, Clone, Copy, Deserialize)]
pub struct SunData {
    pub dir: glam::Vec3,
    pub color: glam::Vec3,
}

#[derive(Debug, Clone, Deserialize)]
pub struct WorldData {
    pub world: TriangleWorldData,
    pub envmap: PathBuf,
    pub envmap_scale: f32,
    #[serde(default)]
    pub sun: Option<SunData>,
    #[serde(default)]
    pub custom_emitters: HashMap<u32, glam::Vec3>,
}

#[derive(Debug, Clone, Copy)]
pub struct Sun {
    pub dir: Vec3<f32>,
    pub color: Vec3<f32>,
}

pub struct CoreData {
    pub world: World,
    pub view: Singleton<View>,
    pub depth: Tex2dHandle<f32>,
    pub world_pos_original: Tex2d<Vec3<f32>>,
    pub world_pos_offset: Tex2d<Vec3<f32>>,
    pub normal: Tex2d<Vec2<f32>>,
    pub hit: Buffer<Hit>,

    pub sun: Option<Sun>,
    pub environment: Tex2dHandle<Vec4<f32>>,
    pub environment_scale: f32,
    pub custom_emitters: Vec<(u32, Vec3<f32>)>,
}
impl CoreData {
    pub fn new(
        [width, height]: [u32; 2],
        WorldData {
            world,
            envmap,
            envmap_scale,
            sun,
            custom_emitters,
        }: WorldData,
    ) -> Self {
        #[cfg(not(feature = "voxel"))]
        let world = World::load(
            &world.path,
            world.transform * world.scale,
            world.material_override.map(Into::into),
        );
        #[cfg(feature = "voxel")]
        let world = World::load(world.path.to_str().unwrap());
        let envmap = image::open(&envmap)
            .unwrap_or_else(|e| panic!("Failed to load envmap {}: {e}", envmap.display()))
            .to_rgb32f();
        let sun = sun.map(|sun| Sun {
            dir: sun.dir.normalize().into(),
            color: sun.color.into(),
        });
        let custom_emitters = custom_emitters
            .into_iter()
            .map(|(i, color)| (i, color.into()))
            .collect();

        let depth = DEVICE.create_tex2d::<f32>(PixelStorage::Float1, width, height, 1);
        let depth = BINDLESS.push_tex2d(
            depth,
            Sampler {
                filter: SamplerFilter::LinearLinear,
                address: SamplerAddress::Edge,
            },
        );
        let environment =
            DEVICE.create_tex2d(PixelStorage::Float4, envmap.width(), envmap.height(), 1);
        let envmap = envmap
            .pixels()
            .map(|p| Vec4::new(p[0], p[1], p[2], 1.0))
            .collect::<Vec<_>>();
        environment.copy_from_vec(envmap).execute_blocking();
        let environment = BINDLESS.push_tex2d(
            environment,
            Sampler {
                filter: SamplerFilter::LinearLinear,
                address: SamplerAddress::Repeat,
            },
        );
        BINDLESS.update();
        // is the compression worth it?
        Self {
            world,
            view: Singleton::new_uninit(),
            depth,
            world_pos_original: DEVICE.create_tex2d::<Vec3<f32>>(
                PixelStorage::Float4,
                width,
                height,
                1,
            ),
            world_pos_offset: DEVICE.create_tex2d::<Vec3<f32>>(
                PixelStorage::Float4,
                width,
                height,
                1,
            ),
            normal: DEVICE.create_tex2d::<Vec2<f32>>(PixelStorage::Short2, width, height, 1),
            hit: DEVICE.create_buffer::<Hit>(width as usize * height as usize),
            sun,
            environment,
            environment_scale: envmap_scale,
            custom_emitters,
        }
    }
    pub fn screen_size(&self) -> Vec2<u32> {
        Vec2::new(self.normal.width(), self.normal.height())
    }
    pub fn screen_dispatch_size(&self) -> [u32; 3] {
        [self.normal.width(), self.normal.height(), 1]
    }
    pub fn num_pixels(&self) -> u32 {
        self.normal.width() * self.normal.height()
    }
    #[tracked]
    pub fn get_emission(
        &self,
        rc: Option<&RcData>,
        dir: Expr<Vec3<f32>>,
        hit: Expr<Hit>,
        accurate: bool,
    ) -> Expr<Radiance> {
        // this is kinda redundant? if second bouncing the hit data is acquired elsewhere.
        let hit_data = self.world.get_hit_data(hit, dir);
        let pos = hit_data.offset_position;
        let normal = hit_data.normal;
        let radiance = Vec3::splat(0.0_f32).var();

        // No sun means no shadow rays are emitted at all.
        if let Some(sun) = self.sun {
            let weight = normal.dot(sun.dir);
            if weight > 0.0 {
                if accurate {
                    *radiance += self
                        .world
                        .trace_accurate(pos, sun.dir.expr())
                        .valid()
                        .select(Vec3::splat_expr(0.0_f32), sun.color.expr())
                        * weight;
                } else {
                    *radiance += self
                        .world
                        .trace_any(pos, sun.dir.expr())
                        .select(Vec3::splat_expr(0.0_f32), sun.color.expr())
                        * weight;
                }
            }
        }
        if let Some(rc) = rc {
            *radiance += rc.sample_secondary(pos, normal);
        }

        for (emitter_inst, emitter_color) in self.custom_emitters.iter() {
            if hit.inst == *emitter_inst {
                *radiance += *emitter_color;
            }
        }

        radiance * self.world.get_diffuse(hit)
    }
    #[tracked]
    pub fn get_radiance(
        &self,
        rc: Option<&RcData>,
        dir: Expr<Vec3<f32>>,
        hit: Expr<Hit>,
        accurate: bool,
    ) -> Expr<Radiance> {
        if hit.miss() {
            self.get_environment(dir)
        } else {
            self.get_emission(rc, dir, hit, accurate)
        }
    }
    #[tracked]
    pub fn get_environment(&self, dir: Expr<Vec3<f32>>) -> Expr<Radiance> {
        let uv = EquirectangularEncoder::encode(dir);
        self.environment.var().sample(uv).xyz() * self.environment_scale
    }
    #[tracked]
    pub fn get_fluence(
        &self,
        rc: Option<&RcData>,
        dir: Expr<Vec3<f32>>,
        hit: Expr<Hit>,
        infinite: Expr<bool>,
    ) -> Expr<Fluence> {
        if hit.miss() {
            if infinite {
                self.get_environment(dir).extend(0.0)
            } else {
                Vec3::splat_expr(0.0_f32).extend(1.0)
            }
        } else {
            self.get_emission(rc, dir, hit, false).extend(0.0)
        }
    }
    #[tracked]
    pub fn get_world_pos(&self, pixel: Expr<Vec2<u32>>) -> Expr<Vec3<f32>> {
        let output = self.world_pos_offset.read(pixel);
        if !output.x.is_finite() {
            return;
        }
        output
    }
    #[tracked]
    pub fn get_world_pos_accurate(&self, pixel: Expr<Vec2<u32>>) -> Expr<Vec3<f32>> {
        let output = self.world_pos_original.read(pixel);
        if !output.x.is_finite() {
            return;
        }
        output
    }
    #[tracked]
    pub fn read_normal(&self, pixel: Expr<Vec2<u32>>) -> Expr<Vec3<f32>> {
        SphericalEncoder::decode(self.normal.read(pixel))
    }
    /*#[tracked]
    pub fn read_normal_smooth(&self, pixel: Expr<Vec2<u32>>) -> Expr<Vec3<f32>> {
        let hit = self.hit.read(self.pixel_to_linear(pixel));
        self.world.get_normal(hit)
    }*/
    #[tracked]
    pub fn read_depth(&self, pixel: Expr<Vec2<u32>>) -> Expr<f32> {
        // could use hit.committed_ray_t instead
        self.depth.read(pixel)
    }
    #[tracked]
    pub fn pixel_to_linear(&self, pixel: Expr<Vec2<u32>>) -> Expr<u32> {
        pixel.y * self.screen_size().x + pixel.x
    }
    pub fn compute_gbuffer(&self) -> Node {
        dispatch0(
            self.screen_dispatch_size(),
            track!(|| {
                set_block_size([8, 8, 1]);
                let pixel = dispatch_id().xy();
                let view = self.view.read();
                let ray_dir = view.ray_dir(pixel.cast_f32() + 0.5).normalize();

                let hit = self.world.trace(view.pos, ray_dir);
                if hit.miss() {
                    // TODO: Use infinity instead of being braindead.
                    self.depth.write(pixel, 0.0);
                    self.world_pos_original
                        .write(pixel, Vec3::splat(f32::INFINITY));
                    self.world_pos_offset
                        .write(pixel, Vec3::splat(f32::INFINITY));
                    return;
                }
                self.depth.write(pixel, hit.committed_ray_t);
                let hit_data = self.world.get_hit_data(hit, ray_dir);
                self.normal
                    .write(pixel, SphericalEncoder::encode(hit_data.normal));
                self.world_pos_original.write(pixel, hit_data.position);
                self.world_pos_offset.write(pixel, hit_data.offset_position);
                self.hit.write(self.pixel_to_linear(pixel), hit);
            }),
        )
        .name("Compute G-Buffer")
    }
}

pub mod ddgi;
pub mod pt;
pub mod rc;
pub mod splat;
pub mod trace;
