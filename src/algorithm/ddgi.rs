use std::f32::consts::TAU;
use std::ops::Deref;
use std::sync::atomic::{AtomicU32, Ordering};

use keter::bindless::Tex3dHandle;
use keter::lang::types::vector::Mat3;
use keter::runtime::{AsKernelArg, KernelArg};
use yesod::direction::OctahedralEncoder;
use yesod::rand::pcg3df;
use yesod::shapes::intersect_aabb;
use yesod::utils::{cross_matrix, outer_product_3, spherical_fibonacci};

use super::*;
use crate::utils::{draw_sphere, from_linear_expr, index_to_corner};

pub struct DdgiConfig {
    pub origin: Vec3<f32>,
    pub spacing: Vec3<f32>,
    pub probe_dims: Vec3<u32>,
    pub rays_per_probe: u32,
    pub irradiance_resolution: u32,
    pub distance_resolution: u32,
    pub hysteresis: f32,
    pub shadow_bias: f32,
    pub max_distance: f32,
    pub multibounce: bool,
}
impl Default for DdgiConfig {
    fn default() -> Self {
        Self {
            origin: Vec3::new(-160.0, 0.0, -160.0),
            spacing: Vec3::splat(10.0),
            probe_dims: Vec3::new(32, 32, 16),
            rays_per_probe: 128,
            irradiance_resolution: 8,
            distance_resolution: 16,
            hysteresis: 0.97,
            shadow_bias: 0.3,
            max_distance: 10000.0,
            multibounce: false,
        }
    }
}
impl DdgiConfig {
    pub fn probe_irradiance_size(&self) -> Vec3<u32> {
        Vec3::new(
            self.irradiance_resolution + 2,
            self.irradiance_resolution + 2,
            1,
        )
    }
    pub fn probe_distance_size(&self) -> Vec3<u32> {
        Vec3::new(
            self.distance_resolution + 2,
            self.distance_resolution + 2,
            1,
        )
    }
    pub fn num_probes(&self) -> u32 {
        self.probe_dims.x * self.probe_dims.y * self.probe_dims.z
    }
    pub fn min_spacing(&self) -> f32 {
        self.spacing.x.min(self.spacing.y).min(self.spacing.z)
    }
}

#[tracked]
fn random_rotation(rand: Expr<Vec3<f32>>) -> Expr<Mat3> {
    let dir = SphericalEncoder::decode(rand.xy());
    let angle = rand.z * TAU;
    let (asin, acos) = angle.sin_cos();
    acos * Mat3::identity().expr()
        + asin * cross_matrix(dir)
        + (1.0 - acos) * outer_product_3(dir, dir)
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Value)]
pub struct Ray {
    pub dir: Vec2<f32>,
    pub distance: f32,
    pub hit_backface: bool,
    pub radiance: Radiance,
}
const _: fn() = || {
    let _ = std::mem::transmute::<Ray, [f32; 8]>;
};

pub struct DdgiData {
    pub ray_data: Buffer<Ray>,
    pub probe_offsets: Tex3d<Vec3<f32>>,
    pub irradiance: Tex3dHandle<Radiance>,
    pub distance: Tex3dHandle<Vec2<f32>>,
    pub probe_used: Tex3d<bool>,
    // Set by `query_irradiance` and merged into `probe_used` at the start of `trace_rays`,
    // so probes marked mid-trace (from multibounce) aren't splatted from untraced rays.
    pub probe_requested: Tex3d<bool>,
    pub num_probes_used: Singleton<u32>,
    config: DdgiConfig,
    // Kernels are cached per instance, since they capture its buffers and config.
    id: u32,
}
impl Deref for DdgiData {
    type Target = DdgiConfig;
    fn deref(&self) -> &Self::Target {
        &self.config
    }
}
static NEXT_ID: AtomicU32 = AtomicU32::new(0);

impl DdgiData {
    pub fn new(config: DdgiConfig) -> Self {
        let ray_data =
            DEVICE.create_buffer::<Ray>((config.num_probes() * config.rays_per_probe) as usize);
        let probe_offsets = DEVICE.create_tex3d::<Vec3<f32>>(
            PixelStorage::Float4,
            config.probe_dims.x,
            config.probe_dims.y,
            config.probe_dims.z,
            1,
        );
        let irradiance_size = config.irradiance_resolution + 2;
        let distance_size = config.distance_resolution + 2;
        let irradiance = DEVICE.create_tex3d::<Radiance>(
            PixelStorage::Float4,
            config.probe_dims.x * irradiance_size,
            config.probe_dims.y * irradiance_size,
            config.probe_dims.z,
            1,
        );
        let distance = DEVICE.create_tex3d::<Vec2<f32>>(
            PixelStorage::Float4,
            config.probe_dims.x * distance_size,
            config.probe_dims.y * distance_size,
            config.probe_dims.z,
            1,
        );
        let irradiance = BINDLESS.push_tex3d(
            irradiance,
            Sampler {
                filter: SamplerFilter::LinearPoint,
                address: SamplerAddress::Edge,
            },
        );
        let distance = BINDLESS.push_tex3d(
            distance,
            Sampler {
                filter: SamplerFilter::LinearPoint,
                address: SamplerAddress::Edge,
            },
        );
        BINDLESS.update();
        let probe_used = DEVICE.create_tex3d::<bool>(
            PixelStorage::Byte1,
            config.probe_dims.x,
            config.probe_dims.y,
            config.probe_dims.z,
            1,
        );
        let probe_requested = DEVICE.create_tex3d::<bool>(
            PixelStorage::Byte1,
            config.probe_dims.x,
            config.probe_dims.y,
            config.probe_dims.z,
            1,
        );
        Self {
            config,
            ray_data,
            probe_offsets,
            irradiance,
            distance,
            probe_used,
            probe_requested,
            num_probes_used: Singleton::new(0),
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
        }
    }
    fn dispatch0<T: Fn()>(&self, x: T, size: [u32; 3]) -> Command<'static, 'static> {
        memo(self.id, || DEVICE.create_kernel_async::<fn()>(&x)).dispatch_async(size)
    }
    fn dispatch1<S0: KernelArg + AsKernelArg<Output = S0> + 'static, T: Fn(S0::Parameter)>(
        &self,
        x: T,
        size: [u32; 3],
        arg0: S0,
    ) -> Command<'static, 'static> {
        memo(self.id, || DEVICE.create_kernel_async::<fn(S0)>(&x)).dispatch_async(size, &arg0)
    }
    pub fn draw_probes(&self, core: &CoreData, target: &Tex2d<Vec4<f32>>) -> NodeConfigs<'static> {
        self.dispatch0(
            track!(|| {
                let probe = dispatch_id();
                let probe_pos =
                    self.probe_to_world(probe.cast_f32()) + self.probe_offsets.read(probe);
                let probe_size = self.spacing.expr().reduce_min() * 0.03;

                let view = core.view.read();

                let pixel = view.project(probe_pos);
                let depth = core.read_depth(pixel.cast_u32());
                let probe_depth = (probe_pos - view.pos).length();
                if probe_depth > depth {
                    return;
                }

                draw_sphere(probe_pos, probe_size, view, |pixel| {
                    target.write(pixel, Vec4::new(1.0, 0.0, 0.0, 1.0));
                });
            }),
            self.probe_dims.into(),
        )
        .debug("DDGI Draw Probes")
    }
    #[tracked]
    fn world_to_probe(&self, world_pos: Expr<Vec3<f32>>) -> Expr<Vec3<f32>> {
        (world_pos - self.origin) / self.spacing
    }
    #[tracked]
    fn probe_to_world(&self, probe_pos: Expr<Vec3<f32>>) -> Expr<Vec3<f32>> {
        probe_pos * self.spacing + self.origin
    }
    #[tracked]
    pub fn sample_distance(&self, probe: Expr<Vec3<u32>>, dir: Expr<Vec2<f32>>) -> Expr<Vec2<f32>> {
        let offset = (probe * self.probe_distance_size()).cast_f32();
        let uv = dir * self.distance_resolution as f32 + 1.0;
        self.distance
            .var()
            .sample((offset + uv.extend(0.5)) / self.distance.size().expr().cast_f32())
            .xy()
    }
    #[tracked]
    pub fn sample_irradiance(
        &self,
        probe: Expr<Vec3<u32>>,
        dir: Expr<Vec2<f32>>,
    ) -> Expr<Radiance> {
        let offset = (probe * self.probe_irradiance_size()).cast_f32();
        let uv = dir * self.irradiance_resolution as f32 + 1.0;
        self.irradiance
            .var()
            .sample((offset + uv.extend(0.5)) / self.irradiance.size().expr().cast_f32())
            .xyz()
    }
    // https://github.com/NVIDIAGameWorks/RTXGI-DDGI/blob/f33e496ca31b3f0eec1c4e2cbaa8bb620e337fa6/rtxgi-sdk/shaders/ddgi/Irradiance.hlsl#L25
    #[tracked]
    pub fn query_irradiance(
        &self,
        pos: Expr<Vec3<f32>>,
        normal: Expr<Vec3<f32>>,
        // facing away from the point
        camera_dir: Expr<Vec3<f32>>,
    ) -> Expr<Radiance> {
        let normal_bias = 0.2f32 * 0.75 * self.min_spacing() * self.shadow_bias;
        let camera_bias = 0.8f32 * 0.75 * self.min_spacing() * self.shadow_bias;
        let bias = normal * normal_bias + camera_dir * camera_bias;
        let biased_pos = pos + bias;
        let probe_pos = self.world_to_probe(biased_pos);
        let is_oob = (probe_pos <= 0.0).any()
            || (probe_pos >= self.probe_dims.expr().cast_f32() - 1.001).any();
        let base_probe = probe_pos.cast_u32();
        let alpha = probe_pos.fract();

        let total_irradiance = Vec4::splat(0.0f32).var();

        if is_oob {
            *total_irradiance = Vec4::new(3.6339993, 3.6684604, 3.5874016, 1.0);
            // *total_irradiance = Vec4::new(1.0, 0.0, 0.0, 1.0);
        } else {
            for i in 0_u32..8_u32 {
                let adj_probe_offset = index_to_corner(i);
                let adj_probe = base_probe + adj_probe_offset;

                self.probe_requested.write(adj_probe, true);

                let adj_probe_pos =
                    self.probe_to_world(adj_probe.cast_f32()) + self.probe_offsets.read(adj_probe);

                let pos_to_adj = (adj_probe_pos - pos).normalize();
                let biased_pos_to_adj = (adj_probe_pos - biased_pos).normalize();
                let dist_to_adj = (adj_probe_pos - biased_pos).length();

                let weight = 1.0_f32.var();

                let trilinear =
                    keter::max(0.001, (adj_probe_offset == 1).select(alpha, 1.0 - alpha));
                let trilinear_weight = trilinear.reduce_prod();
                let wrap_shading = 0.5 + 0.5 * camera_dir.dot(pos_to_adj);
                *weight *= wrap_shading.sqr() + 0.2;

                let distance =
                    self.sample_distance(adj_probe, OctahedralEncoder::encode(-biased_pos_to_adj));

                let variance = (distance.y - distance.x.sqr()).abs();
                if dist_to_adj > distance.x {
                    let v = dist_to_adj - distance.x;
                    let chebyshev_weight = variance / (variance + v.sqr());
                    let chebyshev_weight = chebyshev_weight.cube();
                    *weight *= chebyshev_weight;
                }
                *weight = keter::max(0.000001, weight);

                let crush_threshold = 0.2f32;
                if weight < crush_threshold {
                    *weight *= weight.sqr() / crush_threshold.powi(2);
                }

                *weight *= trilinear_weight;

                let irradiance =
                    self.sample_irradiance(adj_probe, OctahedralEncoder::encode(normal));

                *total_irradiance += irradiance.sqrt().extend(1.0) * weight;
            }
        }
        let irradiance = total_irradiance.xyz() / total_irradiance.w;
        irradiance.sqr()
    }
    fn update_probes_used(&self) -> NodeConfigs<'static> {
        self.dispatch0(
            track!(|| {
                if self.probe_requested.read(dispatch_id()) {
                    self.probe_used.write(dispatch_id(), true);
                    self.probe_requested.write(dispatch_id(), false);
                }
            }),
            self.probe_dims.into(),
        )
        .debug("DDGI Update Probes Used")
    }
    pub fn trace_rays(&self, core: &CoreData, tick: u32) -> NodeConfigs<'static> {
        let trace = self
            .dispatch1(
                track!(|tick| {
                    let probe_index = dispatch_id().x;
                    if !self
                        .probe_used
                        .read(from_linear_expr(probe_index, self.probe_dims))
                    {
                        return;
                    }
                    let ray_index = dispatch_id().y;
                    let rand = pcg3df(Vec3::expr(probe_index, tick, 173));
                    let rot = random_rotation(rand);
                    let dir = rot * spherical_fibonacci(ray_index, self.rays_per_probe.expr());
                    let origin = self
                        .probe_to_world(from_linear_expr(probe_index, self.probe_dims).cast_f32())
                        + self
                            .probe_offsets
                            .read(from_linear_expr(probe_index, self.probe_dims));
                    let hit = core.world.trace(origin, dir);
                    let encoded_dir = OctahedralEncoder::encode(dir);
                    let ray = if hit.miss() {
                        Ray::from_comps_expr(RayComps {
                            dir: encoded_dir,
                            distance: self.max_distance.expr(),
                            hit_backface: false.expr(),
                            radiance: core.get_environment(dir),
                        })
                    } else {
                        let normal = core.world.get_normal_oriented(hit);
                        let hit_backface = normal.dot(dir) > 0.0;
                        let radiance = if hit_backface {
                            Vec3::splat_expr(0.0)
                        } else {
                            let hit_pos = origin + dir * hit.committed_ray_t;
                            let emission = core.get_emission(None, hit_pos, hit, dir);
                            if self.multibounce {
                                emission
                                    + self.query_irradiance(hit_pos, normal, -dir)
                                        * core.world.get_diffuse(hit)
                            } else {
                                emission
                            }
                        };
                        let distance = if hit_backface {
                            0.2 * hit.committed_ray_t
                        } else {
                            hit.committed_ray_t
                        };
                        Ray::from_comps_expr(RayComps {
                            dir: encoded_dir,
                            distance,
                            hit_backface,
                            radiance,
                        })
                    };
                    self.ray_data
                        .write(probe_index * self.rays_per_probe + ray_index, ray);
                }),
                [self.num_probes(), self.rays_per_probe, 1],
                tick,
            )
            .debug("DDGI Trace Rays");
        (self.update_probes_used(), trace).chain()
    }
    pub fn splat_irradiance(&self) -> NodeConfigs<'static> {
        self.dispatch0(
            track!(|| {
                set_block_size([1, 8, 8]);
                let probe_index = dispatch_id().x;
                let probe_pos = from_linear_expr(probe_index, self.probe_dims);
                if !self.probe_used.read(probe_pos) {
                    return;
                }
                let local_pos = dispatch_id().yz();
                let texture_index =
                    probe_pos * self.probe_irradiance_size() + (local_pos + 1).extend(0);
                let previous_irradiance = self.irradiance.read(texture_index);
                let irradiance = Vec4::splat(0.0f32).var();
                let direction = OctahedralEncoder::decode(
                    (local_pos.cast_f32() + 0.5) / self.irradiance_resolution as f32,
                );
                for ray_index in 0..self.rays_per_probe {
                    let ray = self
                        .ray_data
                        .read(probe_index * self.rays_per_probe + ray_index);
                    let weight = direction.dot(OctahedralEncoder::decode(ray.dir));
                    if weight > 0.0 {
                        *irradiance += ray.radiance.extend(1.0) * weight;
                    }
                }
                let irradiance = irradiance.xyz() / irradiance.w;
                let irradiance = irradiance.lerp(previous_irradiance, self.hysteresis);
                self.irradiance.write(texture_index, irradiance);
            }),
            [
                self.num_probes(),
                self.irradiance_resolution,
                self.irradiance_resolution,
            ],
        )
        .debug("DDGI Splat Irradiance")
    }
    pub fn splat_distance(&self) -> NodeConfigs<'static> {
        self.dispatch0(
            track!(|| {
                set_block_size([1, 8, 8]);
                let probe_index = dispatch_id().x;
                let probe_pos = from_linear_expr(probe_index, self.probe_dims);
                if !self.probe_used.read(probe_pos) {
                    return;
                }
                let local_pos = dispatch_id().yz();
                let texture_index =
                    probe_pos * self.probe_distance_size() + (local_pos + 1).extend(0);
                let previous_distance = self.distance.read(texture_index);
                let distance = Vec3::splat(0.0f32).var();
                let direction = OctahedralEncoder::decode(
                    (local_pos.cast_f32() + 0.5) / self.distance_resolution as f32,
                );
                for ray_index in 0..self.rays_per_probe {
                    let ray = self
                        .ray_data
                        .read(probe_index * self.rays_per_probe + ray_index);
                    let weight = direction.dot(OctahedralEncoder::decode(ray.dir));
                    let ray_distance = keter::min(ray.distance, self.spacing.expr().length() * 1.5);
                    if weight > 0.0 {
                        let weight = weight.sqr();
                        *distance += Vec3::expr(ray_distance, ray_distance.sqr(), 1.0) * weight;
                    }
                }
                let distance = distance.xy() / distance.z;
                let distance = distance.lerp(previous_distance, self.hysteresis);
                self.distance.write(texture_index, distance);
            }),
            [
                self.num_probes(),
                self.distance_resolution,
                self.distance_resolution,
            ],
        )
        .debug("DDGI Splat Distance")
    }
    pub fn copy_borders(&self) -> NodeConfigs<'static> {
        (
            self.dispatch0(
                track!(|| {
                    set_block_size([1, 8, 4]);
                    self.copy_borders_raw(false);
                }),
                [self.num_probes(), self.irradiance_resolution, 4],
            )
            .debug("DDGI Copy Irradiance Borders"),
            self.dispatch0(
                track!(|| {
                    set_block_size([1, 16, 4]);
                    self.copy_borders_raw(true);
                }),
                [self.num_probes(), self.distance_resolution, 4],
            )
            .debug("DDGI Copy Distance Borders"),
            self.dispatch0(
                track!(|| {
                    set_block_size([8, 4, 1]);
                    let probe_index = dispatch_id().x;
                    let probe_pos = from_linear_expr(probe_index, self.probe_dims);
                    if !self.probe_used.read(probe_pos) {
                        return;
                    }
                    let corner = Vec2::expr(dispatch_id().y % 2, dispatch_id().y / 2);
                    // Irradiance
                    let write_pos = corner * (self.irradiance_resolution + 1);
                    let read_pos = (1 - corner) * (self.irradiance_resolution - 1) + 1;
                    let value = self
                        .irradiance
                        .read(probe_pos * self.probe_irradiance_size() + read_pos.extend(0));
                    self.irradiance.write(
                        probe_pos * self.probe_irradiance_size() + write_pos.extend(0),
                        value,
                    );
                    // Distance
                    let write_pos = corner * (self.distance_resolution + 1);
                    let read_pos = (1 - corner) * (self.distance_resolution - 1) + 1;
                    let value = self
                        .distance
                        .read(probe_pos * self.probe_distance_size() + read_pos.extend(0));
                    self.distance.write(
                        probe_pos * self.probe_distance_size() + write_pos.extend(0),
                        value,
                    );
                }),
                [self.num_probes(), 4, 1],
            )
            .debug("DDGI Copy Corners"),
        )
            .into_node_configs()
    }
    #[tracked]
    fn copy_borders_raw(&self, is_distance: bool) {
        let size = if is_distance {
            self.probe_distance_size()
        } else {
            self.probe_irradiance_size()
        };
        let res = if is_distance {
            self.distance_resolution
        } else {
            self.irradiance_resolution
        };

        let probe_index = dispatch_id().x;
        let probe_pos = from_linear_expr(probe_index, self.probe_dims);
        if !self.probe_used.read(probe_pos) {
            return;
        }
        let texture_offset = probe_pos * size;

        let write_index = dispatch_id().y + 1;
        let read_index = res + 1 - write_index;
        let side = dispatch_id().z;
        let near = side % 2 == 0;
        let write_pos = Vec2::expr(
            write_index,
            if near { 0_u32.expr() } else { (res + 1).expr() },
        );
        let read_pos = Vec2::expr(read_index, if near { 1_u32.expr() } else { res.expr() });
        let horiz = side / 2 == 0;
        let write_pos = if horiz { write_pos } else { write_pos.yx() };
        let read_pos = if horiz { read_pos } else { read_pos.yx() };
        if is_distance {
            let value = self.distance.read(texture_offset + read_pos.extend(0));
            self.distance
                .write(texture_offset + write_pos.extend(0), value);
        } else {
            let value = self.irradiance.read(texture_offset + read_pos.extend(0));
            self.irradiance
                .write(texture_offset + write_pos.extend(0), value);
        }
    }
    #[tracked]
    pub fn adjust_probe_offsets(&self) -> NodeConfigs<'static> {
        self.dispatch0(
            track!(|| {
                let backface_count = 0_u32.var();
                let closest_backface_dir = Vec3::splat(0.0_f32).var();
                let closest_backface_dist = f32::INFINITY.var();
                let closest_frontface_dir = Vec3::splat(0.0_f32).var();
                let closest_frontface_dist = f32::INFINITY.var();
                let furthest_frontface_dir = Vec3::splat(0.0_f32).var();
                let furthest_frontface_dist = 0.0_f32.var();
                for ray_index in 0..self.rays_per_probe {
                    let ray = self
                        .ray_data
                        .read(dispatch_id().x * self.rays_per_probe + ray_index);
                    let dir = OctahedralEncoder::decode(ray.dir);
                    if ray.hit_backface {
                        *backface_count += 1;
                        let distance = ray.distance / 0.2;
                        if distance < closest_backface_dist {
                            *closest_backface_dist = distance;
                            *closest_backface_dir = dir;
                        }
                    } else {
                        if ray.distance < closest_frontface_dist {
                            *closest_frontface_dist = ray.distance;
                            *closest_frontface_dir = dir;
                        }
                        if ray.distance > furthest_frontface_dist {
                            *furthest_frontface_dist = ray.distance;
                            *furthest_frontface_dir = dir;
                        }
                    }
                }

                let offset_limit = 0.5 * self.spacing;

                let current_offset = self
                    .probe_offsets
                    .read(from_linear_expr(dispatch_id().x, self.probe_dims));
                let next_offset = if backface_count > self.rays_per_probe / 4 {
                    let hit_t = intersect_aabb(
                        current_offset,
                        closest_backface_dir.recip(),
                        -offset_limit.expr(),
                        offset_limit.expr(),
                    )
                    .y;
                    current_offset
                        + closest_backface_dir * keter::min(hit_t, 2.0 * closest_backface_dist)
                } else if furthest_frontface_dir.dot(closest_frontface_dir) < 0.5 {
                    let furthest_direction =
                        keter::min(furthest_frontface_dist, 0.2 * self.min_spacing())
                            * furthest_frontface_dir;
                    current_offset + furthest_direction
                } else {
                    current_offset
                };
                if (next_offset.abs() < offset_limit).all() {
                    self.probe_offsets.write(
                        from_linear_expr(dispatch_id().x, self.probe_dims),
                        next_offset,
                    );
                }
            }),
            [self.num_probes(), 1, 1],
        )
        .debug("DDGI Adjust Probe Offsets")
    }
    pub fn calc_probes_used(&self) -> u32 {
        DEVICE.default_stream().scope().submit([self.dispatch0(
            track!(|| {
                if self.probe_used.read(dispatch_id()) || self.probe_requested.read(dispatch_id()) {
                    self.num_probes_used.atomic().fetch_add(1);
                }
                self.probe_used.write(dispatch_id(), false);
                self.probe_requested.write(dispatch_id(), false);
            }),
            self.probe_dims.into(),
        )]);
        let res = self.num_probes_used.read_blocking();
        self.num_probes_used.write_host(0).execute_blocking();
        res
    }
}
