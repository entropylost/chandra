use std::f32::consts::PI;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use chandra::algorithm::CoreData;
use chandra::algorithm::ddgi::{DdgiConfig, DdgiData};
use chandra::algorithm::rc::{RcConfig, RcData};
use chandra::algorithm::splat::SplatData;
use chandra::algorithm::trace::TraceData;
use chandra::scene::Scene;
use chandra::utils::sample_bounce;
use clap::error::ErrorKind;
use clap::{CommandFactory, Parser, ValueEnum};
use keter::graph::CommandTree;
use keter::graph::profile::Profiler;
use keter::lang::types::vector::{Vec2, Vec3, Vec4};
use keter::prelude::*;
use yesod::agx::agx_tonemap;
use yesod::camera::{Camera, View};
use yesod::printer::global::flush_printer;
use yesod::rand::{pcg3df, r2};
use yesod::utils::{dispatch0, offset_ray};

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// Radiance cascades with split ray tracing and deposit.
    SplitRc,
    /// Normal sparse radiance cascades using trace_deposit.
    SparseRc,
    /// Standard DDGI implementation.
    Ddgi,
    /// Path traced reference.
    Pt,
}

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
enum Shading {
    Diffuse,
    Specular,
    Both,
}

#[derive(Parser, Debug)]
#[command(about = "Renders a scene using Split RC, Sparse RC, DDGI, or path tracing")]
struct Args {
    /// Scene name in `scenes/`, or a path to a `.json` file.
    scene: String,
    /// Output image; `.exr` writes linear HDR, anything else is tonemapped.
    output: PathBuf,
    #[arg(short, long, default_value_t = 1)]
    frames: u32,
    #[arg(short, long, value_enum, default_value_t = Mode::SplitRc)]
    mode: Mode,
    #[arg(short = 'b', long)]
    multibounce: bool,
    #[arg(short, long, default_value_t = 1.0)]
    grid_size_mult: f32,
    #[arg(long, default_value_t = 1920)]
    width: u32,
    #[arg(long, default_value_t = 1080)]
    height: u32,

    #[arg(long, help_heading = "RC")]
    /// Length of first cascade rays. By default, this is set so that the spatial and angular spacings are balanced.
    c0_len: Option<f32>,
    #[arg(long, value_enum, default_value_t = Shading::Diffuse, help_heading = "RC")]
    shading: Shading,
    /// Number of rays to use for DDGI. Default is 1 ray per pixel per frame.
    #[arg(long, help_heading = "DDGI")]
    ddgi_rays: Option<u32>,
    #[arg(long, default_value_t = 0.0, help_heading = "DDGI")]
    hysteresis: f32,
    /// Number of times to run probe relocation.
    #[arg(long, default_value_t = 4, help_heading = "DDGI")]
    relocate_probes: u32,

    #[arg(long, default_value_t = 128, help_heading = "PT")]
    spp_per_frame: u32,

    /// Write linear output even to non-HDR formats.
    #[arg(long)]
    no_tonemap: bool,
    /// Print profiler timings and probe/memory stats at the end.
    #[arg(long)]
    profile: bool,
    #[cfg(feature = "denoise")]
    #[arg(long)]
    denoise: bool,
    // possibly later
    // render_shadows: bool,
}

/*
DDGI lifecycle:
- Create a DDGI instance with 128 rays per probe. Draw once so `query_irradiance` marks the used probes (`probe_used`).
- Repeat `relocate_probes` times: trace rays, adjust probe offsets. Use a distinct tick each time.
  Relocation only reads the traced rays, so no splatting is needed. Offsets don't change which probes are marked.
- If `ddgi_rays` isn't set, count the used probes with `calc_probes_used` (this clears `probe_used`).
  Set the ray count to max(1, width * height / num_probes_used).
- Create the final DDGI instance with that ray count (`rays_per_probe` is fixed at construction) and copy `probe_offsets` into it.
- Draw once to mark used probes on the final instance, otherwise the first trace does nothing.
- Run `--frames` number of DDGI frames and save the final image.

Problem: DDGI currently blends irradiance into the previous one without tracking the total count, which means it slowly brightens over time.
*/

fn main() {
    let args = Args::parse();
    if args.multibounce && matches!(args.mode, Mode::SparseRc | Mode::Pt) {
        Args::command()
            .error(
                ErrorKind::ArgumentConflict,
                "--multibounce is only supported with split-rc and ddgi",
            )
            .exit();
    }
    #[cfg(feature = "denoise")]
    if args.denoise && args.mode != Mode::SplitRc {
        Args::command()
            .error(
                ErrorKind::ArgumentConflict,
                "--denoise is only supported with split-rc",
            )
            .exit();
    }

    let path = if args.scene.ends_with(".json") {
        PathBuf::from(&args.scene)
    } else {
        PathBuf::from(format!("scenes/{}.json", args.scene))
    };
    let Scene {
        world,
        mut rc_config,
        ddgi_bounds,
        ddgi_probe_dims,
        camera,
    } = Scene::load_file(path);
    rc_config.base_grid_size *= args.grid_size_mult;
    // Probe quality is only accumulated by `deposit_split`; sparse RC traces every direction each frame.
    if args.mode == Mode::SparseRc {
        rc_config.use_quality_weight = false;
    }

    yesod::printer::global::set_capacity(1024 * 1024);

    let core = CoreData::new([args.width, args.height], world);
    let view = Camera {
        screen_size: [args.width as f32, args.height as f32].into(),
        yaw: camera.yaw,
        pitch: camera.pitch,
        pos: camera.pos,
        fov: 1.15,
    }
    .view();
    let output = DEVICE.create_tex2d::<Vec4<f32>>(PixelStorage::Float4, args.width, args.height, 1);

    let mut commands = CommandTree::new();
    commands += core.view.write_host(view);
    commands += core.compute_gbuffer();
    commands.execute_blocking();

    let mut profiler = Profiler::new();
    let elapsed = match args.mode {
        Mode::SplitRc | Mode::SparseRc => {
            render_rc(&args, rc_config, &core, view, &output, &mut profiler)
        }
        Mode::Ddgi => render_ddgi(
            &args,
            ddgi_bounds,
            ddgi_probe_dims,
            &core,
            view,
            &output,
            &mut profiler,
        ),
        Mode::Pt => render_pt(&args, &core, view, &output, &mut profiler),
    };

    if args.profile {
        profiler.print();
        #[cfg(not(feature = "trace"))]
        println!("Build with `--features trace` for per-pass timings.");
        println!(
            "Rendered {} frames in {:.2}s (includes kernel compilation)",
            args.frames,
            elapsed.as_secs_f64()
        );
    }

    save_image(&args, &output);
}

struct Surface {
    pixel: Expr<Vec2<u32>>,
    pixel_index: Expr<u32>,
    ray_dir: Expr<Vec3<f32>>,
    world_pos: Expr<Vec3<f32>>,
    normal: Expr<Vec3<f32>>,
    diffuse: Expr<Vec3<f32>>,
    emission: Expr<Vec3<f32>>,
}

// Shades every pixel with `shade`, writing the environment for pixels that miss.
fn draw_kernel(
    core: &CoreData,
    output: &Tex2d<Vec4<f32>>,
    shade: impl Fn(Surface, Expr<u32>) -> Expr<Vec3<f32>>,
) -> Kernel<fn(View, u32)> {
    DEVICE.create_kernel_async::<fn(View, u32)>(&track!(|view, tick| {
        set_block_size([8, 8, 1]);

        let pixel = dispatch_id().xy();
        let ray_dir = view.ray_dir(pixel.cast_f32() + 0.5).normalize();

        let depth = core.read_depth(pixel);
        let color = if depth == 0.0 {
            core.get_environment(ray_dir)
        } else {
            let pixel_index = core.pixel_to_linear(pixel);
            let hit = core.hit.read(pixel_index);
            let world_pos = core.world.get_position(hit);
            let surface = Surface {
                pixel,
                pixel_index,
                ray_dir,
                world_pos,
                normal: core.read_normal(pixel),
                diffuse: core.world.get_diffuse(hit),
                emission: core.get_emission(None, world_pos, hit, ray_dir),
            };
            shade(surface, tick)
        };
        output.write(pixel, color.extend(1.0));
    }))
}

fn render_rc(
    args: &Args,
    rc_config: RcConfig,
    core: &CoreData,
    view: View,
    output: &Tex2d<Vec4<f32>>,
    profiler: &mut Profiler,
) -> Duration {
    let mut rc = RcData::new(rc_config);
    let trace = TraceData::new(core, &rc, (args.width * args.height * 3) as usize);
    let splat = SplatData::new(core, &rc, 1.0);
    #[cfg(feature = "denoise")]
    let mut denoiser = chandra::denoise::Denoiser::new(core);

    let num_cascades = rc.num_cascades;
    let split = args.mode == Mode::SplitRc;
    let multibounce = args.multibounce;

    // spacing between end of rays shoudl be equal to spatial spacing.
    let c0_len = args.c0_len.unwrap_or_else(|| {
        ((2 * rc.base_angular_resolution * rc.base_angular_resolution) as f32 / (4.0 * PI)).sqrt()
    });

    rc.cache.set_view(view).execute_blocking();

    let diffuse = matches!(args.shading, Shading::Diffuse | Shading::Both);
    let specular = matches!(args.shading, Shading::Specular | Shading::Both);

    let draw = draw_kernel(
        core,
        output,
        track!(|s: Surface, _tick: Expr<u32>| {
            let radiance = splat.get_radiance(s.pixel_index);
            #[cfg(feature = "denoise")]
            let radiance = if args.denoise {
                denoiser.output.read(s.pixel_index)
            } else {
                radiance
            };

            let result = Vec3::splat(0.0f32).var();
            if diffuse {
                *result = radiance * s.diffuse;
            }

            if specular {
                let specular_dir = chandra::utils::reflect(s.ray_dir, s.normal);
                let specular_radiance = rc.sample(s.world_pos, 3.expr(), specular_dir).var();
                for i in (0..3).rev() {
                    let fluence = rc.cache.sample(s.world_pos, i.expr(), specular_dir);
                    *specular_radiance = chandra::algorithm::rc::over(fluence, **specular_radiance);
                }
                if specular_radiance.is_finite().all() {
                    *result += specular_radiance;
                }
            }

            **result + s.emission
        }),
    );

    let start = Instant::now();

    let mut commands = CommandTree::new();
    for tick in 0..=args.frames {
        if tick == 0 || tick == 1 {
            rc.reset_table(&mut commands.root(), false);
        }

        {
            let mut commands = commands.section("Probes");
            {
                let mut commands = commands.section("Init");
                commands += rc.init_probes_base(core);
                if multibounce {
                    commands += rc.init_probes_secondary(&trace);
                }
                for c in 1..num_cascades {
                    commands += rc.init_probes(c);
                }
            }
            {
                let mut commands = commands.section("Lifetime");
                commands += rc.set_lifetime_base(core);
                if multibounce {
                    commands += rc.set_lifetime_secondary(&trace);
                }
                for c in 1..num_cascades {
                    commands += rc.set_lifetime(c);
                }
            }

            rc.reset_table(&mut commands, false);

            if args.mode == Mode::SparseRc {
                commands += rc.compute_average_position(core).exclude();
            }
        }

        if split {
            {
                let mut commands = commands.section("Trace");
                commands += trace.reset();

                {
                    let mut commands = commands.section("Ray Count");
                    commands += trace.compute_ray_count_base(core, &rc);
                    for c in 1..num_cascades {
                        commands += trace.compute_ray_count(&rc, c);
                    }
                }
                {
                    let mut commands = commands.section("Ray Offset");
                    for c in (0..num_cascades).rev() {
                        commands += trace.compute_ray_offset(&rc, c);
                    }
                }
                if multibounce {
                    commands += trace.compute_secondary_rays(core, &rc, tick, c0_len, true);
                }
                commands += trace.compute_rays(
                    core,
                    &rc,
                    tick,
                    c0_len,
                    multibounce,
                    multibounce || cfg!(feature = "denoise"),
                );
            }

            let ray_count = if multibounce {
                commands.execute();
                trace.next_traced_ray.read_blocking()
            } else {
                core.screen_size().x * core.screen_size().y
            };

            commands += rc.deposit_split(trace.traced_rays.view(..ray_count as usize));
        } else {
            let mut commands = commands.section("Trace and Deposit");
            for c in 0..num_cascades {
                commands += rc.trace_deposit(core, c0_len, c, 1, true);
            }
        }

        {
            let mut commands = commands.section("Merge");
            for c in (0..num_cascades).rev() {
                commands += rc.merge_cache(c);
            }
        }

        {
            let mut commands = commands.section("Shade");
            commands += splat.reset();
            if rc.cm1_len > 0.0 {
                commands += splat.trace_cm1(core, &rc, 4);
            }
            if rc.base_angular_resolution == 2 {
                commands += splat.shade_optimized_8(core, &rc);
            } else if rc.base_angular_resolution == 4 && rc.cm1_len == 0.0 {
                commands += splat.calculate_irradiance(&rc);
                commands += splat.shade_optimized_32(core, &rc);
            } else {
                commands += splat
                    .splat_radiance_raw(core, &rc)
                    .dispatch_async([rc.max_probes[0], 32, 1], &1.0_f32, &0_u32, &0_u32)
                    .name("Draw Splats");
            }
        }

        #[cfg(feature = "denoise")]
        if args.denoise {
            denoiser.denoise(core, &trace.traced_hits);
        }

        commands += draw
            .dispatch_async([args.width, args.height, 1], &view, &args.frames)
            .name("Draw");

        if tick == 0 {
            // The first frame is a warmup, and should not be profiled.
            commands.execute_blocking();
            commands = CommandTree::new().timed(args.profile);
        } else {
            commands.finish_frame();
        }
    }

    commands.execute_blocking();
    let time = start.elapsed();

    flush_printer();

    if args.profile {
        profiler.record(commands);
        let cache_memory = rc.cache.weighted_fluence.size_bytes()
            + rc.cache.weights.size_bytes()
            + rc.cache.table.memory_size();
        println!("Cache memory: {} MB", cache_memory / 1024 / 1024);
        println!("Num probes: {:?}", rc.num_probes);
        println!("Max probe: {:?}", rc.max_probes);
        println!(
            "Limit: {:?}",
            (0..num_cascades)
                .map(|n| rc.cache.max_probes_at_cascade(n))
                .collect::<Vec<_>>()
        );
        let bytes_used = rc.cache.table.memory_size()
            + rc.probe_lifetime.size_bytes()
            + rc.probe_quality.size_bytes()
            + (std::mem::size_of::<Vec4<f32>>()
                + std::mem::size_of::<f32>()
                + std::mem::size_of::<Vec4<f32>>() / 4)
                * rc.num_probes
                    .iter()
                    .enumerate()
                    .map(|(i, x)| x * rc.cache.directions_per_probe(i as u32))
                    .sum::<u32>() as usize
            + std::mem::size_of::<Vec4<f32>>()
                * rc.num_probes[0] as usize
                * rc.cache.directions_per_probe(0) as usize;
        println!("Memory: {:?} MB", bytes_used / 1024 / 1024);
        println!(
            "Table size: {:?} MB",
            rc.cache.table.memory_size() / 1024 / 1024
        );
    }
    time
}

fn ddgi_config(
    (min, max): (glam::Vec3, glam::Vec3),
    probe_dims: glam::UVec3,
    rays_per_probe: u32,
    hysteresis: f32,
    multibounce: bool,
) -> DdgiConfig {
    let size = max - min;
    let spacing = size / (probe_dims.as_vec3() - 1.0);
    let spacing = spacing.max_element();

    DdgiConfig {
        spacing: Vec3::splat(spacing),
        origin: min.into(),
        rays_per_probe,
        hysteresis,
        probe_dims: probe_dims.into(),
        multibounce,
        ..Default::default()
    }
}

fn ddgi_draw_kernel(
    core: &CoreData,
    ddgi: &DdgiData,
    output: &Tex2d<Vec4<f32>>,
) -> Kernel<fn(View, u32)> {
    draw_kernel(
        core,
        output,
        track!(|s: Surface, _tick: Expr<u32>| {
            ddgi.query_irradiance(s.world_pos, s.normal, -s.ray_dir) * s.diffuse + s.emission
        }),
    )
}

fn render_ddgi(
    args: &Args,
    bounds: (glam::Vec3, glam::Vec3),
    probe_dims: glam::UVec3,
    core: &CoreData,
    view: View,
    output: &Tex2d<Vec4<f32>>,
    profiler: &mut Profiler,
) -> Duration {
    let size = [args.width, args.height, 1];
    let mut tick = 0;

    let relocation = DdgiData::new(ddgi_config(bounds, probe_dims, 128, 0.0, false));
    let draw = ddgi_draw_kernel(core, &relocation, output);
    let mut commands = CommandTree::new();
    commands += draw.dispatch_async(size, &view, &tick).name("Draw");
    for _ in 0..args.relocate_probes {
        commands += relocation.trace_rays(core, tick);
        commands += relocation.adjust_probe_offsets();
        tick += 1;
    }
    commands.execute();

    let rays_per_probe = args.ddgi_rays.unwrap_or_else(|| {
        let probes_used = relocation.calc_probes_used();
        (args.width * args.height / probes_used.max(1)).max(1)
    });

    let ddgi = DdgiData::new(ddgi_config(
        bounds,
        probe_dims,
        rays_per_probe,
        args.hysteresis,
        args.multibounce,
    ));
    let draw = ddgi_draw_kernel(core, &ddgi, output);
    let mut commands = CommandTree::new();
    commands += dispatch0(
        track!(|| {
            let probe = dispatch_id();
            ddgi.probe_offsets
                .write(probe, relocation.probe_offsets.read(probe));
        }),
        probe_dims.into(),
    )
    .name("Copy Probe Offsets");
    commands += draw.dispatch_async(size, &view, &tick).name("Draw");
    commands.execute_blocking();

    let start = Instant::now();
    let mut commands = CommandTree::new().timed(args.profile);
    for _ in 0..args.frames {
        {
            let mut commands = commands.section("DDGI");
            commands += ddgi.trace_rays(core, tick);
            commands += ddgi.splat_irradiance();
            commands += ddgi.splat_distance();
            commands += ddgi.copy_borders();
        }
        commands += draw.dispatch_async(size, &view, &tick).name("Draw");
        commands.finish_frame();
        tick += 1;
    }
    commands.execute_blocking();
    let time = start.elapsed();
    profiler.record(commands);

    flush_printer();

    if args.profile {
        println!("Rays per probe: {rays_per_probe}");
        println!("Num used: {:?}", ddgi.calc_probes_used());
    }
    time
}

fn render_pt(
    args: &Args,
    core: &CoreData,
    view: View,
    output: &Tex2d<Vec4<f32>>,
    profiler: &mut Profiler,
) -> Duration {
    let accum_buf =
        DEVICE.create_tex2d::<Vec4<f32>>(PixelStorage::Float4, args.width, args.height, 1);
    accum_buf
        .copy_from_vec(vec![
            Vec4::splat(0.0_f32);
            (args.width * args.height) as usize
        ])
        .execute_blocking();

    let num_samples = args.spp_per_frame;
    let draw = draw_kernel(
        core,
        output,
        track!(|s: Surface, tick: Expr<u32>| {
            let ray_start_pos = offset_ray(s.world_pos, s.normal);

            let added_radiance = Vec4::splat(0.0_f32).var();
            for i in 0_u32.expr()..num_samples.expr() {
                let bounce_ray = sample_bounce(
                    s.normal,
                    (r2(tick * num_samples + i) + pcg3df(s.pixel.extend(968)).xy()).fract(),
                );

                let bounce_hit = core.world.trace(ray_start_pos, bounce_ray);
                let radiance = core.get_radiance(None, ray_start_pos, bounce_ray, bounce_hit);
                *added_radiance += radiance.extend(1.0);
            }
            let value = accum_buf.read(s.pixel) + added_radiance;
            accum_buf.write(s.pixel, value);
            value.xyz() / value.w * s.diffuse + s.emission
        }),
    );

    let start = Instant::now();
    let mut commands = CommandTree::new().timed(args.profile);
    for tick in 0..args.frames {
        commands += draw
            .dispatch_async([args.width, args.height, 1], &view, &tick)
            .name("Draw");
        commands.finish_frame();
    }
    commands.execute_blocking();
    let time = start.elapsed();
    profiler.record(commands);
    flush_printer();

    time
}

fn save_image(args: &Args, output: &Tex2d<Vec4<f32>>) {
    let hdr = args
        .output
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("exr"));
    if !hdr && !args.no_tonemap {
        dispatch0(
            track!(|| {
                let pixel = dispatch_id().xy();
                let color = agx_tonemap(output.read(pixel).xyz(), None);
                output.write(pixel, color.extend(1.0));
            }),
            [args.width, args.height, 1],
        )
        .execute_blocking();
    }

    let pixels = output.view(0).copy_to_vec::<Vec4<f32>>();
    let result = if hdr {
        let data = pixels.iter().flat_map(|p| [p.x, p.y, p.z]).collect();
        image::Rgb32FImage::from_raw(args.width, args.height, data)
            .unwrap()
            .save(&args.output)
    } else {
        let data = pixels
            .iter()
            .flat_map(|p| [p.x, p.y, p.z])
            .map(|x| (x.clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect();
        image::RgbImage::from_raw(args.width, args.height, data)
            .unwrap()
            .save(&args.output)
    };
    result.unwrap_or_else(|e| panic!("Failed to save {}: {e}", args.output.display()));
    println!("Saved {}", args.output.display());
}
