//! Renders frames of moenarch-games/shooter (#105) headless to PNG, and with `--time` uses them
//! as a fixed workload for the light assignment: GPU time per frame with
//! `LightAssignment::PerFragment` against `LightAssignment::Clustered` (evidence, not a gate).
//! With `--bloom` it renders each frame again under HDR bloom (#233, `Bloom::EMISSIVE` and
//! `Bloom::NATURAL`) next to the plain one, and with `--bloom --time` times the frame with and
//! without it, the bloom passes on their own, and the chain's memory. `--ssao` does the same for
//! screen-space ambient occlusion (#232, `AmbientOcclusion` at Bevy's default High quality and at
//! Low), and `--ssao --motion` renders a moving camera (a sidestep with a slow turn) with and
//! without it as numbered frames for a video.
//!
//! The fixtures in `tests/fixtures/shooter/` are real frames of a deterministic scripted bot
//! match (nothing from real players), recorded and promoted with the shooter's own tool at
//! moenarch-games/shooter@3bc4e09:
//!
//! ```text
//! cargo run --release -p shooter-server --bin shooter-replay -- record -o dm.shrp
//! cargo run --release -p shooter-server --bin shooter-replay -- promote dm.shrp --target render --to 1422 -o tick1422.json
//! cargo run --release -p shooter-server --bin shooter-replay -- promote dm.shrp --target render --to 1782 -o tick1782.json
//! ```
//!
//! `fixture.rs` documents how the JSON maps onto the engine (units, light intensities).
//!
//! ```sh
//! cargo run --release --example shooter_frame                      # every fixture → target/shooter_frame/<name>.png
//! cargo run --release --example shooter_frame -- frame.json        # any promoted frame
//! cargo run --release --example shooter_frame -- --time            # and the light-assignment timing table
//! cargo run --release --example shooter_frame -- --bloom           # and <name>.bloom-{emissive,natural}.png
//! cargo run --release --example shooter_frame -- --bloom --time    # and the bloom timing and memory table
//! cargo run --release --example shooter_frame -- --ssao            # and <name>.ssao-{high,low}.png
//! cargo run --release --example shooter_frame -- --ssao --time     # and the ambient occlusion timing and memory table
//! cargo run --release --example shooter_frame -- --ssao --motion   # and motion/<name>.{off,high}.NNN.png
//! cargo run --release --example shooter_frame -- --startup         # startup and first frames, wall clock (#245)
//! cargo run --release --example shooter_frame -- --startup --warm-up # the same after Renderer::warm_up
//! cargo run --release --example shooter_frame -- --startup --taa   # under temporal anti-aliasing, MSAA off (#371)
//! ```

mod fixture;

use render_engine::{
    glam::{Mat4, Vec2, Vec3},
    headless::Headless,
    material::WaterMaterial,
    mesh::{MeshData, Shape},
    renderer::{
        AmbientOcclusion, AmbientOcclusionQuality, Bloom, ClusterConfig, LightAssignment, Msaa,
        TemporalAntiAliasing, Viewport, Warmup,
    },
    scene::Scene,
    world::{Instance, ShadowCasting, World},
};
use std::path::{Path, PathBuf};
use std::time::Instant;

const WIDTH: u32 = 1280;
const HEIGHT: u32 = 720;
const TIMED_FRAMES: usize = 600;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn p95(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[(v.len() * 95 / 100).min(v.len() - 1)]
}

/// The ambient occlusion variants `--ssao` renders and times.
const SSAO_VARIANTS: [(&str, AmbientOcclusion); 2] = [
    ("high", AmbientOcclusion::DEFAULT),
    (
        "low",
        AmbientOcclusion {
            quality: AmbientOcclusionQuality::Low,
            ..AmbientOcclusion::DEFAULT
        },
    ),
];

/// Frames of the `--motion` camera path.
const MOTION_FRAMES: usize = 90;

/// The frame's camera `i` frames into the `--motion` path: a 1.5 m sidestep to the right and a
/// 12° turn to the left over [`MOTION_FRAMES`] frames, as a player strafing past cover.
fn moving(scene: &Scene, i: usize) -> Scene {
    let t = i as f32 / (MOTION_FRAMES - 1) as f32;
    let mut s = scene.clone();
    let cam = &mut s.camera;
    let forward = (cam.target - cam.eye).normalize();
    let right = forward.cross(Vec3::Y).normalize();
    let yaw = render_engine::glam::Quat::from_rotation_y((12.0 * t).to_radians());
    cam.eye += right * 1.5 * t;
    cam.target = cam.eye + yaw * forward;
    s
}

fn save_png(path: &Path, image: &render_engine::headless::Frame) {
    image::save_buffer(
        path,
        &image.rgba,
        image.width,
        image.height,
        image::ColorType::Rgba8,
    )
    .expect("PNG written");
}

fn main() {
    let started = Instant::now();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--startup") {
        startup(
            started,
            args.iter().any(|a| a == "--warm-up"),
            args.iter().any(|a| a == "--taa"),
        );
        return;
    }
    let time = args.iter().any(|a| a == "--time");
    let bloom = args.iter().any(|a| a == "--bloom");
    let ssao = args.iter().any(|a| a == "--ssao");
    let motion = args.iter().any(|a| a == "--motion");
    let frames: Vec<(String, String)> = match args.iter().find(|a| !a.starts_with("--")) {
        Some(path) => vec![(
            Path::new(path)
                .file_stem()
                .map_or("frame".into(), |s| s.to_string_lossy().into_owned()),
            std::fs::read_to_string(path).expect("readable frame JSON"),
        )],
        None => fixture::FIXTURES
            .iter()
            .map(|(name, json)| (name.to_string(), json.to_string()))
            .collect(),
    };
    let out = PathBuf::from("target/shooter_frame");
    std::fs::create_dir_all(&out).expect("output directory");

    let gpu = Headless::new().expect("a wgpu adapter");
    println!("adapter: {} ({:?})", gpu.adapter.name, gpu.adapter.backend);
    if time && ssao {
        println!(
            "\n{WIDTH}×{HEIGHT}, {TIMED_FRAMES} frames each, GPU ms p50 / p95\n\n| frame | ssao | frame | prepass | depth chain | occlusion | denoise | textures MiB |\n| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"
        );
    }
    if time && !bloom && !ssao {
        println!(
            "\n| frame | instances | point lights | per-fragment ms | clustered ms |\n| --- | ---: | ---: | ---: | ---: |"
        );
    }
    if time && bloom {
        println!(
            "\n{WIDTH}×{HEIGHT}, {TIMED_FRAMES} frames each, GPU ms p50 / p95\n\n| frame | bloom | frame | bloom downsample | bloom upsample | chain MiB |\n| --- | --- | ---: | ---: | ---: | ---: |"
        );
    }
    let variants = [("emissive", Bloom::EMISSIVE), ("natural", Bloom::NATURAL)];
    for (name, json) in frames {
        let mut world = World::new(gpu.renderer());
        let frame = fixture::build(&mut world, &json, WIDTH as f32 / HEIGHT as f32);
        let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
        let mut save = |file: String, bloom: Option<Bloom>| {
            viewport.set_bloom(gpu.renderer(), bloom);
            let image = gpu
                .render(&mut viewport, &world, &frame.scene, &[])
                .expect("frame");
            let path = out.join(file);
            image::save_buffer(
                &path,
                &image.rgba,
                image.width,
                image.height,
                image::ColorType::Rgba8,
            )
            .expect("PNG written");
            path
        };
        let path = save(format!("{name}.png"), None);
        if ssao && !time {
            let render = |settings: Option<AmbientOcclusion>, scene: &Scene| {
                let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
                viewport
                    .set_ambient_occlusion(gpu.renderer(), settings)
                    .expect("ambient occlusion supported");
                gpu.render(&mut viewport, &world, scene, &[])
                    .expect("frame")
            };
            for (variant, settings) in SSAO_VARIANTS {
                let path = out.join(format!("{name}.ssao-{variant}.png"));
                save_png(&path, &render(Some(settings), &frame.scene));
                println!("{name}: ssao {variant} → {}", path.display());
            }
            if motion {
                let dir = out.join("motion");
                std::fs::create_dir_all(&dir).expect("motion directory");
                // One viewport per variant across the path, as a game keeps its viewport.
                for (variant, settings) in
                    [("off", None), ("high", Some(AmbientOcclusion::DEFAULT))]
                {
                    let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
                    viewport
                        .set_ambient_occlusion(gpu.renderer(), settings)
                        .expect("ambient occlusion supported");
                    for i in 0..MOTION_FRAMES {
                        let image = gpu
                            .render(&mut viewport, &world, &moving(&frame.scene, i), &[])
                            .expect("frame");
                        save_png(&dir.join(format!("{name}.{variant}.{i:03}.png")), &image);
                    }
                }
                println!("{name}: motion → {}", dir.display());
            }
        }
        if bloom {
            for (variant, settings) in variants {
                let path = save(format!("{name}.bloom-{variant}.png"), Some(settings));
                if !time {
                    println!("{name}: bloom {variant} → {}", path.display());
                }
            }
        }
        if !time {
            println!(
                "{name}: {} instances, {} point lights → {}",
                frame.instances,
                frame.scene.point_lights.len(),
                path.display()
            );
            continue;
        }
        if ssao {
            let off = [("off", None)];
            let on = SSAO_VARIANTS.map(|(v, s)| (v, Some(s)));
            for (variant, settings) in off.into_iter().chain(on) {
                let mut v = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
                v.set_ambient_occlusion(gpu.renderer(), settings)
                    .expect("ambient occlusion supported");
                let times = gpu
                    .gpu_frame_times(&mut v, &mut world, &frame.scene, &[], TIMED_FRAMES, None)
                    .expect("GPU timestamps");
                let labels = v.pass_labels();
                let pass = |label| {
                    let Some(i) = labels.iter().position(|l| *l == label) else {
                        return "–".to_string();
                    };
                    let t: Vec<f64> = times.passes.iter().map(|p| p[i]).collect();
                    format!("{:.3} / {:.3}", median(t.clone()), p95(t))
                };
                println!(
                    "| {name} | {variant} | {:.3} / {:.3} | {} | {} | {} | {} | {:.2} |",
                    median(times.total.clone()),
                    p95(times.total),
                    pass("ssao prepass"),
                    pass("ssao depth"),
                    pass("ssao"),
                    pass("ssao denoise"),
                    v.memory().ambient_occlusion_texture_bytes as f64 / (1 << 20) as f64
                );
            }
            continue;
        }
        if bloom {
            let off = [("off", None)];
            let on = variants.map(|(v, s)| (v, Some(s)));
            for (variant, settings) in off.into_iter().chain(on) {
                let mut v = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
                v.set_bloom(gpu.renderer(), settings);
                let times = gpu
                    .gpu_frame_times(&mut v, &mut world, &frame.scene, &[], TIMED_FRAMES, None)
                    .expect("GPU timestamps");
                let labels = v.pass_labels();
                let pass = |label| {
                    let Some(i) = labels.iter().position(|l| *l == label) else {
                        return "–".to_string();
                    };
                    let t: Vec<f64> = times.passes.iter().map(|p| p[i]).collect();
                    format!("{:.3} / {:.3}", median(t.clone()), p95(t))
                };
                println!(
                    "| {name} | {variant} | {:.3} / {:.3} | {} | {} | {:.2} |",
                    median(times.total.clone()),
                    p95(times.total),
                    pass("bloom downsample"),
                    pass("bloom upsample"),
                    v.memory().bloom_texture_bytes as f64 / (1 << 20) as f64
                );
            }
            continue;
        }
        let mut ms = |assignment| {
            let mut v = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
            v.set_light_assignment(gpu.renderer(), assignment)
                .expect("supported light assignment");
            let times = gpu
                .gpu_frame_times(&mut v, &mut world, &frame.scene, &[], TIMED_FRAMES, None)
                .expect("GPU timestamps");
            median(times.total)
        };
        let per_fragment = ms(LightAssignment::PerFragment);
        let clustered = ms(LightAssignment::Clustered(ClusterConfig::default()));
        println!(
            "| {name} | {} | {} | {per_fragment:.3} | {clustered:.3} |",
            frame.instances,
            frame.scene.point_lights.len()
        );
    }
}

/// Frames `--startup` renders; the water surface appears at [`STARTUP_WATER_FRAME`].
const STARTUP_FRAMES: usize = 120;
const STARTUP_WATER_FRAME: usize = 60;

fn elapsed_ms(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1e3
}

/// `--startup` (#245): one process's startup on the first fixture, by the wall clock: the
/// device with `Renderer::new`, `Viewport::new`, the world, then each frame (prepare, encode,
/// submit and wait for the GPU). A water surface comes into view at frame
/// [`STARTUP_WATER_FRAME`], so a pipeline first compiled mid-play shows as that frame's spike.
/// Run it with an empty driver shader cache for a cold start
/// (`__GL_SHADER_DISK_CACHE_PATH=<empty dir>` on NVIDIA) and again for a warm one.
/// With `taa` the viewport draws under temporal anti-aliasing over a single-sampled main pass
/// (#356), set before the warm-up (#371).
fn startup(started: Instant, warm_up: bool, taa: bool) {
    let t = Instant::now();
    let gpu = Headless::new().expect("a wgpu adapter");
    let device_and_renderer = elapsed_ms(t);
    let renderer = gpu.renderer();
    let t = Instant::now();
    let mut viewport = Viewport::new(renderer, WIDTH, HEIGHT);
    if taa {
        viewport.set_msaa(renderer, Msaa::Off);
        viewport.set_temporal_anti_aliasing(renderer, Some(TemporalAntiAliasing::DEFAULT));
    }
    let viewport_ms = elapsed_ms(t);
    let t = Instant::now();
    let mut world = World::new(renderer);
    let (name, json) = fixture::FIXTURES[0];
    let frame = fixture::build(&mut world, json, WIDTH as f32 / HEIGHT as f32);
    let camera = &frame.scene.camera;
    let water = [Instance {
        mesh: world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(6.0)))),
        material: world.add_water_material(&WaterMaterial::default()),
        world_from_local: Mat4::from_translation(camera.eye.lerp(camera.target, 0.5)),
        skin: None,
        shadow: ShadowCasting::default(),
        appearance: Default::default(),
        previous_world_from_local: None,
    }];
    let world_ms = elapsed_ms(t);
    // With `--warm-up`, what the world can draw plus the water, compiled before the first frame,
    // as a game would behind its loading screen.
    let t = Instant::now();
    let warmed = warm_up.then(|| {
        renderer.warm_up(
            &viewport,
            &Warmup {
                water: true,
                ..Warmup::of(&world)
            },
        )
    });
    let warm_up_ms = elapsed_ms(t);
    let target = gpu
        .device
        .create_texture(&render_engine::wgpu::TextureDescriptor {
            label: Some("startup target"),
            size: render_engine::wgpu::Extent3d {
                width: WIDTH,
                height: HEIGHT,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: render_engine::wgpu::TextureDimension::D2,
            format: render_engine::headless::COLOR_FORMAT,
            usage: render_engine::wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
    let view = target.create_view(&Default::default());
    let mut frames = Vec::with_capacity(STARTUP_FRAMES);
    let mut whole = 0.0;
    let mut first_pipelines = 0;
    for i in 0..STARTUP_FRAMES {
        let t = Instant::now();
        let instances: &[Instance] = if i >= STARTUP_WATER_FRAME {
            &water
        } else {
            &[]
        };
        renderer.prepare(&mut viewport, &world, &frame.scene, instances);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        renderer.encode(&mut encoder, &viewport, &world, &view, None);
        gpu.queue.submit([encoder.finish()]);
        gpu.device
            .poll(render_engine::wgpu::PollType::wait_indefinitely())
            .expect("GPU done");
        frames.push(elapsed_ms(t));
        if i == 0 {
            whole = elapsed_ms(started);
            first_pipelines = renderer.compiled_pipelines();
        }
    }
    let water_at = STARTUP_WATER_FRAME;
    println!(
        "{name}{}, {} ({:?}): device + Renderer::new {device_and_renderer:.0} ms (Renderer::new {:.0}), \
         Viewport::new {viewport_ms:.0} ms, world {world_ms:.0} ms, {}first frame {:.0} ms, \
         startup to the first frame {whole:.0} ms; frames 2–10 max {:.1} ms, frames 30–59 p50 \
         {:.2} ms; water appears: frame {} {:.1} ms, then p50 {:.2} ms; pipelines compiled by the \
         first frame {first_pipelines}, by the last {}",
        if taa { " (TAA)" } else { "" },
        gpu.adapter.name,
        gpu.adapter.backend,
        gpu.renderer_creation.as_secs_f64() * 1e3,
        warmed.map_or(String::new(), |n| format!(
            "warm-up {warm_up_ms:.0} ms ({n} pipelines), "
        )),
        frames[0],
        frames[1..10].iter().copied().fold(0.0, f64::max),
        median(frames[30..water_at].to_vec()),
        water_at + 1,
        frames[water_at],
        median(frames[water_at + 1..].to_vec()),
        renderer.compiled_pipelines(),
    );
}
