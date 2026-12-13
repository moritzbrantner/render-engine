//! First draws of new pipeline variants (#335): `first_draws/scene.rs` for `--frames` frames
//! (default 180), a kit of every kind of variant coming into view at frame 60, under one way of
//! compiling its variants (`--mode`):
//!
//! - `first-draw`: each variant compiles on the frame that first draws with it (#245);
//! - `warm-up`: `Renderer::warm_up` compiles them all before the first frame;
//! - `async`: `Renderer::set_async_pipelines(true)`, frames leaving out what is compiling;
//! - `async-warm-up`: both, the warm-up starting them and returning.
//!
//! `--aa taa` draws under temporal anti-aliasing over a single-sampled main pass (#356, #371)
//! instead of 4× MSAA (`--aa msaa`, the default). `--ground layered` or `--ground hex` draws the
//! ground as a four-layer layered surface in the world's frame, without or with hex tiling on
//! every layer (`scene::Ground`, #563), instead of a plain material (`--ground plain`, the default).
//!
//! `--pipeline-cache <file>` gives the renderer a persistent pipeline cache (#391, Vulkan): read
//! from `<file>` when it exists (else empty), written back after the last frame; the first run
//! writes it, the next ones build their pipelines from it. Measure with the driver's own disk
//! cache off (`__GL_SHADER_DISK_CACHE=0` on NVIDIA, `MESA_SHADER_CACHE_DISABLE=1` on Mesa).
//!
//! Each frame is timed by the wall clock from `prepare` to the GPU having finished it. Prints
//! one JSON object: startup, the warm-up, the first frame, the longest frame from the reveal
//! on, the frames that left draws out. For a cold start run each mode in a fresh process with an
//! empty driver cache (`__GL_SHADER_DISK_CACHE_PATH=<empty dir>` on NVIDIA). Evidence, not a
//! gate; the browser's counterpart is `web/examples/first_draws`.
//!
//! ```sh
//! cargo run --release --example first_draws -- --mode async [--aa taa]
//! cargo run --release --example first_draws -- --mode warm-up --pipeline-cache target/first_draws.cache
//! ```

#[path = "first_draws/scene.rs"]
mod scene;

use render_engine::{
    headless::{COLOR_FORMAT, Headless},
    renderer::Viewport,
    wgpu,
    world::World,
};
use std::time::Instant;

fn main() {
    let started = Instant::now();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let value = |flag: &str| {
        args.iter()
            .position(|a| a == flag)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let mode = value("--mode").unwrap_or_else(|| "first-draw".into());
    let frames: u32 = value("--frames").map_or(180, |f| f.parse().expect("--frames <n>"));
    let aa = value("--aa").unwrap_or_else(|| "msaa".into());
    let ground = value("--ground").unwrap_or_else(|| "plain".into());
    let (asynchronous, warm) = match mode.as_str() {
        "first-draw" => (false, false),
        "warm-up" => (false, true),
        "async" => (true, false),
        "async-warm-up" => (true, true),
        _ => panic!("--mode first-draw|warm-up|async|async-warm-up"),
    };
    let ms = |since: Instant| since.elapsed().as_secs_f64() * 1e3;

    let cache_file = value("--pipeline-cache");
    let cache_in = cache_file.as_ref().and_then(|f| std::fs::read(f).ok());
    let gpu = match &cache_file {
        // SAFETY: the bytes are this example's own, from an earlier run's `get_data`.
        #[allow(unsafe_code)]
        Some(_) => unsafe { Headless::with_pipeline_cache(cache_in.as_deref()) },
        None => Headless::new(),
    }
    .expect("a wgpu adapter");
    let renderer = gpu.renderer();
    let mut world = World::new(renderer);
    let built = scene::build(&mut world, scene::Ground::parse(&ground));
    let mut viewport = Viewport::new(renderer, scene::WIDTH, scene::HEIGHT);
    scene::configure(&mut viewport, renderer, &aa);
    renderer.set_async_pipelines(asynchronous);
    let t = Instant::now();
    let warmed = warm.then(|| renderer.warm_up(&viewport, &scene::warmup(&world)));
    let warm_up_ms = ms(t);
    let startup_ms = ms(started);

    let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("first draws"),
        size: wgpu::Extent3d {
            width: scene::WIDTH,
            height: scene::HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: COLOR_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    let (mut frame_ms, mut left_out, mut ends) = (Vec::new(), Vec::new(), Vec::new());
    let mut reveal_at = None;
    // At least `frames`, and on until a frame from the reveal on drew everything (for at most
    // five minutes).
    for frame in 0.. {
        let complete = frame > scene::REVEAL
            && left_out.last() == Some(&0)
            && renderer.pipelines_compiling() == 0;
        if frame >= frames && (complete || started.elapsed().as_secs() > 300) {
            break;
        }
        let t = Instant::now();
        if frame == scene::REVEAL {
            reveal_at = Some(t);
        }
        if frame == scene::REVEAL {
            world.add_emitter(&built.emitter);
            world.add_grass_tile(&built.grass);
        }
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        world.step_particles(&mut encoder, scene::DT, None);
        renderer.prepare(
            &mut viewport,
            &world,
            &scene::scene(frame),
            &built.instances(frame),
        );
        let work = renderer.encode(&mut encoder, &viewport, &world, &view, None);
        gpu.queue.submit([encoder.finish()]);
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        frame_ms.push(ms(t));
        left_out.push(work.compiling);
        ends.push(Instant::now());
    }
    let frames = frame_ms.len();
    // Written to a temporary file and renamed over the old one, as wgpu advises.
    let cache_out = cache_file.as_ref().map_or(0, |file| {
        let Some(data) = renderer.pipeline_cache().and_then(|c| c.get_data()) else {
            return 0;
        };
        let temporary = format!("{file}.tmp");
        std::fs::write(&temporary, &data).expect("the pipeline cache file is writable");
        std::fs::rename(&temporary, file).expect("the pipeline cache file is writable");
        data.len()
    });
    let cache = match (&cache_file, renderer.pipeline_cache()) {
        (None, _) => "off",
        (Some(_), None) => "unsupported",
        (Some(_), Some(_)) if cache_in.is_some() => "warm",
        (Some(_), Some(_)) => "cold",
    };

    let reveal = scene::REVEAL as usize;
    let longest = |frames: &[f64]| frames.iter().copied().fold(0.0, f64::max);
    let mut sorted = frame_ms.clone();
    sorted.sort_by(f64::total_cmp);
    let ready = |from: usize| {
        (from..left_out.len())
            .find(|&f| left_out[f] == 0)
            .map_or("null".into(), |f| f.to_string())
    };
    // From the reveal frame's start to the end of the first frame that drew the whole kit.
    let kit_ms = (reveal..frames)
        .find(|&f| left_out[f] == 0)
        .zip(reveal_at)
        .map_or("null".into(), |(f, at)| {
            format!("{:.1}", (ends[f] - at).as_secs_f64() * 1e3)
        });
    let info = &gpu.adapter;
    println!(
        "{{\"mode\":{mode:?},\"aa\":{aa:?},\"ground\":{ground:?},\"adapter\":{:?},\"frames\":{frames},\"startupMs\":{startup_ms:.1},\"warmUpMs\":{:.1},\"warmed\":{},\"firstFrameMs\":{:.1},\"longestBeforeRevealMs\":{:.1},\"revealFrameMs\":{:.1},\"longestFromRevealMs\":{:.1},\"medianMs\":{:.2},\"framesLeavingOut\":{},\"firstCompleteFrame\":{},\"firstCompleteFromReveal\":{},\"kitDrawnAfterMs\":{kit_ms},\"compiled\":{},\"pipelineCache\":{cache:?},\"pipelineCacheBytesIn\":{},\"pipelineCacheBytesOut\":{cache_out}}}",
        format!("{} {}", info.name, info.driver).trim(),
        if warm { warm_up_ms } else { 0.0 },
        warmed.unwrap_or(0),
        frame_ms[0],
        longest(&frame_ms[1..reveal.min(frame_ms.len())]),
        frame_ms.get(reveal).copied().unwrap_or(f64::NAN),
        longest(frame_ms.get(reveal..).unwrap_or(&[])),
        sorted[sorted.len() / 2],
        left_out.iter().filter(|&&n| n > 0).count(),
        ready(0),
        ready(reveal),
        renderer.compiled_pipelines(),
        cache_in.as_ref().map_or(0, Vec::len),
    );
}
