//! Issue #202: the oracle's lighting scenarios rendered at each quality profile
//! (`render_engine::quality`), resolved on this device. Captures, not gates: per scenario and
//! profile it writes `<scenario>.engine.<profile>.png`, the FLIP against Bevy's frame from the
//! last regular run (`<scenario>.bevy.png` in the output directory, when there is one), and the
//! median GPU time. `high` is the renderer's default, the frame the regular run gates.
//!
//!   cargo run --release --locked --manifest-path oracle/Cargo.toml -- --quality-bench [--only <scenario>]

use crate::{Options, content, flip, median, save_png, scenarios};
use render_engine::{headless::Headless, quality::QualityProfile, renderer::Viewport};
use std::process::ExitCode;

pub fn run(o: &Options) -> ExitCode {
    let gpu = match Headless::new() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("render-engine: {e}");
            return ExitCode::FAILURE;
        }
    };
    let capabilities = gpu.renderer().capabilities();
    println!(
        "adapter: {} ({:?}); quality profiles, not gated",
        gpu.adapter.name, gpu.adapter.backend
    );
    for profile in QualityProfile::ALL {
        let resolved = profile.resolve(&capabilities);
        let gave: Vec<String> = resolved
            .degradations
            .iter()
            .map(|d| d.to_string())
            .collect();
        println!(
            "{:<6} {:?}{}",
            profile.name(),
            resolved.settings,
            if gave.is_empty() {
                String::new()
            } else {
                format!("; gave up: {}", gave.join("; "))
            }
        );
    }
    println!(
        "{:<28} {:<7} {:>9} {:>9} {:>9}",
        "scenario", "profile", "FLIP mean", "FLIP p99", "GPU ms"
    );
    let mut failed = false;
    for s in scenarios::all()
        .iter()
        .filter(|s| o.only.is_empty() || o.only.iter().any(|n| n == s.name))
    {
        let bevy = image::open(o.out.join(format!("{}.bevy.png", s.name)))
            .ok()
            .map(|i| i.to_rgba8());
        let (mut world, instances, textures) =
            content::upload(gpu.renderer(), &s.assets, &s.objects);
        for profile in QualityProfile::ALL {
            let mut scene = content::engine_scene(&s.scene, &s.assets, &textures).into_owned();
            profile.resolve(&capabilities).apply(&mut scene);
            let mut viewport = Viewport::new(gpu.renderer(), s.width, s.height);
            let frame = match gpu.render(&mut viewport, &world, &scene, &instances) {
                Ok(f) => f,
                Err(e) => {
                    println!("{:<28} {:<7} failed: {e}", s.name, profile.name());
                    failed = true;
                    continue;
                }
            };
            let file = format!("{}.engine.{}.png", s.name, profile.name());
            if let Err(e) = save_png(&o.out.join(&file), frame.width, frame.height, &frame.rgba) {
                eprintln!("cannot write {file}: {e}");
            }
            let (mean, p99) = match &bevy {
                Some(b) if (b.width(), b.height()) == (frame.width, frame.height) => {
                    let f = flip(frame.width, frame.height, b.as_raw(), &frame.rgba);
                    (format!("{:.4}", f.mean), format!("{:.4}", f.p99))
                }
                _ => ("-".into(), "-".into()),
            };
            let gpu_ms = if o.timing {
                gpu.gpu_frame_times(
                    &mut viewport,
                    &mut world,
                    &scene,
                    &instances,
                    o.frames as usize,
                    None,
                )
                .ok()
                .and_then(|t| median(&t.total))
                .map_or("-".into(), |ms| format!("{ms:.3}"))
            } else {
                "-".into()
            };
            println!(
                "{:<28} {:<7} {mean:>9} {p99:>9} {gpu_ms:>9}",
                s.name,
                profile.name()
            );
        }
    }
    if failed {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}
