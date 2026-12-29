//! A kit's figure plays one clip, cross-fades into a second and plays on (#668): nine frames side
//! by side in `target/figure_animation/<key>.png`: two of the first, four of the fade, three of
//! the second. Shows the loop a game runs: load, advance the clocks, blend, `World::set_skin`.
//!
//! `cargo run --release --example figure_animation [-- <kit directory> <key> [<clip> <clip>]]`
//! Without arguments the kit reader's own CC0 fixture waves, then bows.

use glam::{Mat4, Vec3};
use render_engine::{headless::Headless, renderer::Viewport, scene::*, world::World};
use render_engine_animation::{
    BlendWorkspace, CrossFade, PlaybackClock, PlaybackMode, TransitionClock, TransitionCurve,
};
use render_engine_kits::{Clip, Dir, Kit, Loader};

const SIZE: u32 = 256;
const FRAMES: usize = 9;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg = |i: usize, default: &'static str| args.get(i).map_or(default, String::as_str);
    let kit = Kit::open(Dir(arg(0, "kits/tests/fixtures/skinned-kit").into())).expect("a kit");
    let key = arg(1, "fixture.kit.figure");

    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let model = Loader::default()
        .model(&mut world, &kit, key, "default")
        .expect("a figure");
    let skins = model.add_skins(&mut world);
    let instances: Vec<_> = model.skinned_instances(Mat4::IDENTITY, &skins).collect();
    let skin = model.skins.first().expect("a skinned figure");
    let clip = |i: usize| -> &Clip {
        match args.get(2 + i) {
            Some(name) => skin.clip(name).expect("a clip of that name"),
            None => skin.clips.get(i).expect("two clips"),
        }
    };
    let (first, second) = (clip(0), clip(1));

    // From the front and a little to its left, the whole box in view.
    let (middle, reach) = (
        (model.min + model.max) / 2.,
        (model.max - model.min).length(),
    );
    let scene = Scene {
        camera: Camera {
            eye: middle + Vec3::new(0.5, 0.25, 1.).normalize() * reach * 1.4,
            target: middle,
            up: Vec3::Y,
            fov_y: 45f32.to_radians(),
            near: reach * 0.01,
            ev100: 11.,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::AcesFitted,
        },
        clear_color: Vec3::new(0.3, 0.45, 0.7),
        sun: Some(Sun {
            direction: Vec3::new(-0.4, -0.7, -0.8),
            color: Vec3::ONE,
            illuminance: 10_000.,
            shadows: None,
        }),
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 800.,
        },
        point_lights: Vec::new(),
        spot_lights: Vec::new(),
        shadow_maps: ShadowMapSizes::default(),
        environment: None,
        fog: None,
        overlay: Vec::new(),
        time: 0.,
        moon: None,
        sky: None,
    };

    let clock =
        |clip: &Clip| PlaybackClock::new(clip.duration(), PlaybackMode::Loop).expect("a duration");
    // A picture every quarter of the first clip; it is left at the third, over four of them.
    let step = f64::from(first.duration()) / 4.;
    let (mut clip, mut playing) = (first, clock(first));
    let mut fade: Option<CrossFade> = None;
    let rest = skin.skeleton.rest_pose();
    let (mut pose, mut palette) = (rest.clone(), Vec::new());
    let mut workspace = BlendWorkspace::default();
    let mut viewport = Viewport::new(gpu.renderer(), SIZE, SIZE);
    let mut strip = vec![0; SIZE as usize * SIZE as usize * 4 * FRAMES];
    for i in 0..FRAMES {
        if i == 2 {
            let transition = TransitionClock::new(4. * step as f32, TransitionCurve::SmoothStep);
            fade = Some(CrossFade::new(
                playing,
                clock(second),
                transition.expect("a duration"),
            ));
        }
        if let Some(blend) = &mut fade {
            let frame = blend.advance(step).expect("a frame time");
            blend
                .sample(first, second, &mut workspace, &rest, &mut pose)
                .expect("the figure's own clips");
            let (from, to) = (first.name(), second.name());
            println!("{i}: {from} to {to} by {:.2}", frame.weight);
            if frame.complete {
                (clip, playing, fade) = (second, *blend.to_clock(), None);
            }
        } else {
            let time = playing.advance(step).expect("a frame time");
            // From rest, for the joints this clip leaves alone.
            pose.copy_from_slice(&rest);
            clip.sample(time, &mut pose).expect("the figure's own clip");
            println!("{i}: {} at {time:.2} s", clip.name());
        }
        skin.skeleton.palette_into(&pose, &mut palette);
        world.set_skin(skins[0], &palette);
        let frame = gpu
            .render(&mut viewport, &world, &scene, &instances)
            .expect("a frame");
        let row = SIZE as usize * 4;
        for (y, pixels) in frame.rgba.chunks_exact(row).enumerate() {
            strip[(y * FRAMES + i) * row..][..row].copy_from_slice(pixels);
        }
    }
    let out = std::path::Path::new("target/figure_animation");
    std::fs::create_dir_all(out).expect("target/figure_animation");
    let path = out.join(format!("{key}.png"));
    let width = SIZE * FRAMES as u32;
    image::save_buffer(&path, &strip, width, SIZE, image::ColorType::Rgba8).expect("png");
    println!("{}", path.display());
}
