//! Engine-truth kit review (#348): any asset-tooling kit's levels of detail as render-engine
//! draws them, read through `render-engine-kits` (#347). asset-tooling judges its kits in
//! Blender's EEVEE and Cycles; this shows them in the real renderer, beside the EEVEE review, so a
//! kit PR can attach both.
//!
//! ```text
//! cargo run --release --example kit_review -- <kit dir> [<key> …] [--out <dir>]
//! cargo run --release --example kit_review -- target/kits/crag-kit crag.kit.face-climb-2
//! cargo run --release --example kit_review -- target/kits/greyhaven-trees --level impostor --coverage --supersample 2
//! ```
//!
//! Without keys or a level filter it reviews every piece whose chain ships a baked level (asset-tooling#1024),
//! else every piece with a declared chain. For each level after full detail, and for its
//! `.baked` variant where the kit ships one, under fixed lights (a sun 40° up from the
//! camera's upper left, and Bevy's sky):
//!
//! - **Triptych**: full detail | the level | the level with its baked maps, at the Greyhaven game
//!   camera (12 m, pitched down 0.42 rad, 50° vertical field of view, a 1920 × 1080 frame cropped
//!   to the piece, so each tile holds the pixels a player gets) and at eye level (1.7 m above
//!   the ground, moved until the piece fills 86 % of a 640 × 480 frame), as asset-tooling's
//!   `scripts/review-triptych.py` frames them.
//! - **Switch distances**: the level against full detail where the high tier switches to it
//!   (1920 × 1080) and where the low tier does (1280 × 720), at the descriptor's 60° reference,
//!   15° above the horizon from three sides (as asset-tooling's `scripts/lod-bake-review.py`),
//!   and a quarter of the high tier's distance (`x4`: nearer than any tier draws the level, where
//!   its maps' texel density shows). Each view gives FLIP (the oracle's), the mean 8-bit
//!   difference over the pixels either covers, and the silhouettes' overlap (IoU).
//!
//! An octahedral impostor level (#388) is drawn on its card and measured beside the level it
//! replaces, at the same views; `report.json`'s `impostors` sums them up per view (FLIP mean and
//! range, the replaced level's, how often the impostor is the nearer). `--level <level>` reviews one
//! level across all matching pieces, `--coverage` draws cut-outs with alpha to coverage as the games draw foliage, and
//! `--supersample <n>` renders every frame `n` times larger each way and box-filters it down in
//! linear light, for a full detail as antialiased as asset-tooling's Cycles reference.
//!
//! Writes `<out>/<key>.png` (per level: the game and eye triptychs, then the switch views
//! enlarged pixel for pixel, each side a row), the same parts as
//! `<out>/<key>/<level>.{game,eye,switch}.png`, `<out>/sheet.png` (one row per piece: the game
//! view of full detail, each level and each baked level) and `<out>/report.json` (per level and
//! variant, each view averaged over the sides, the front side alone (`…Front`) and each side
//! (`…Sides`), and a summary of the baked levels against the shipped ones). Default `<out>`:
//! `target/kit-review/<kit dir's name>`. `docs/kit-review.md` has the review of
//! asset-tooling#1034's baked levels. Evidence, not a gate.

use glam::{Mat4, Vec2, Vec3};
use image::{Rgba, RgbaImage, imageops};
use render_engine::{
    headless::Headless,
    material::AlphaMode,
    renderer::Viewport,
    scene::*,
    world::{Instance, World},
};
use render_engine_kits::{
    Dir, Kit, Loader, Model,
    lod::{LodChain, LodView, Tier},
};
use serde_json::{Value as Json, json};
use std::{collections::HashMap, path::PathBuf};

const GAME_DISTANCE: f32 = 12.0;
const GAME_PITCH: f32 = 0.42;
const GAME_FRAME: (u32, u32) = (1920, 1080);
const REVIEW_FOV: f32 = 50.0;
const EYE_HEIGHT: f32 = 1.7;
const EYE_FRAME: (u32, u32) = (640, 480);
const EYE_FILL: f32 = 0.86;
/// The triptych cameras' bearing round the piece: from +Z (the kits' front) towards +X.
const YAW: f32 = 35.0;
/// The switch views: three sides, 15° above the horizon.
const AZIMUTHS: [f32; 3] = [20.0, 140.0, 260.0];
const ELEVATION: f32 = 15.0;
/// Pixels round a piece's projected bounds.
const MARGIN: i64 = 8;
/// The sheet's enlarged switch views: this tall.
const ENLARGED: u32 = 160;

fn arg(args: &mut Vec<String>, name: &str) -> Option<String> {
    let at = args.iter().position(|a| a == name)?;
    args.remove(at);
    Some(args.remove(at))
}

fn take_flag(args: &mut Vec<String>, name: &str) -> bool {
    let at = args.iter().position(|a| a == name);
    at.map(|at| args.remove(at)).is_some()
}

/// `model` with every cut-out part drawn with alpha to coverage (`--coverage`): new materials,
/// the kit's own left as they are.
fn with_coverage(world: &mut World, mut model: Model) -> Model {
    for part in &mut model.parts {
        if matches!(part.standard.alpha_mode, AlphaMode::Mask(_)) {
            part.standard.alpha_mode = AlphaMode::AlphaToCoverage;
            part.material = world.add_material(&part.standard);
        }
    }
    model
}

/// A camera and the frame it renders.
#[derive(Clone, Copy)]
struct Cam {
    eye: Vec3,
    target: Vec3,
    fov_y: f32,
    size: (u32, u32),
}

impl Cam {
    /// Where `p` lands in the frame (pixels from the top left), `None` behind the camera.
    fn pixel(&self, p: Vec3) -> Option<Vec2> {
        let forward = (self.target - self.eye).normalize();
        let right = forward.cross(Vec3::Y).normalize();
        let up = right.cross(forward);
        let d = p - self.eye;
        let z = d.dot(forward);
        let (w, h) = (self.size.0 as f32, self.size.1 as f32);
        let t = (self.fov_y * 0.5).tan();
        (z > 1e-4).then(|| {
            let ndc = Vec2::new(d.dot(right) / (z * t * w / h), d.dot(up) / (z * t));
            Vec2::new((ndc.x + 1.0) * 0.5 * w, (1.0 - ndc.y) * 0.5 * h)
        })
    }
    /// The box's corners in the frame: min and max pixel, `None` if any is behind the camera.
    fn extent(&self, min: Vec3, max: Vec3) -> Option<(Vec2, Vec2)> {
        let mut lo = Vec2::splat(f32::MAX);
        let mut hi = Vec2::splat(f32::MIN);
        for i in 0..8 {
            let c = Vec3::new(
                if i & 1 == 0 { min.x } else { max.x },
                if i & 2 == 0 { min.y } else { max.y },
                if i & 4 == 0 { min.z } else { max.z },
            );
            let p = self.pixel(c)?;
            lo = lo.min(p);
            hi = hi.max(p);
        }
        Some((lo, hi))
    }

    /// The crop round the box's projection (`MARGIN` px), at least 16 px a side where the frame fits it.
    fn crop(&self, min: Vec3, max: Vec3) -> (u32, u32, u32, u32) {
        let (w, h) = (i64::from(self.size.0), i64::from(self.size.1));
        let (lo, hi) = self
            .extent(min, max)
            .unwrap_or((Vec2::ZERO, Vec2::new(w as f32, h as f32)));
        let mut x0 = (lo.x.floor() as i64 - MARGIN).clamp(0, w - 1);
        let mut y0 = (lo.y.floor() as i64 - MARGIN).clamp(0, h - 1);
        let mut x1 = (hi.x.ceil() as i64 + MARGIN).clamp(x0 + 1, w);
        let mut y1 = (hi.y.ceil() as i64 + MARGIN).clamp(y0 + 1, h);
        for (a, b, limit) in [(&mut x0, &mut x1, w), (&mut y0, &mut y1, h)] {
            while *b - *a < 16.min(limit) {
                *a = (*a - 1).max(0);
                *b = (*b + 1).min(limit);
            }
        }
        (x0 as u32, y0 as u32, (x1 - x0) as u32, (y1 - y0) as u32)
    }
}

/// The fixed lights: a sun 40° up, 60° to the camera's left of straight behind it; Bevy's sky
/// (or, for the coverage renders, a flat `background` and no sky).
fn scene(cam: &Cam, radius: f32, background: Option<Vec3>) -> Scene {
    let forward = (cam.target - cam.eye).normalize();
    let flat = Vec3::new(forward.x, 0.0, forward.z).normalize_or(Vec3::NEG_Z);
    let back = -flat;
    let left = Vec3::Y.cross(flat);
    let (elevation, aside) = (40f32.to_radians(), 60f32.to_radians());
    let to_sun = ((back * aside.cos() + left * aside.sin()) * elevation.cos()
        + Vec3::Y * elevation.sin())
    .normalize();
    let distance = cam.eye.distance(cam.target);
    Scene {
        camera: Camera {
            eye: cam.eye,
            target: cam.target,
            up: Vec3::Y,
            fov_y: cam.fov_y,
            near: (distance - 2.0 * radius).clamp(0.05, 1.0),
            ev100: 14.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::TonyMcMapface,
        },
        clear_color: background.unwrap_or(Vec3::ZERO),
        sun: Some(Sun {
            direction: -to_sun,
            color: Vec3::ONE,
            illuminance: RAW_SUNLIGHT,
            // One cascade fitted round the piece, wherever it stands.
            shadows: Some(SunShadows {
                num_cascades: 1,
                min_distance: (distance - 2.0 * radius).max(0.1),
                max_distance: distance + 2.0 * radius,
                ..SunShadows::DEFAULT
            }),
        }),
        moon: None,
        sky: background.is_none().then(Sky::default),
        point_lights: vec![],
        spot_lights: vec![],
        shadow_maps: ShadowMapSizes::default(),
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 0.0,
        },
        environment: None,
        fog: None,
        overlay: Vec::new(),
        time: 0.0,
    }
}

/// A subject's colour and coverage in one view, cropped.
struct Shot {
    rgba: RgbaImage,
    coverage: Vec<bool>,
}

struct Renderer<'a> {
    gpu: &'a Headless,
    world: &'a World,
    viewports: &'a mut HashMap<(u32, u32), Viewport>,
    /// Frames rendered this many times larger each way and box-filtered down (`--supersample`),
    /// for a reference as antialiased as an offline render.
    supersample: u32,
}

impl Renderer<'_> {
    fn frame(
        &mut self,
        cam: &Cam,
        radius: f32,
        model: &Model,
        background: Option<Vec3>,
    ) -> RgbaImage {
        let k = self.supersample.max(1);
        let cam = &Cam {
            size: (cam.size.0 * k, cam.size.1 * k),
            ..*cam
        };
        let viewport = self
            .viewports
            .entry(cam.size)
            .or_insert_with(|| Viewport::new(self.gpu.renderer(), cam.size.0, cam.size.1));
        let instances: Vec<Instance> = model.instances(Mat4::IDENTITY).collect();
        let frame = self
            .gpu
            .render(
                viewport,
                self.world,
                &scene(cam, radius, background),
                &instances,
            )
            .expect("render");
        let full = RgbaImage::from_raw(frame.width, frame.height, frame.rgba).expect("frame");
        if k == 1 {
            return full;
        }
        // Box-filtered in linear light.
        let linear = |c: u8| {
            let c = f32::from(c) / 255.0;
            if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            }
        };
        let encode = |c: f32| {
            let c = if c <= 0.003_130_8 {
                c * 12.92
            } else {
                1.055 * c.powf(1.0 / 2.4) - 0.055
            };
            (c.clamp(0.0, 1.0) * 255.0).round() as u8
        };
        RgbaImage::from_fn(full.width() / k, full.height() / k, |x, y| {
            let mut sum = [0.0f32; 3];
            for j in 0..k {
                for i in 0..k {
                    let p = full.get_pixel(x * k + i, y * k + j);
                    for c in 0..3 {
                        sum[c] += linear(p[c]);
                    }
                }
            }
            let n = (k * k) as f32;
            Rgba([
                encode(sum[0] / n),
                encode(sum[1] / n),
                encode(sum[2] / n),
                255,
            ])
        })
    }

    /// `model` from `cam`, cropped to `crop`: its colour under the sky, and where it covers the
    /// frame (the pixels a black and a white background leave alike).
    fn shot(&mut self, cam: &Cam, radius: f32, model: &Model, crop: (u32, u32, u32, u32)) -> Shot {
        let (x, y, w, h) = crop;
        let colour = self.frame(cam, radius, model, None);
        let black = self.frame(cam, radius, model, Some(Vec3::ZERO));
        let white = self.frame(cam, radius, model, Some(Vec3::splat(1e6)));
        let mut coverage = Vec::with_capacity((w * h) as usize);
        for j in y..y + h {
            for i in x..x + w {
                let (a, b) = (black.get_pixel(i, j), white.get_pixel(i, j));
                let d = (0..3).map(|c| a[c].abs_diff(b[c])).max().unwrap_or(0);
                coverage.push(d < 128);
            }
        }
        Shot {
            rgba: imageops::crop_imm(&colour, x, y, w, h).to_image(),
            coverage,
        }
    }
}

/// FLIP (the oracle's, `nv-flip`), the mean 8-bit difference over the pixels either covers,
/// the silhouettes' intersection over union, and how many pixels either covers (a piece smaller
/// than a pixel or two covers none: its MSAA edges never reach half coverage).
#[derive(Clone, Copy, Default)]
struct Measure {
    flip: f64,
    diff: f64,
    iou: f64,
    covered: f64,
}

fn measure(reference: &Shot, test: &Shot) -> Measure {
    let (w, h) = reference.rgba.dimensions();
    let rgb =
        |img: &RgbaImage| -> Vec<u8> { img.pixels().flat_map(|p| [p[0], p[1], p[2]]).collect() };
    let error = nv_flip::flip(
        &nv_flip::FlipImageRgb8::with_data(w, h, &rgb(&reference.rgba)),
        &nv_flip::FlipImageRgb8::with_data(w, h, &rgb(&test.rgba)),
        nv_flip::DEFAULT_PIXELS_PER_DEGREE,
    );
    let flip = f64::from(nv_flip::FlipPool::from_image(&error).mean());
    let (mut union, mut both, mut sum) = (0u64, 0u64, 0u64);
    for (k, (a, b)) in reference.rgba.pixels().zip(test.rgba.pixels()).enumerate() {
        let (ca, cb) = (reference.coverage[k], test.coverage[k]);
        if ca || cb {
            union += 1;
            sum += (0..3).map(|c| u64::from(a[c].abs_diff(b[c]))).sum::<u64>();
        }
        if ca && cb {
            both += 1;
        }
    }
    Measure {
        flip,
        diff: if union > 0 {
            sum as f64 / (3 * union) as f64
        } else {
            f64::NAN
        },
        iou: if union > 0 {
            both as f64 / union as f64
        } else {
            f64::NAN
        },
        covered: union as f64,
    }
}

fn round(v: f64, d: f64) -> Json {
    if v.is_finite() {
        json!((v * d).round() / d)
    } else {
        Json::Null
    }
}

fn measure_json(m: Measure) -> Json {
    json!({
        "flip": round(m.flip, 1e4),
        "diff": round(m.diff, 100.0),
        "iou": round(m.iou, 1e4),
        "covered": round(m.covered, 1.0),
    })
}

/// The mean of measures, over those that cover any pixel for the difference and the overlap.
fn mean(ms: &[Measure]) -> Measure {
    let avg = |f: &dyn Fn(&Measure) -> f64| {
        let v: Vec<f64> = ms.iter().map(f).filter(|v| v.is_finite()).collect();
        if v.is_empty() {
            f64::NAN
        } else {
            v.iter().sum::<f64>() / v.len() as f64
        }
    };
    Measure {
        flip: avg(&|m| m.flip),
        diff: avg(&|m| m.diff),
        iou: avg(&|m| m.iou),
        covered: avg(&|m| m.covered),
    }
}

/// The game camera on the piece's box centre, at the review's bearing.
fn game_cam(centre: Vec3) -> Cam {
    let yaw = YAW.to_radians();
    let back = Vec3::new(yaw.sin(), 0.0, yaw.cos());
    Cam {
        eye: centre + (back * GAME_PITCH.cos() + Vec3::Y * GAME_PITCH.sin()) * GAME_DISTANCE,
        target: centre,
        fov_y: REVIEW_FOV.to_radians(),
        size: GAME_FRAME,
    }
}

/// Eye level: 1.7 m above the ground, moved along it until the box fills 86 % of the frame.
fn eye_cam(min: Vec3, max: Vec3) -> Cam {
    let centre = (min + max) * 0.5;
    let radius = (max - min).length() * 0.5;
    let yaw = YAW.to_radians();
    let back = Vec3::new(yaw.sin(), 0.0, yaw.cos());
    let mut across = radius / (REVIEW_FOV.to_radians() * 0.5).sin();
    let mut cam = Cam {
        eye: Vec3::ZERO,
        target: centre,
        fov_y: REVIEW_FOV.to_radians(),
        size: EYE_FRAME,
    };
    for _ in 0..6 {
        cam.eye = Vec3::new(centre.x, EYE_HEIGHT, centre.z) + back * across;
        let extent = cam.extent(min, max).map_or(2.0, |(lo, hi)| {
            let half = Vec2::new(EYE_FRAME.0 as f32, EYE_FRAME.1 as f32) * 0.5;
            let a = ((lo - half) / half).abs().max((hi - half) / half);
            a.x.max(a.y).abs()
        });
        across = (across * extent / EYE_FILL).max(0.5);
    }
    cam
}

/// A switch view: `distance` m from the bounding sphere's centre, 15° up, at `azimuth`.
fn switch_cam(chain: &LodChain, distance: f32, azimuth: f32, size: (u32, u32)) -> Cam {
    let (a, e) = (azimuth.to_radians(), ELEVATION.to_radians());
    let dir = Vec3::new(a.sin() * e.cos(), e.sin(), a.cos() * e.cos());
    Cam {
        eye: chain.center + dir * distance,
        target: chain.center,
        fov_y: chain.policy.reference_fov_y,
        size,
    }
}

/// `images` side by side, top-aligned, on a grey ground, `gap` px apart.
fn row(images: &[RgbaImage], gap: u32) -> RgbaImage {
    let w = images.iter().map(RgbaImage::width).sum::<u32>()
        + gap * images.len().saturating_sub(1) as u32;
    let h = images.iter().map(RgbaImage::height).max().unwrap_or(1);
    let mut out = RgbaImage::from_pixel(w.max(1), h, Rgba([40, 40, 40, 255]));
    let mut x = 0;
    for img in images {
        imageops::replace(&mut out, img, i64::from(x), 0);
        x += img.width() + gap;
    }
    out
}

/// `images` stacked, left-aligned.
fn column(images: &[RgbaImage], gap: u32) -> RgbaImage {
    let w = images.iter().map(RgbaImage::width).max().unwrap_or(1);
    let h = images.iter().map(RgbaImage::height).sum::<u32>()
        + gap * images.len().saturating_sub(1) as u32;
    let mut out = RgbaImage::from_pixel(w, h.max(1), Rgba([40, 40, 40, 255]));
    let mut y = 0;
    for img in images {
        imageops::replace(&mut out, img, 0, i64::from(y));
        y += img.height() + gap;
    }
    out
}

/// `img` enlarged pixel for pixel to `height` (never shrunk).
fn enlarged(img: &RgbaImage, height: u32) -> RgbaImage {
    let k = (height / img.height()).max(1);
    imageops::resize(
        img,
        img.width() * k,
        img.height() * k,
        imageops::FilterType::Nearest,
    )
}

fn blank(like: &RgbaImage) -> RgbaImage {
    RgbaImage::from_pixel(like.width(), like.height(), Rgba([40, 40, 40, 255]))
}

struct Piece {
    key: String,
    chain: LodChain,
    /// Indices of the levels to review, excluding the full-detail reference.
    levels: Vec<usize>,
}

impl Piece {
    fn replaced_variant(&self, index: usize, model: &Model) -> Option<&str> {
        (index > 1 && model.impostor()).then(|| self.chain.levels[index - 1].variant.as_str())
    }
}

fn review_pieces(kit: &Kit<Dir>, keys: Vec<String>, only_level: Option<&str>) -> Vec<Piece> {
    let automatic = keys.is_empty();
    let keys = if automatic {
        kit.keys().map(str::to_owned).collect()
    } else {
        keys
    };
    let mut pieces: Vec<_> = keys
        .into_iter()
        .filter_map(|key| {
            let Some(chain) = kit.lod_chain(&key) else {
                if !automatic {
                    eprintln!("{key}: no declared LOD chain, skipped");
                }
                return None;
            };
            let levels: Vec<_> = (1..chain.levels.len())
                .filter(|&i| only_level.is_none_or(|name| chain.levels[i].level == name))
                .collect();
            if only_level.is_some() && levels.is_empty() {
                return None;
            }
            Some(Piece { key, chain, levels })
        })
        .collect();
    if automatic && only_level.is_none() {
        let has_bake = |p: &Piece| p.chain.levels.iter().any(|l| l.baked.is_some());
        if pieces.iter().any(has_bake) {
            pieces.retain(has_bake);
        }
    }
    pieces
}

/// Load the review subjects, their full-detail reference and any impostor's predecessor.
/// A predecessor can itself be a requested subject.
fn review_models(piece: &Piece, mut load: impl FnMut(&str) -> Model) -> HashMap<&str, Model> {
    let levels = &piece.chain.levels;
    let full = levels[0].variant.as_str();
    let mut models = HashMap::from([(full, load(full))]);
    for &i in &piece.levels {
        let level = &levels[i];
        let variant = level.variant.as_str();
        let model = models.entry(variant).or_insert_with(|| load(variant));
        let replaced = piece.replaced_variant(i, model);
        for variant in level.baked.as_deref().into_iter().chain(replaced) {
            models.entry(variant).or_insert_with(|| load(variant));
        }
    }
    models
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let out = arg(&mut args, "--out");
    // One level alone (`--level impostor`), and cut-outs drawn with alpha to coverage, as the
    // games draw foliage (`--coverage`).
    let only_level = arg(&mut args, "--level");
    let coverage = take_flag(&mut args, "--coverage");
    let supersample: Option<u32> =
        arg(&mut args, "--supersample").map(|n| n.parse().expect("--supersample <n>"));
    let Some(dir) = (!args.is_empty()).then(|| PathBuf::from(args.remove(0))) else {
        eprintln!(
            "usage: kit_review <kit dir> [<key> …] [--out <dir>] [--level <level>] [--coverage] [--supersample <n>]"
        );
        std::process::exit(2);
    };
    let name = dir
        .file_name()
        .map_or("kit".into(), |n| n.to_string_lossy().into_owned());
    let out = out.map_or_else(
        || PathBuf::from("target/kit-review").join(&name),
        PathBuf::from,
    );
    let kit = Kit::open(Dir(dir)).unwrap_or_else(|e| panic!("{e}"));
    let selected = review_pieces(&kit, args, only_level.as_deref());
    if let Some(level) = only_level.as_deref()
        && selected.is_empty()
    {
        eprintln!("no matching review level '{level}' after full detail");
        std::process::exit(2);
    }
    std::fs::create_dir_all(&out).unwrap();
    let gpu = Headless::new().expect("a wgpu adapter");
    println!(
        "adapter: {} ({:?}), {} pieces",
        gpu.adapter.name,
        gpu.adapter.backend,
        selected.len()
    );
    let mut world = World::new(gpu.renderer());
    let mut loader = Loader::default();
    let mut pieces = Vec::new();
    let mut sheet_rows = Vec::new();
    // (level, view, the level as shipped, its baked variant), each against full detail.
    let mut pairs: Vec<(String, String, Measure, Measure)> = Vec::new();
    // (piece, the level an impostor replaces, view, the impostor, that level), each against full
    // detail (#388).
    let mut impostors: Vec<(String, String, String, Measure, Measure)> = Vec::new();
    let mut viewports = HashMap::new();
    for p in &selected {
        let models = review_models(p, |variant| {
            let model = loader
                .model(&mut world, &kit, &p.key, variant)
                .unwrap_or_else(|e| panic!("{e}"));
            if coverage {
                with_coverage(&mut world, model)
            } else {
                model
            }
        });
        let mut r = Renderer {
            gpu: &gpu,
            world: &world,
            viewports: &mut viewports,
            supersample: supersample.unwrap_or(1),
        };
        let lod0 = &models[p.chain.levels[0].variant.as_str()];
        let (min, max) = (lod0.min, lod0.max);
        let radius = p.chain.radius;
        let policy = p.chain.policy;
        // The triptych views, full detail first.
        let game = game_cam((min + max) * 0.5);
        let eye = eye_cam(min, max);
        let (game_crop, eye_crop) = (game.crop(min, max), (0, 0, EYE_FRAME.0, EYE_FRAME.1));
        let lod0_game = r.shot(&game, radius, lod0, game_crop);
        let lod0_eye = r.shot(&eye, radius, lod0, eye_crop);
        let mut levels_json = Vec::new();
        let mut piece_rows = Vec::new();
        let mut sheet = vec![lod0_game.rgba.clone()];
        let mut sheet_baked = Vec::new();
        for &i in &p.levels {
            let level = &p.chain.levels[i];
            let model = &models[level.variant.as_str()];
            let baked = level.baked.as_deref().map(|v| (v, &models[v]));
            // An impostor (#388) beside the level it replaces, at the same views.
            let replaced = p.replaced_variant(i, model).map(|v| (v, &models[v]));
            let subjects: Vec<(&str, &Model)> = std::iter::once((level.variant.as_str(), model))
                .chain(baked)
                .chain(replaced)
                .collect();
            let high = LodView::reference(&policy, Tier::High);
            let low = LodView::reference(&policy, Tier::Low);
            let low_size = policy.resolution(Tier::Low);
            let start_high = p.chain.start(i, high).filter(|d| *d > 0.0 && d.is_finite());
            let start_low = p.chain.start(i, low).filter(|d| *d > 0.0 && d.is_finite());
            let high_size = policy.resolution(Tier::High);
            // Switch views: (name, distance, frame).
            let mut views: Vec<(&str, f32, (u32, u32))> = Vec::new();
            if let Some(d) = start_high {
                views.push(("switchHigh", d, (high_size[0], high_size[1])));
                views.push(("x4", d / 4.0, (high_size[0], high_size[1])));
            }
            if let Some(d) = start_low {
                views.push(("switchLow", d, (low_size[0], low_size[1])));
            }
            let mut measures = serde_json::Map::new();
            let mut triptych_game = vec![lod0_game.rgba.clone()];
            let mut triptych_eye = vec![lod0_eye.rgba.clone()];
            // Per switch view and side: full detail, the level, its baked variant.
            let mut enlarged_views: Vec<Vec<Vec<RgbaImage>>> =
                vec![vec![Vec::new(); AZIMUTHS.len()]; views.len()];
            let mut pixels = serde_json::Map::new();
            // All variants use the same reference for this camera. Each shot renders colour,
            // black and white frames, so keep it until every subject has been measured.
            let mut switch_measures =
                vec![vec![[Measure::default(); AZIMUTHS.len()]; views.len()]; subjects.len()];
            for (v, &(view, distance, size)) in views.iter().enumerate() {
                for (k, &azimuth) in AZIMUTHS.iter().enumerate() {
                    let cam = switch_cam(&p.chain, distance, azimuth, size);
                    let crop = cam.crop(min, max);
                    let reference = r.shot(&cam, radius, lod0, crop);
                    enlarged_views[v][k].push(enlarged(&reference.rgba, ENLARGED));
                    if k == 0 {
                        pixels.insert(view.into(), json!([crop.2, crop.3]));
                    }
                    for (s, (_, subject)) in subjects.iter().enumerate() {
                        let test = r.shot(&cam, radius, subject, crop);
                        switch_measures[s][v][k] = measure(&reference, &test);
                        enlarged_views[v][k].push(enlarged(&test.rgba, ENLARGED));
                    }
                }
            }
            let mut raw: Vec<Vec<(&str, Measure)>> = Vec::new();
            for (s, (variant, subject)) in subjects.iter().enumerate() {
                let g = r.shot(&game, radius, subject, game_crop);
                let e = r.shot(&eye, radius, subject, eye_crop);
                let mut these = vec![
                    ("game", measure(&lod0_game, &g)),
                    ("eye", measure(&lod0_eye, &e)),
                ];
                triptych_game.push(g.rgba);
                triptych_eye.push(e.rgba);
                let sides = || {
                    views
                        .iter()
                        .zip(&switch_measures[s])
                        .map(|(&(view, ..), ms)| (view, ms))
                };
                for (view, ms) in sides() {
                    these.push((view, mean(ms)));
                    // The front quarter alone (the kits' +Z, where a face module is seen from).
                    let front = match view {
                        "switchHigh" => "switchHighFront",
                        "switchLow" => "switchLowFront",
                        _ => "x4Front",
                    };
                    these.push((front, ms[0]));
                }
                let mut m: serde_json::Map<String, Json> = these
                    .iter()
                    .map(|(view, m)| ((*view).to_owned(), measure_json(*m)))
                    .collect();
                // Each side on its own (the azimuths in order): an open shell seen from behind.
                for (view, ms) in sides() {
                    let each: Vec<Json> = ms.iter().copied().map(measure_json).collect();
                    m.insert(format!("{view}Sides"), each.into());
                }
                measures.insert((*variant).to_owned(), m.into());
                raw.push(these);
                if s == 0 {
                    sheet.push(triptych_game.last().unwrap().clone());
                } else {
                    sheet_baked.push(triptych_game.last().unwrap().clone());
                }
            }
            if let (Some((variant, _)), [impostor, .., before]) = (replaced, &raw[..]) {
                for ((view, a), (_, b)) in impostor.iter().zip(before) {
                    impostors.push((
                        p.key.clone(),
                        variant.to_owned(),
                        (*view).to_owned(),
                        *a,
                        *b,
                    ));
                }
            } else if let [shipped, baked] = &raw[..] {
                for ((view, a), (_, b)) in shipped.iter().zip(baked) {
                    pairs.push((level.level.clone(), (*view).to_owned(), *a, *b));
                }
            }
            if baked.is_none() && replaced.is_none() {
                triptych_game.push(blank(&lod0_game.rgba));
                triptych_eye.push(blank(&lod0_eye.rgba));
            }
            let parts = [
                ("game", row(&triptych_game, 4)),
                ("eye", row(&triptych_eye, 4)),
                (
                    "switch",
                    row(
                        &enlarged_views
                            .iter()
                            .map(|sides| {
                                column(&sides.iter().map(|s| row(s, 2)).collect::<Vec<_>>(), 2)
                            })
                            .collect::<Vec<_>>(),
                        10,
                    ),
                ),
            ];
            // Each part on its own too, for a kit PR to attach: `<key>/<level>.<part>.png`.
            let own = out.join(&p.key);
            std::fs::create_dir_all(&own).unwrap();
            for (part, img) in &parts {
                img.save(own.join(format!("{}.{part}.png", level.level)))
                    .unwrap();
            }
            piece_rows.push(row(&parts.map(|(_, img)| img), 16));
            levels_json.push(json!({
                "level": level.level,
                "variant": level.variant,
                "baked": level.baked,
                "triangles": level.triangles,
                "tiers": Tier::ALL.into_iter().filter(|t| level.tiers[*t as usize]).map(Tier::name).collect::<Vec<_>>(),
                "kitSilhouetteIoU": level.silhouette_iou,
                "switch": { "high": start_high, "low": start_low },
                "pixels": pixels,
                "measures": measures,
            }));
            println!(
                "{} {}: switch high {:?} m, low {:?} m",
                p.key, level.level, start_high, start_low
            );
        }
        sheet.extend(sheet_baked);
        sheet_rows.push(row(&sheet, 4));
        let path = out.join(format!("{}.png", p.key));
        column(&piece_rows, 12).save(&path).unwrap();
        println!("{}", path.display());
        pieces.push(json!({
            "key": p.key,
            "bounds": { "min": min.to_array(), "max": max.to_array() },
            "radius": radius,
            "triangles": lod0.triangles,
            "levels": levels_json,
            "image": path.file_name().unwrap().to_string_lossy(),
        }));
    }
    // One row per piece, each tile at most 200 px tall.
    let rows: Vec<RgbaImage> = sheet_rows
        .iter()
        .map(|img| {
            let k = (200.0 / img.height() as f32).min(1.0);
            imageops::resize(
                img,
                ((img.width() as f32 * k) as u32).max(1),
                ((img.height() as f32 * k) as u32).max(1),
                imageops::FilterType::Triangle,
            )
        })
        .collect();
    column(&rows, 8).save(out.join("sheet.png")).unwrap();
    let report = json!({
        "kit": name,
        "adapter": gpu.adapter.name,
        "views": {
            "game": { "distance": GAME_DISTANCE, "pitch": GAME_PITCH, "fovDegrees": REVIEW_FOV, "frame": [GAME_FRAME.0, GAME_FRAME.1], "yawDegrees": YAW },
            "eye": { "height": EYE_HEIGHT, "fill": EYE_FILL, "fovDegrees": REVIEW_FOV, "frame": [EYE_FRAME.0, EYE_FRAME.1] },
            "switch": { "elevationDegrees": ELEVATION, "azimuthsDegrees": AZIMUTHS, "x4": "a quarter of the high tier's switch distance" },
            "measures": "flip: the oracle's FLIP mean; diff: mean 8-bit difference over the pixels either covers; iou: the silhouettes' intersection over union",
        },
        "summary": summary(&pairs),
        "impostors": impostor_summary(&impostors),
        "coverage": coverage,
        "supersample": supersample.unwrap_or(1),
        "pieces": pieces,
    });
    std::fs::write(
        out.join("report.json"),
        serde_json::to_string_pretty(&report).unwrap() + "\n",
    )
    .unwrap();
    println!("{}", out.join("report.json").display());
}

/// Per view, over every level shipped beside a baked variant (and per level): both against full
/// detail on average, and how often the baked variant is the nearer.
fn summary(pairs: &[(String, String, Measure, Measure)]) -> Json {
    let group = |of: Vec<&(String, String, Measure, Measure)>| -> Json {
        let mut views: Vec<&str> = of.iter().map(|p| p.1.as_str()).collect();
        views.sort_unstable();
        views.dedup();
        let mut out = serde_json::Map::new();
        for view in views {
            let these: Vec<_> = of.iter().filter(|p| p.1 == view).collect();
            let shipped: Vec<Measure> = these.iter().map(|p| p.2).collect();
            let baked: Vec<Measure> = these.iter().map(|p| p.3).collect();
            let nearer =
                |f: fn(&Measure) -> f64| these.iter().filter(|p| f(&p.3) < f(&p.2)).count();
            out.insert(
                view.to_owned(),
                json!({
                    "levels": these.len(),
                    "shipped": measure_json(mean(&shipped)),
                    "baked": measure_json(mean(&baked)),
                    "bakedNearerByDiff": nearer(|m| m.diff),
                    "bakedNearerByFlip": nearer(|m| m.flip),
                }),
            );
        }
        out.into()
    };
    let mut levels: Vec<&str> = pairs.iter().map(|p| p.0.as_str()).collect();
    levels.sort_unstable();
    levels.dedup();
    let by_level: serde_json::Map<String, Json> = levels
        .into_iter()
        .map(|l| {
            (
                l.to_owned(),
                group(pairs.iter().filter(|p| p.0 == l).collect()),
            )
        })
        .collect();
    json!({ "all": group(pairs.iter().collect()), "byLevel": by_level })
}

/// The impostors (#388) per view over every piece: their FLIP against full detail (mean, the
/// lowest and highest piece), the level they replace at the same views, and how many pieces the
/// impostor is the nearer.
fn impostor_summary(rows: &[(String, String, String, Measure, Measure)]) -> Json {
    let mut views: Vec<&str> = rows.iter().map(|r| r.2.as_str()).collect();
    views.sort_unstable();
    views.dedup();
    let mut out = serde_json::Map::new();
    for view in views {
        let these: Vec<_> = rows.iter().filter(|r| r.2 == view).collect();
        let flips: Vec<f64> = these.iter().map(|r| r.3.flip).collect();
        let lo = flips.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = flips.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        out.insert(
            view.to_owned(),
            json!({
                "pieces": these.len(),
                "impostor": measure_json(mean(&these.iter().map(|r| r.3).collect::<Vec<_>>())),
                "flipRange": [round(lo, 1e4), round(hi, 1e4)],
                "replaced": measure_json(mean(&these.iter().map(|r| r.4).collect::<Vec<_>>())),
                "replacedLevels": these.iter().map(|r| r.1.as_str()).collect::<std::collections::BTreeSet<_>>(),
                "impostorNearerByFlip": these.iter().filter(|r| r.3.flip < r.4.flip).count(),
                "perPiece": these.iter().map(|r| json!({ "key": r.0, "flip": round(r.3.flip, 1e4), "replacedFlip": round(r.4.flip, 1e4) })).collect::<Vec<_>>(),
            }),
        );
    }
    out.into()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kit() -> Kit<Dir> {
        Kit::open(Dir(
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("kits/tests/fixtures/kit")
        ))
        .unwrap()
    }

    #[test]
    fn level_filter_finds_matching_pieces_even_when_other_pieces_have_bakes() {
        let kit = kit();
        let defaults = review_pieces(&kit, vec![], None);
        assert_eq!(
            defaults.iter().map(|p| p.key.as_str()).collect::<Vec<_>>(),
            ["fixture.kit.rock"]
        );
        let selected = review_pieces(&kit, vec![], Some("impostor"));
        assert_eq!(
            selected
                .iter()
                .map(|p| (p.key.as_str(), p.levels.as_slice()))
                .collect::<Vec<_>>(),
            [
                ("fixture.kit.rock", &[4][..]),
                ("fixture.kit.tree", &[3][..])
            ]
        );
        assert!(review_pieces(&kit, vec!["fixture.kit.grass".into()], Some("impostor")).is_empty());
    }

    #[test]
    fn filtered_reviews_load_only_their_subjects_and_references() {
        let kit = kit();
        let gpu = Headless::new().expect("a wgpu adapter");
        let mut world = World::new(gpu.renderer());
        let mut loader = Loader::default();
        for (key, level, expected) in [
            (
                "fixture.kit.tree",
                "impostor",
                ["default", "impostor", "lod2"],
            ),
            (
                "fixture.kit.rock",
                "lod2",
                ["default", "lod2", "lod2.baked"],
            ),
        ] {
            let selected = review_pieces(&kit, vec![key.into()], Some(level));
            let mut loaded = Vec::new();
            review_models(&selected[0], |variant| {
                loaded.push(variant.to_owned());
                loader.model(&mut world, &kit, key, variant).unwrap()
            });
            loaded.sort();
            assert_eq!(loaded, expected);
        }
    }

    #[test]
    fn switch_crop_fits_a_small_tier_frame() {
        let cam = Cam {
            size: (8, 12),
            ..game_cam(Vec3::ZERO)
        };
        assert_eq!(cam.crop(Vec3::ZERO, Vec3::ONE), (0, 0, 8, 12));
    }
}
