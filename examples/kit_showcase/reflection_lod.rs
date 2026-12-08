//! `--reflection-lod` (#294): Greyhaven's conifers and broadleaf trees around a lake, each at
//! the level of detail mmorpg's picker would choose for the camera (projected size against the
//! hand-over sizes of mmorpg's `nature::TREE_MIN_SCREEN_SIZES`, at 1080p), their levels linked
//! with `World::set_coarser_level` part by part (a level's leaf cards dropped where the next one
//! has only its shell). Renders and times the frame at 1920×1080 with the water reflections'
//! `lod_bias` at 0 and at 1 (otherwise `WaterReflections::default()`, as mmorpg's high tier),
//! writes both frames, their water side by side and the difference into
//! `target/kit-showcase/reflection-lod/`, and prints the GPU milliseconds of the frame and of
//! the water reflection passes and the triangles of the views other than the camera's.
//! Evidence, not a gate.
use super::*;
use render_engine::{
    material::{WaterMaterial, WaterReflections},
    world::CoarserLevel,
};

const W: u32 = 1920;
const H: u32 = 1080;
/// The levels mmorpg draws a tree with, finest first (its impostor is left out here).
const LEVELS: [&str; 4] = ["default", "lod1", "lod2", "lod3"];
/// Where a level hands over to the next, as the projected diameter in pixels at 1080p
/// (`docs/reviews/frame-budget/` in mmorpg: L0 378, L1 54, L2 23 px).
const HAND_OVER: [f32; 3] = [378.0, 54.0, 23.0];
const FOV_Y: f32 = 50.0;

/// A deterministic value in [0, 1) per index and stream.
fn hash(i: u32, stream: u32) -> f32 {
    let mut v = i.wrapping_mul(0x9e37_79b9) ^ stream.wrapping_mul(0x85eb_ca6b);
    v = (v ^ (v >> 16)).wrapping_mul(0x7feb_352d);
    v = (v ^ (v >> 15)).wrapping_mul(0x846c_a68b);
    ((v ^ (v >> 16)) >> 8) as f32 / 16_777_216.0
}

/// A tree's levels, finest first, linked part by part.
fn tree(p: &mut Placer, nature: &Kit, key: &str) -> Vec<Prop> {
    let levels: Vec<Prop> = LEVELS
        .iter()
        .map(|level| {
            let kit = Kit {
                root: nature.root.clone(),
                entries: HashMap::from([(
                    key.to_owned(),
                    nature.root.join(format!("scenes/{key}/{level}.gltf")),
                )]),
                lods: HashMap::new(),
                crowns: HashMap::new(),
            };
            load_prop(p.world, &mut p.textures, &kit, key)
        })
        .collect();
    // One level's primitives are the next one's by material (bark, leaf core, leaf cards); a
    // part the coarser level lacks is dropped there.
    for pair in levels.windows(2) {
        let (fine, coarse) = (&pair[0], &pair[1]);
        for (k, &(mesh, _)) in fine.parts.iter().enumerate() {
            let link = match coarse.parts.get(k) {
                Some(&(next, _)) => {
                    let (a, b) = (fine.materials[k], coarse.materials[k]);
                    assert_eq!(
                        (a.base_color_texture, a.alpha_mode),
                        (b.base_color_texture, b.alpha_mode),
                        "{key}: part {k} keeps its material"
                    );
                    CoarserLevel::Mesh(next)
                }
                None => CoarserLevel::Dropped,
            };
            p.world.set_coarser_level(mesh, Some(link));
        }
    }
    levels
}

fn build(a: &Assets, gpu: &Headless) -> (World, Scene, Vec<Instance>, [u32; 4]) {
    let mut world = World::new(gpu.renderer());
    let mut p = Placer {
        world: &mut world,
        textures: Textures::default(),
        props: HashMap::new(),
        instances: Vec::new(),
    };
    // Grass tiles of 50 m around a lake of one tile, x −25..25, z −58..−8.
    let grass = ground(
        p.world,
        &mut p.textures,
        &a.terrain,
        "greyhaven.terrain.grass",
        50.0,
        4.0,
    );
    for i in -2..=2 {
        for j in -3..=0 {
            if (i, j) != (0, -1) {
                let at = Vec3::new(i as f32 * 50.0, 0.0, j as f32 * 50.0 + 17.0);
                p.add(&grass, Mat4::from_translation(at));
            }
        }
    }
    let lake_centre = Vec3::new(0.0, 0.0, -33.0);
    let plane = p
        .world
        .add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(50.0))));
    let bed = p
        .world
        .add_material(&StandardMaterial::color(Vec3::new(0.12, 0.1, 0.08)));
    p.add(
        &Prop {
            parts: vec![(plane, bed)],
            materials: vec![],
            max: Vec3::ZERO,
            bounds: vec![],
            wind_weights: false,
        },
        Mat4::from_translation(lake_centre - Vec3::Y * 1.5),
    );
    let water = p.world.add_water_material(&WaterMaterial::default());
    p.add(
        &Prop {
            parts: vec![(plane, water)],
            materials: vec![],
            max: Vec3::ZERO,
            bounds: vec![],
            wind_weights: false,
        },
        Mat4::from_translation(lake_centre),
    );
    let eye = Vec3::new(0.0, 2.5, 2.0);
    let target = Vec3::new(0.0, 1.0, -40.0);
    let conifer = tree(&mut p, &a.nature, "greyhaven.nature.tree.conifer");
    let broadleaf = tree(&mut p, &a.nature, "greyhaven.nature.tree.broadleaf");
    let pixels_per_radian = H as f32 / (2.0 * (FOV_Y.to_radians() / 2.0).tan());
    let mut levels = [0; 4];
    let mut placed = 0;
    let mut i = 0;
    while placed < 320 {
        i += 1;
        let at = Vec3::new(-75.0 + 150.0 * hash(i, 0), 0.0, -108.0 + 125.0 * hash(i, 1));
        let in_lake = at.x.abs() < 28.0 && (-61.0..-5.0).contains(&at.z);
        let at_eye = at.x.abs() < 20.0 && at.z > -8.0;
        if in_lake || at_eye {
            continue;
        }
        placed += 1;
        let chain = if hash(i, 2) < 0.6 {
            &conifer
        } else {
            &broadleaf
        };
        let scale = 0.8 + 0.4 * hash(i, 3);
        let radius = chain[0].max.length() * scale;
        let size = 2.0 * radius / at.distance(eye) * pixels_per_radian;
        let level = HAND_OVER.iter().take_while(|&&s| size < s).count();
        levels[level] += 1;
        let m = Mat4::from_scale_rotation_translation(
            Vec3::splat(scale),
            Quat::from_rotation_y(std::f32::consts::TAU * hash(i, 4)),
            at,
        );
        p.add(&chain[level], m);
    }
    let instances = std::mem::take(&mut p.instances);
    drop(p);
    let mut scene = daylight(eye, target, 10.0);
    scene.camera.fov_y = FOV_Y.to_radians();
    (world, scene, instances, levels)
}

fn image(frame: &render_engine::headless::Frame) -> image::RgbaImage {
    image::RgbaImage::from_raw(frame.width, frame.height, frame.rgba.clone()).unwrap()
}

pub(super) fn run(a: &Assets, gpu: &Headless, out: &Path) {
    let out = out.join("reflection-lod");
    std::fs::create_dir_all(&out).unwrap();
    let (mut world, scene, instances, levels) = build(a, gpu);
    println!(
        "{} instances; trees by camera level L0..L3: {levels:?}",
        instances.len()
    );
    println!(
        "\n| lod_bias | frame GPU ms p50 / p95 | water reflection GPU ms p50 / p95 | non-camera triangles |\n| ---: | ---: | ---: | ---: |"
    );
    let mut frames = Vec::new();
    for lod_bias in [0, 1] {
        let mut viewport = Viewport::new(gpu.renderer(), W, H);
        viewport.set_water_reflections(
            gpu.renderer(),
            Some(WaterReflections {
                lod_bias,
                ..WaterReflections::default()
            }),
        );
        let frame = gpu
            .render(&mut viewport, &world, &scene, &instances)
            .expect("render");
        let triangles = viewport.work().cpu_shadow_triangles;
        let ms = |mut v: Vec<f64>| {
            v.sort_by(f64::total_cmp);
            let p95 = v[(v.len() * 95 / 100).min(v.len() - 1)];
            format!("{:.2} / {:.2}", v[v.len() / 2], p95)
        };
        let times = match gpu.gpu_frame_times(
            &mut viewport,
            &mut world,
            &scene,
            &instances,
            super::frames(gpu, 300),
            None,
        ) {
            Ok(t) => {
                let labels = viewport.pass_labels();
                let reflection: Vec<f64> = t
                    .passes
                    .iter()
                    .map(|p| {
                        labels
                            .iter()
                            .zip(p)
                            .filter(|(l, _)| **l == "water reflection")
                            .map(|(_, ms)| ms)
                            .sum()
                    })
                    .collect();
                (ms(t.total), ms(reflection))
            }
            Err(e) => (e.to_string(), String::new()),
        };
        println!("| {lod_bias} | {} | {} | {triangles} |", times.0, times.1);
        let path = out.join(format!("bias{lod_bias}.png"));
        save(&frame, &path);
        frames.push(image(&frame));
    }
    // The lake's band of the frame, from just above the far bank: bias 0 over bias 1, then
    // their difference ×4. Above it the frames must not differ.
    let (top, height) = (H * 49 / 100, H / 4);
    let mut sheet = image::RgbaImage::new(W, 3 * height);
    for (k, f) in frames.iter().enumerate() {
        let crop = image::imageops::crop_imm(f, 0, top, W, height).to_image();
        image::imageops::replace(&mut sheet, &crop, 0, (k as u32 * height).into());
    }
    let mut changed = 0u64;
    for y in 0..height {
        for x in 0..W {
            let (p, q) = (
                frames[0].get_pixel(x, top + y),
                frames[1].get_pixel(x, top + y),
            );
            let d = |c: usize| (i32::from(p[c]) - i32::from(q[c])).unsigned_abs() * 4;
            if p != q {
                changed += 1;
            }
            sheet.put_pixel(
                x,
                2 * height + y,
                image::Rgba([
                    d(0).min(255) as u8,
                    d(1).min(255) as u8,
                    d(2).min(255) as u8,
                    255,
                ]),
            );
        }
    }
    let above_same =
        (0..top).all(|y| (0..W).all(|x| frames[0].get_pixel(x, y) == frames[1].get_pixel(x, y)));
    sheet.save(out.join("water-bias0-bias1-diff.png")).unwrap();
    println!(
        "\nlake band: {changed} of {} pixels differ; above it identical: {above_same}; images in {}",
        u64::from(W) * u64::from(height),
        out.display()
    );
}
