//! Foliage evidence scene (`docs/foliage.md`): a meadow of about 30 000 grass tufts (three
//! crossed double-sided blade cards each, authored normals up) around 60 trees (a trunk and a
//! canopy of 160 leaf cards with branch and leaf weights in their vertex colours), lit by a low
//! sun with the profile's cascades, at 1920×1080. Per quality profile it renders the frame to
//! `target/foliage/<profile>[-wind|-steady-wind|-height-fog|-shafts].png` and times 300 frames,
//! reporting median GPU ms for all passes and for the shadow, main and light-shaft passes alone.
//!
//! `cargo run --release --example foliage -- --quality low|medium|high` writes one JSON line
//! per profile. Add `--wind` (#273) for a gusting breeze or `--steady-wind` for one without
//! gusts. `--height-fog` (#279) compares the scene with ground fog and mist, and `--shafts`
//! compares that fog without and with the profile's light shafts. `--fog-rays` times the
//! CPU point-density and ray-transmittance references on the valley mist without a GPU.

use std::{hint::black_box, time::Instant};

use glam::{Mat4, Quat, Vec2, Vec3, Vec4};
use render_engine::{
    headless::Headless,
    height_fog::{HeightFog, MistShape, MistVolume, density, transmittance},
    material::{AlphaMode, BackFaceNormals, StandardMaterial},
    mesh::{MeshData, Shape},
    quality::QualityProfile,
    renderer::Viewport,
    scene::*,
    wind::{FoliageWind, Wind},
    world::{Instance, World},
};

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;
const FRAMES: usize = 300;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// A deterministic value in [0, 1) per index and stream.
fn hash(i: u32, stream: u32) -> f32 {
    let mut v = i.wrapping_mul(0x9e37_79b9) ^ stream.wrapping_mul(0x85eb_ca6b);
    v = (v ^ (v >> 16)).wrapping_mul(0x7feb_352d);
    v = (v ^ (v >> 15)).wrapping_mul(0x846c_a68b);
    ((v ^ (v >> 16)) >> 8) as f32 / 16_777_216.0
}

/// Three crossed blade cards, 0.6 m tall, normals up.
fn tuft() -> MeshData {
    let mut m = MeshData::default();
    for k in 0..3 {
        let (s, c) = (k as f32 * 60f32.to_radians()).sin_cos();
        let side = Vec3::new(c, 0.0, s);
        let base = m.positions.len() as u32;
        for (x, y) in [(-0.12, 0.0), (0.12, 0.0), (0.02, 0.6), (-0.02, 0.6)] {
            m.positions.push(side * x + Vec3::Y * y);
            m.normals.push(Vec3::Y);
            m.uvs.push(Vec2::new(x + 0.5, 1.0 - y));
        }
        m.indices.extend([0, 1, 2, 0, 2, 3].map(|i| base + i));
    }
    m
}

/// A canopy of 160 leaf cards around a point 5 m up, normals pointing out of the crown, branch
/// weight (red) growing outwards, leaf weight (green) 1, a phase (blue) per card.
fn canopy() -> MeshData {
    let mut m = MeshData::default();
    for i in 0..160u32 {
        let dir = Vec3::new(
            hash(i, 1) * 2.0 - 1.0,
            hash(i, 2) * 1.4 - 0.5,
            hash(i, 3) * 2.0 - 1.0,
        )
        .normalize_or(Vec3::Y);
        let r = 0.6 + 1.6 * hash(i, 4);
        let centre = Vec3::new(0.0, 5.0, 0.0) + dir * r;
        let tangent = dir.cross(Vec3::Y).normalize_or(Vec3::X);
        let bitangent = dir.cross(tangent);
        let base = m.positions.len() as u32;
        for (u, v) in [(-0.4, -0.4), (0.4, -0.4), (0.4, 0.4), (-0.4, 0.4)] {
            m.positions.push(centre + tangent * u + bitangent * v);
            m.normals.push(dir);
            m.uvs.push(Vec2::new(u + 0.5, v + 0.5));
            m.colors.push(Vec4::new(r / 2.2, 1.0, hash(i, 5), 1.0));
        }
        m.indices.extend([0, 1, 2, 0, 2, 3].map(|i| base + i));
    }
    m
}

fn scene(
    profile: QualityProfile,
    capabilities: &render_engine::quality::Capabilities,
    grove: bool,
) -> Scene {
    let mut scene = Scene {
        camera: Camera {
            eye: Vec3::new(0.0, 1.7, 0.0),
            // In the grove, towards the sun through the canopies.
            target: if grove {
                Vec3::new(-4.5, 4.2, -8.9)
            } else {
                Vec3::new(0.0, 1.2, -10.0)
            },
            up: Vec3::Y,
            fov_y: 55f32.to_radians(),
            near: 0.1,
            ev100: 12.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::TonyMcMapface,
        },
        clear_color: Vec3::new(0.45, 0.58, 0.75),
        sun: Some(Sun {
            direction: Vec3::new(0.4, -0.35, 0.8).normalize(),
            color: Vec3::new(1.0, 0.88, 0.72),
            illuminance: 30_000.0,
            shadows: Some(SunShadows::default()),
        }),
        ambient: Ambient {
            color: Vec3::new(0.7, 0.8, 1.0),
            brightness: 1_500.0,
        },
        point_lights: Vec::new(),
        spot_lights: Vec::new(),
        shadow_maps: ShadowMapSizes::default(),
        environment: None,
        fog: None,
        overlay: Vec::new(),
        time: 3.5,
        moon: None,
        sky: None,
    };
    profile.resolve(capabilities).apply(&mut scene);
    scene
}

/// The meadow's retained instances; `wind` gives the grass and the canopies their response.
/// The meadow's retained instances; `wind` gives the grass and the canopies their response,
/// `grove` adds 160 trees on a jittered 5 m grid between the camera and the sun.
fn build(world: &mut World, wind: bool, grove: bool) {
    let ground = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(240.0))));
    let soil = world.add_material(&StandardMaterial {
        base_color: Vec4::new(0.16, 0.13, 0.08, 1.0),
        perceptual_roughness: 0.95,
        ..StandardMaterial::default()
    });
    world.add_instance(Instance {
        mesh: ground,
        material: soil,
        world_from_local: Mat4::IDENTITY,
        skin: None,
        shadow: Default::default(),
        appearance: Default::default(),
        previous_world_from_local: None,
    });
    let foliage = |base_color: Vec3, wind: Option<FoliageWind>| StandardMaterial {
        base_color: base_color.extend(1.0),
        perceptual_roughness: 0.8,
        double_sided: true,
        back_face_normals: BackFaceNormals::Keep,
        alpha_mode: AlphaMode::Opaque,
        wind,
        ..StandardMaterial::default()
    };
    let grass = world.add_material(&foliage(
        Vec3::new(0.14, 0.32, 0.06),
        wind.then(|| FoliageWind::grass(0.6)),
    ));
    let leaves = world.add_material(&foliage(
        Vec3::new(0.10, 0.24, 0.05),
        wind.then(|| FoliageWind::tree(7.0)),
    ));
    let bark = world.add_material(&StandardMaterial {
        base_color: Vec4::new(0.20, 0.14, 0.09, 1.0),
        perceptual_roughness: 0.9,
        ..StandardMaterial::default()
    });
    let tuft = world.add_mesh(&tuft());
    let canopy = world.add_mesh(&canopy());
    let trunk = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::new(0.35, 5.0, 0.35))));
    let mut add = |mesh, material, transform| {
        world.add_instance(Instance {
            mesh,
            material,
            world_from_local: transform,
            skin: None,
            shadow: Default::default(),
            appearance: Default::default(),
            previous_world_from_local: None,
        });
    };
    // Grass in a 120 m square in front of the camera, jittered on a 0.7 m grid.
    for i in 0..30_000u32 {
        let (x, z) = ((i % 173) as f32, (i / 173) as f32);
        let p = Vec3::new(
            (x - 86.0) * 0.7 + hash(i, 6) * 0.6,
            0.0,
            -z * 0.7 - hash(i, 7) * 0.6 + 4.0,
        );
        let t = Mat4::from_scale_rotation_translation(
            Vec3::splat(0.7 + 0.6 * hash(i, 8)),
            Quat::from_rotation_y(hash(i, 9) * std::f32::consts::TAU),
            p,
        );
        add(tuft, grass, t);
    }
    let groves = if grove { 160 } else { 0 };
    for i in 0..60 + groves {
        let p = if i < 60 {
            Vec3::new(hash(i, 10) * 100.0 - 50.0, 0.0, -8.0 - hash(i, 11) * 100.0)
        } else {
            let k = i - 60;
            let (x, z) = ((k % 16) as f32, (k / 16) as f32);
            Vec3::new(
                -45.0 + x * 5.0 + hash(i, 13) * 3.0,
                0.0,
                -6.0 - z * 5.0 - hash(i, 14) * 3.0,
            )
        };
        let r = Quat::from_rotation_y(hash(i, 12) * std::f32::consts::TAU);
        add(
            trunk,
            bark,
            Mat4::from_rotation_translation(r, p + Vec3::Y * 2.5),
        );
        add(canopy, leaves, Mat4::from_rotation_translation(r, p));
    }
}

/// The forest's mist (#279, `--height-fog`): ground fog thickest below 0.5 m and thinning above,
/// glowing towards the sun, a soft valley box down the meadow and two patches of forest-floor
/// mist.
fn mist() -> HeightFog {
    HeightFog::new(Vec3::new(0.30, 0.34, 0.36), 0.035, 0.5, 0.23)
        .with_sun_glow(Vec4::new(1.0, 0.85, 0.62, 0.12), 6.0)
        .with_volume(MistVolume {
            shape: MistShape::Box {
                min: Vec3::new(-30.0, -1.0, -70.0),
                max: Vec3::new(30.0, 4.0, -20.0),
                falloff: 0.6,
                edge: 8.0,
            },
            density: 0.05,
        })
        .with_volume(MistVolume {
            shape: MistShape::Sphere {
                center: Vec3::new(-4.0, 0.0, -14.0),
                radius: 6.0,
            },
            density: 0.12,
        })
        .with_volume(MistVolume {
            shape: MistShape::Sphere {
                center: Vec3::new(7.0, 0.5, -24.0),
                radius: 8.0,
            },
            density: 0.08,
        })
}

/// Time the public point and ray references on a cross-section of the shipped valley mist.
fn fog_rays() {
    let fog = mist();
    let points: Vec<_> = (0..4096)
        .map(|i| {
            Vec3::new(
                100.0 * (hash(i, 0) - 0.5),
                14.0 * hash(i, 1) - 4.0,
                -90.0 * hash(i, 2),
            )
        })
        .collect();
    for (name, sample) in [
        ("density", density as fn(&HeightFog, Vec3) -> f32),
        ("transmittance", |fog, p| {
            transmittance(fog, Vec3::new(0.0, 1.7, 0.0), p)
        }),
    ] {
        let timings = (0..11)
            .map(|_| {
                let start = Instant::now();
                for _ in 0..32 {
                    for &p in black_box(&points) {
                        black_box(sample(black_box(&fog), p));
                    }
                }
                start.elapsed().as_secs_f64() * 1e9 / (32 * points.len()) as f64
            })
            .collect();
        println!(
            "{}",
            serde_json::json!({"reference": name, "ns_per_point": median(timings)})
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--fog-rays") {
        fog_rays();
        return;
    }
    let profiles: Vec<QualityProfile> = match args.iter().skip_while(|a| *a != "--quality").nth(1) {
        Some(name) => {
            vec![QualityProfile::from_name(name).expect("--quality low, medium or high")]
        }
        None => QualityProfile::ALL.to_vec(),
    };
    let steady_wind = args.iter().any(|a| a == "--steady-wind");
    let wind = steady_wind || args.iter().any(|a| a == "--wind");
    let shafts = args.iter().any(|a| a == "--shafts");
    let grove = args.iter().any(|a| a == "--grove");
    let fog = shafts || args.iter().any(|a| a == "--height-fog");
    let feature = wind || fog;
    let suffix = if shafts {
        "-shafts"
    } else if fog {
        "-height-fog"
    } else if steady_wind {
        "-steady-wind"
    } else {
        "-wind"
    };
    let grove_name = if grove { "-grove" } else { "" };
    let gpu = Headless::new().expect("a wgpu adapter");
    let renderer = gpu.renderer();
    let out = std::path::Path::new("target/foliage");
    std::fs::create_dir_all(out).expect("target/foliage");
    for profile in profiles {
        let scene = scene(profile, &renderer.capabilities(), grove);
        let mut result = serde_json::json!({ "profile": profile.name() });
        for on in [false, true].into_iter().filter(|on| !on || feature) {
            let mut world = World::new(renderer);
            build(&mut world, on && wind, grove);
            let mut viewport = Viewport::new(renderer, WIDTH, HEIGHT);
            if on && wind {
                viewport.set_wind(Some(Wind {
                    direction: Vec2::new(1.0, -0.4),
                    strength: 0.8,
                    gust_strength: if steady_wind {
                        0.0
                    } else {
                        Wind::default().gust_strength
                    },
                    ..Wind::default()
                }));
            }
            if fog && (on || shafts) {
                viewport.set_height_fog(Some(mist()));
            }
            if on && shafts {
                profile
                    .resolve(&renderer.capabilities())
                    .apply_light_shafts(&mut viewport);
            }
            let name = match (on, shafts) {
                (true, _) => format!("{}{grove_name}{suffix}", profile.name()),
                (false, true) => format!("{}{grove_name}-height-fog", profile.name()),
                (false, false) => format!("{}{grove_name}", profile.name()),
            };
            let frame = gpu
                .render(&mut viewport, &world, &scene, &[])
                .expect("frame");
            image::save_buffer(
                out.join(format!("{name}.png")),
                &frame.rgba,
                frame.width,
                frame.height,
                image::ColorType::Rgba8,
            )
            .expect("png");
            let Ok(times) =
                gpu.gpu_frame_times(&mut viewport, &mut world, &scene, &[], FRAMES, None)
            else {
                eprintln!("no timestamp queries: {name} rendered, not timed");
                continue;
            };
            let labels = viewport.pass_labels();
            let pass = |label: &str| {
                median(
                    times
                        .passes
                        .iter()
                        .map(|p| {
                            p.iter()
                                .zip(&labels)
                                .filter(|(_, l)| **l == label)
                                .map(|(ms, _)| ms)
                                .sum()
                        })
                        .collect(),
                )
            };
            result[if on { "on" } else { "off" }] = serde_json::json!({
                "gpu_ms": median(times.total.clone()),
                "shadow_ms": pass("shadow"),
                "mist_ms": pass("mist grid"),
                "lit_ms": pass("lit"),
                "shafts_ms": pass("light shafts") + pass("light shafts composite"),
            });
        }
        println!("{result}");
    }
}
