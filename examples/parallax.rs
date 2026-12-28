//! Cost of parallax mapping (#362): ambientCG's bricks (`assets/parallax/`, the oracle's
//! `parallax_mapping` material) on an 80 m ground seen from eye height, most of it at grazing
//! angles where the march takes the most layers, and on 120 one-metre cubes, under a low sun with
//! the profile's cascades and a sky-blue ambient light, at 1920×1080. Timed per quality
//! profile (median GPU ms over 300 frames, all passes) without a depth map (the normal map
//! alone), with Bevy's parallax occlusion mapping (16 layers), with the example's relief mapping
//! (32 layers, 4 steps), with parallax occlusion mapping fading out between 8 and 24 m
//! (`ParallaxFade`), and with occlusion and relief mapping writing their pixel depth offset (#382:
//! the cubes meet the ground along its relief, at the cost of early depth testing). Renders
//! `target/parallax/<profile>-<case>.png`. Evidence, not a gate.
//!
//! `cargo run --release --example parallax [-- --quality low|medium|high] [--case <name>] [--surface]`
//! Add `--surface` to replace the brick depth values with zero at the same texture resolution.

use glam::{Mat4, Quat, Vec2, Vec3, Vec4};
use render_engine::{
    headless::Headless,
    material::{ParallaxFade, ParallaxMappingMethod, Sampler, StandardMaterial, TextureData},
    mesh::{MeshData, Shape},
    quality::QualityProfile,
    renderer::Viewport,
    scene::*,
    world::{Instance, World},
};
use render_engine_kits::texture::{Encoding, decode};

const FRAMES: usize = 300;

/// A case: its name and how it changes the bricks.
type Case = (&'static str, fn(StandardMaterial) -> StandardMaterial);

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn hash(i: u32, stream: u32) -> f32 {
    let mut v = i.wrapping_mul(0x9e37_79b9) ^ stream.wrapping_mul(0x85eb_ca6b);
    v = (v ^ (v >> 16)).wrapping_mul(0x7feb_352d);
    v = (v ^ (v >> 15)).wrapping_mul(0x846c_a68b);
    ((v ^ (v >> 16)) >> 8) as f32 / 16_777_216.0
}

fn texture(map: &str, srgb: bool) -> TextureData {
    let path = format!("assets/parallax/bricks.{map}.png");
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    decode(&bytes, srgb, Sampler::default(), Encoding::Rgba8).expect("a PNG")
}

/// The ground, its UVs in metres (one repeat a metre), with tangents.
fn ground(size: f32) -> MeshData {
    let mut mesh = MeshData::shape(Shape::Plane(Vec2::splat(size)));
    mesh.uvs = mesh.positions.iter().map(|p| Vec2::new(p.x, p.z)).collect();
    mesh.generate_tangents().expect("tangents");
    mesh
}

/// A metre cube, one repeat a face, with tangents.
fn cube() -> MeshData {
    let mut mesh = MeshData::shape(Shape::Cuboid(Vec3::ONE));
    mesh.uvs = mesh
        .positions
        .iter()
        .zip(&mesh.normals)
        .map(|(p, n)| {
            let p = *p + Vec3::splat(0.5);
            if n.y.abs() > 0.5 {
                Vec2::new(p.x, p.z)
            } else {
                let right = Vec3::Y.cross(*n);
                let across = if right.dot(Vec3::ONE) > 0.0 {
                    right.dot(p)
                } else {
                    1.0 + right.dot(p)
                };
                Vec2::new(across, 1.0 - p.y)
            }
        })
        .collect();
    mesh.generate_tangents().expect("tangents");
    mesh
}

fn build(
    world: &mut World,
    surface: bool,
    parallax: impl Fn(StandardMaterial) -> StandardMaterial,
) {
    let bricks = StandardMaterial {
        base_color: Vec4::ONE,
        perceptual_roughness: 1.0,
        base_color_texture: Some(world.add_texture(&texture("baseColor", true))),
        metallic_roughness_texture: Some(world.add_texture(&texture("orm", false))),
        normal_map_texture: Some(world.add_texture(&texture("normal", false))),
        ..StandardMaterial::default()
    };
    let mut field = texture("depth", false);
    if surface {
        for level in &mut field.levels {
            level.fill(0);
        }
    }
    let depth = world.add_texture(&field);
    let material = world.add_material(&parallax(StandardMaterial {
        depth_map: Some(depth),
        ..bricks
    }));
    let ground = world.add_mesh(&ground(80.0));
    let cube = world.add_mesh(&cube());
    let mut add = |mesh, m| {
        world.add_instance(Instance {
            mesh,
            material,
            world_from_local: m,
            skin: None,
            shadow: Default::default(),
            appearance: Default::default(),
            previous_world_from_local: None,
        });
    };
    add(ground, Mat4::IDENTITY);
    for i in 0..120u32 {
        let at = Vec3::new(hash(i, 1) * 40.0 - 20.0, 0.5, -hash(i, 2) * 40.0 - 1.0);
        let turn = Quat::from_rotation_y(hash(i, 3) * std::f32::consts::TAU);
        add(cube, Mat4::from_rotation_translation(turn, at));
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let surface = args.iter().any(|arg| arg == "--surface");
    let profiles: Vec<QualityProfile> = match args.iter().skip_while(|a| *a != "--quality").nth(1) {
        Some(name) => {
            vec![QualityProfile::from_name(name).expect("--quality low, medium or high")]
        }
        None => QualityProfile::ALL.to_vec(),
    };
    let gpu = Headless::new().expect("a wgpu adapter");
    let renderer = gpu.renderer();
    let out = std::path::Path::new("target/parallax");
    std::fs::create_dir_all(out).expect("target/parallax");
    let only = args.iter().skip_while(|a| *a != "--case").nth(1).cloned();
    let cases: [Case; 6] = [
        ("normal_map", |m| StandardMaterial {
            depth_map: None,
            ..m
        }),
        ("occlusion", |m| m),
        ("relief", |m| StandardMaterial {
            parallax_depth_scale: 0.09,
            parallax_mapping_method: ParallaxMappingMethod::Relief { max_steps: 4 },
            max_parallax_layer_count: 32.0,
            ..m
        }),
        ("occlusion_fade", |m| StandardMaterial {
            parallax_fade: Some(ParallaxFade {
                start: 8.0,
                end: 24.0,
            }),
            ..m
        }),
        ("occlusion_offset", |m| StandardMaterial {
            parallax_depth_offset: true,
            ..m
        }),
        ("relief_offset", |m| StandardMaterial {
            parallax_depth_scale: 0.09,
            parallax_mapping_method: ParallaxMappingMethod::Relief { max_steps: 4 },
            max_parallax_layer_count: 32.0,
            parallax_depth_offset: true,
            ..m
        }),
    ];
    let cases: Vec<Case> = cases
        .into_iter()
        .filter(|(name, _)| only.as_deref().is_none_or(|o| o == *name))
        .collect();
    assert!(!cases.is_empty(), "--case: no case {only:?}");
    for profile in profiles {
        let mut scene = Scene {
            camera: Camera {
                eye: Vec3::new(0.0, 1.7, 3.0),
                target: Vec3::new(0.0, 0.6, -10.0),
                up: Vec3::Y,
                fov_y: 55f32.to_radians(),
                near: 0.1,
                ev100: 11.0,
                shadow_filter: ShadowFilter::Gaussian,
                tonemapping: Tonemapping::TonyMcMapface,
            },
            clear_color: Vec3::new(0.45, 0.5, 0.55),
            sun: Some(Sun {
                direction: Vec3::new(0.45, -0.3, -0.85).normalize(),
                color: Vec3::new(1.0, 0.92, 0.8),
                illuminance: 10_000.0,
                shadows: Some(SunShadows::default()),
            }),
            ambient: Ambient {
                color: Vec3::new(0.7, 0.8, 1.0),
                brightness: 600.0,
            },
            point_lights: Vec::new(),
            spot_lights: Vec::new(),
            shadow_maps: ShadowMapSizes::default(),
            environment: None,
            fog: None,
            overlay: Vec::new(),
            time: 0.0,
            moon: None,
            sky: None,
        };
        let resolved = profile.resolve(&renderer.capabilities());
        resolved.apply(&mut scene);
        let mut result = serde_json::json!({ "profile": profile.name() });
        for &(name, parallax) in &cases {
            let mut world = World::new(renderer);
            build(&mut world, surface, parallax);
            let name = if surface {
                format!("{name}_surface")
            } else {
                name.to_owned()
            };
            resolved.apply_textures(&mut world);
            let mut viewport = Viewport::new(renderer, 1920, 1080);
            let frame = gpu
                .render(&mut viewport, &world, &scene, &[])
                .expect("frame");
            image::save_buffer(
                out.join(format!("{}-{name}.png", profile.name())),
                &frame.rgba,
                frame.width,
                frame.height,
                image::ColorType::Rgba8,
            )
            .expect("png");
            if let Ok(times) =
                gpu.gpu_frame_times(&mut viewport, &mut world, &scene, &[], FRAMES, None)
            {
                result[name] = serde_json::json!(median(times.total.clone()));
            }
        }
        println!("{result}");
    }
}
