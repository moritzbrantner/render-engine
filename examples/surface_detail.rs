//! Detail normals and moss and wetness masks (#314; evidence, not a gate): a close-up ruin corner
//! of the committed procedural stone and bark (`assets/materials/`, the kit's physical scale), the
//! ground and blocks UV-mapped with mesh tangents, a boulder triplanar-mapped, under a low sun,
//! rendered and timed at 1920×1080 without surface detail (`off`), with a tiling detail normal
//! map on every material (`detail`), plus moss from a mask on the up-facing stone and ground
//! (`moss`), plus wetness (`wet`: the ground from the mask's puddles and below 0.25 m, everything a
//! little damp).
//!
//! ```text
//! cargo run --release --example surface_detail [-- <out dir>]   # default target/surface_detail
//! cargo run --release --example surface_detail -- --first-draw [--warm-up]   # first-draw CPU (#322)
//! ```
//!
//! Writes `<out>/<variant>.png` and `<out>/report.json`: per variant the median GPU time over 300
//! frames, of the frame and of the main pass (`docs/surface-detail.md` has a run).

use glam::{Mat4, Quat, Vec2, Vec3, Vec4};
use render_engine::{
    headless::Headless,
    material::*,
    mesh::{MeshData, Shape},
    renderer::{Viewport, Warmup},
    scene::*,
    wgpu,
    world::{Instance, TextureId, World},
};
use std::{path::PathBuf, time::Instant};

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;
const FRAMES: usize = 300;
/// Texels per side of the generated detail normal map and mask.
const DETAIL: u32 = 256;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// A PNG under `assets/materials/textures` with its box-filtered mip chain.
fn texture(name: &str, srgb: bool) -> TextureData {
    let file = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("assets/materials/textures")
        .join(name);
    let image = image::open(&file)
        .unwrap_or_else(|e| panic!("{}: {e}", file.display()))
        .to_rgba8();
    let (width, height) = image.dimensions();
    mipmapped(width, height, image.into_raw(), srgb)
}

fn mipmapped(width: u32, height: u32, level0: Vec<u8>, srgb: bool) -> TextureData {
    let (mut w, mut h) = (width, height);
    let mut levels = vec![level0];
    while w > 1 || h > 1 {
        let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
        let prev = levels.last().unwrap();
        let mut next = Vec::with_capacity((nw * nh * 4) as usize);
        for y in 0..nh {
            for x in 0..nw {
                for c in 0..4 {
                    let mut sum = 0u32;
                    for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                        let (sx, sy) = ((2 * x + dx).min(w - 1), (2 * y + dy).min(h - 1));
                        sum += u32::from(prev[((sy * w + sx) * 4 + c) as usize]);
                    }
                    next.push(((sum + 2) / 4) as u8);
                }
            }
        }
        levels.push(next);
        (w, h) = (nw, nh);
    }
    TextureData {
        width,
        height,
        format: if srgb {
            wgpu::TextureFormat::Rgba8UnormSrgb
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        },
        levels,
        sampler: Sampler::default(),
    }
}

fn hash(x: i32, y: i32, salt: u32) -> f32 {
    let mut v = (x as u32).wrapping_mul(0x9e37_79b9)
        ^ (y as u32).wrapping_mul(0x85eb_ca6b)
        ^ salt.wrapping_mul(0xc2b2_ae35);
    v = (v ^ (v >> 16)).wrapping_mul(0x7feb_352d);
    v = (v ^ (v >> 15)).wrapping_mul(0x846c_a68b);
    ((v ^ (v >> 16)) >> 8) as f32 / 16_777_216.0
}

/// Tileable value-noise fBm at texel (x, y) of a `DETAIL`² map, `octaves` from `cells` per side.
fn fbm(x: f32, y: f32, cells: u32, octaves: u32, salt: u32) -> f32 {
    let (mut sum, mut amplitude, mut total) = (0.0, 1.0, 0.0);
    for o in 0..octaves {
        let n = (cells << o) as i32;
        let (u, v) = (x / DETAIL as f32 * n as f32, y / DETAIL as f32 * n as f32);
        let (i, j) = (u.floor() as i32, v.floor() as i32);
        let (fu, fv) = (u - i as f32, v - j as f32);
        let (su, sv) = (fu * fu * (3.0 - 2.0 * fu), fv * fv * (3.0 - 2.0 * fv));
        let at = |a: i32, b: i32| hash(a.rem_euclid(n), b.rem_euclid(n), salt + o);
        let top = at(i, j) + (at(i + 1, j) - at(i, j)) * su;
        let bottom = at(i, j + 1) + (at(i + 1, j + 1) - at(i, j + 1)) * su;
        sum += amplitude * (top + (bottom - top) * sv);
        total += amplitude;
        amplitude *= 0.5;
    }
    sum / total
}

/// A tiling detail normal map: fine grit and pitting from a few octaves of value noise.
fn detail_normals() -> TextureData {
    let height = |x: f32, y: f32| fbm(x, y, 16, 4, 7);
    let mut texels = Vec::with_capacity((DETAIL * DETAIL * 4) as usize);
    for y in 0..DETAIL {
        for x in 0..DETAIL {
            let (fx, fy) = (x as f32, y as f32);
            // Wrapped central differences; ±Y up (OpenGL), heights scaled to a bumpy slope.
            let dx = height((fx + 1.0) % DETAIL as f32, fy)
                - height((fx + DETAIL as f32 - 1.0) % DETAIL as f32, fy);
            let dy = height(fx, (fy + 1.0) % DETAIL as f32)
                - height(fx, (fy + DETAIL as f32 - 1.0) % DETAIL as f32);
            let n = Vec3::new(-dx * 12.0, dy * 12.0, 1.0).normalize() * 0.5 + 0.5;
            texels.extend([n.x, n.y, n.z].map(|c| (c * 255.0).round() as u8));
            texels.push(255);
        }
    }
    mipmapped(DETAIL, DETAIL, texels, false)
}

/// The surface mask: R moss patches, G puddles, both soft-edged.
fn surface_mask() -> TextureData {
    let mut texels = Vec::with_capacity((DETAIL * DETAIL * 4) as usize);
    for y in 0..DETAIL {
        for x in 0..DETAIL {
            let (fx, fy) = (x as f32, y as f32);
            let smooth = |a: f32, b: f32, v: f32| {
                let t = ((v - a) / (b - a)).clamp(0.0, 1.0);
                t * t * (3.0 - 2.0 * t)
            };
            let moss = smooth(0.42, 0.6, fbm(fx, fy, 4, 4, 11));
            let wet = smooth(0.5, 0.62, fbm(fx, fy, 3, 3, 23));
            texels.extend([moss, wet, 0.0].map(|c| (c * 255.0).round() as u8));
            texels.push(255);
        }
    }
    mipmapped(DETAIL, DETAIL, texels, false)
}

/// UVs from the positions along each vertex's dominant normal axis, `repeat` metres a tile, and
/// MikkTSpace tangents (quads per face: no triangle straddles two projections).
fn box_mapped(mut mesh: MeshData, scale: Vec3, repeat: f32) -> MeshData {
    for p in &mut mesh.positions {
        *p *= scale;
    }
    mesh.uvs = mesh
        .positions
        .iter()
        .zip(&mesh.normals)
        .map(|(p, n)| {
            let a = n.abs();
            let uv = if a.y >= a.x && a.y >= a.z {
                Vec2::new(p.x, p.z)
            } else if a.x >= a.z {
                Vec2::new(p.z * n.x.signum(), -p.y)
            } else {
                Vec2::new(-p.x * n.z.signum(), -p.y)
            };
            uv / repeat
        })
        .collect();
    mesh.generate_tangents().expect("tangents");
    mesh
}

struct Kit {
    stone: [TextureId; 3],
    bark: [TextureId; 3],
    detail: TextureId,
    mask: TextureId,
}

#[derive(Clone, Copy, PartialEq, PartialOrd)]
enum Variant {
    Off,
    Detail,
    Moss,
    Wet,
}

fn material(
    kit: &Kit,
    maps: [TextureId; 3],
    variant: Variant,
    detail_scale: f32,
    ground: bool,
) -> StandardMaterial {
    let [base, normal, orm] = maps;
    StandardMaterial {
        base_color_texture: Some(base),
        normal_map_texture: Some(normal),
        metallic_roughness_texture: Some(orm),
        occlusion_texture: Some(orm),
        perceptual_roughness: 1.0,
        metallic: 1.0,
        detail_normal: (variant >= Variant::Detail).then(|| DetailNormal {
            strength: 0.8,
            ..DetailNormal::new(kit.detail, detail_scale)
        }),
        moss: (variant >= Variant::Moss).then_some(Moss {
            mask: SurfaceMask::Texture(Channel::R),
            ..Moss::FOREST
        }),
        wetness: (variant >= Variant::Wet).then_some(if ground {
            Wetness {
                mask: SurfaceMask::Texture(Channel::G),
                height: Some(WetHeight {
                    level: 0.25,
                    fade: 0.3,
                }),
                ..Wetness::SOAKED
            }
        } else {
            Wetness {
                amount: 0.35,
                ..Wetness::SOAKED
            }
        }),
        surface_mask_texture: (variant >= Variant::Moss).then_some(kit.mask),
        ..StandardMaterial::default()
    }
}

/// Builds the ruin; returns its materials.
fn build(world: &mut World, kit: &Kit, variant: Variant) -> Vec<StandardMaterial> {
    let mut materials = Vec::new();
    let mut add = |mesh: &MeshData, material: StandardMaterial, m: Mat4| {
        let mesh = world.add_mesh(mesh);
        materials.push(material);
        let material = world.add_material(&material);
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
    // Ground: the rock at its 3 m repeat, detail every 0.25 m.
    let ground = box_mapped(
        MeshData::shape(Shape::Plane(Vec2::splat(40.0))),
        Vec3::ONE,
        3.0,
    );
    add(
        &ground,
        material(kit, kit.stone, variant, 12.0, true),
        Mat4::IDENTITY,
    );
    // Ruin blocks: rock at 3 m, a low wall of three and a fallen one.
    let block = |size: Vec3| box_mapped(MeshData::shape(Shape::Cuboid(Vec3::ONE)), size, 3.0);
    for (size, at, yaw) in [
        (Vec3::new(1.6, 0.9, 0.7), Vec3::new(-1.4, 0.45, -3.2), 0.1),
        (Vec3::new(1.4, 0.8, 0.7), Vec3::new(0.2, 0.4, -3.6), -0.05),
        (Vec3::new(1.5, 0.6, 0.7), Vec3::new(-1.0, 1.2, -3.4), 0.2),
        (Vec3::new(1.2, 0.5, 0.8), Vec3::new(1.6, 0.25, -2.2), 0.7),
    ] {
        add(
            &block(size),
            material(kit, kit.stone, variant, 12.0, false),
            Mat4::from_rotation_translation(Quat::from_rotation_y(yaw), at),
        );
    }
    // A trunk: oak bark at its 1.5 m repeat, detail every 0.25 m.
    let trunk = box_mapped(
        MeshData::shape(Shape::Cuboid(Vec3::ONE)),
        Vec3::new(0.6, 4.0, 0.6),
        1.5,
    );
    add(
        &trunk,
        material(kit, kit.bark, variant, 6.0, false),
        Mat4::from_rotation_translation(Quat::from_rotation_y(0.4), Vec3::new(2.6, 2.0, -4.5)),
    );
    // A boulder, triplanar at 3 m: the world-mapped detail.
    let boulder = MeshData::shape(Shape::Sphere {
        radius: 0.8,
        sectors: 48,
        stacks: 24,
    });
    let mut stone = material(kit, kit.stone, variant, 12.0, false);
    stone.sampling = Some(Sampling {
        mapping: Mapping::Triplanar {
            metres_per_tile: 3.0,
            sharpness: 4.0,
            skip_below: 0.05,
        },
        ..Sampling::default()
    });
    add(
        &boulder,
        stone,
        Mat4::from_scale_rotation_translation(
            Vec3::new(1.0, 0.7, 1.0),
            Quat::IDENTITY,
            Vec3::new(-2.4, 0.35, -1.6),
        ),
    );
    materials
}

fn scene() -> Scene {
    Scene {
        camera: Camera {
            eye: Vec3::new(-0.3, 1.5, 0.6),
            target: Vec3::new(-0.6, 0.4, -3.0),
            up: Vec3::Y,
            fov_y: 50f32.to_radians(),
            near: 0.05,
            ev100: 13.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::TonyMcMapface,
        },
        clear_color: Vec3::new(0.45, 0.55, 0.7),
        sun: Some(Sun {
            direction: Vec3::new(0.6, -0.35, -0.5).normalize(),
            color: Vec3::new(1.0, 0.9, 0.78),
            illuminance: 40_000.0,
            shadows: Some(SunShadows::default()),
        }),
        ambient: Ambient {
            color: Vec3::new(0.7, 0.8, 1.0),
            brightness: 2_500.0,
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
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--first-draw") {
        first_draw(args.iter().any(|a| a == "--warm-up"));
        return;
    }
    let out = PathBuf::from(
        std::env::args()
            .nth(1)
            .unwrap_or_else(|| "target/surface_detail".into()),
    );
    std::fs::create_dir_all(&out).expect("output directory");
    let gpu = Headless::new().expect("a wgpu adapter");
    let renderer = gpu.renderer();
    let scene = scene();
    let mut report = serde_json::Map::new();
    for (name, variant) in [
        ("off", Variant::Off),
        ("detail", Variant::Detail),
        ("moss", Variant::Moss),
        ("wet", Variant::Wet),
    ] {
        let mut world = World::new(renderer);
        world.set_texture_anisotropy(8);
        let mut maps = |name: &str| {
            [
                world.add_texture(&texture(&format!("{name}.baseColor.png"), true)),
                world.add_texture(&texture(&format!("{name}.normal.png"), false)),
                world.add_texture(&texture(&format!("{name}.orm.png"), false)),
            ]
        };
        let (stone, bark) = (maps("stone.rock"), maps("wood.bark.oak"));
        let kit = Kit {
            stone,
            bark,
            detail: world.add_texture(&detail_normals()),
            mask: world.add_texture(&surface_mask()),
        };
        let _ = build(&mut world, &kit, variant);
        let mut viewport = Viewport::new(renderer, WIDTH, HEIGHT);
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
        let mut row = serde_json::Map::new();
        if let Ok(times) = gpu.gpu_frame_times(&mut viewport, &mut world, &scene, &[], FRAMES, None)
        {
            let labels = viewport.pass_labels();
            let main: Vec<usize> = (0..labels.len())
                .filter(|&k| labels[k].starts_with("lit") || labels[k] == "main")
                .collect();
            row.insert("frame_ms".into(), median(times.total.clone()).into());
            row.insert(
                "main_pass_ms".into(),
                median(
                    times
                        .passes
                        .iter()
                        .map(|p| main.iter().map(|&k| p[k]).sum())
                        .collect(),
                )
                .into(),
            );
            row.insert(
                "main_passes".into(),
                main.iter().map(|&k| labels[k]).collect::<Vec<_>>().into(),
            );
        }
        println!("{name}: {}", serde_json::Value::Object(row.clone()));
        report.insert(name.into(), row.into());
    }
    let json = serde_json::to_string_pretty(&serde_json::Value::Object(report)).unwrap();
    std::fs::write(out.join("report.json"), json).expect("report");
}

/// Frames `--first-draw` renders before and after the dressing arrives.
const FIRST_DRAW_FRAMES: usize = 10;

/// The dressing's own draws (#322): a cut-out double-sided card and a blended pane, the alpha
/// and face variants a plain ground and ruin do not draw with.
fn dressing(world: &mut World, kit: &Kit) -> Vec<StandardMaterial> {
    let card = StandardMaterial {
        base_color_texture: Some(kit.mask),
        alpha_mode: AlphaMode::Mask(0.3),
        double_sided: true,
        ..material(kit, kit.bark, Variant::Wet, 6.0, false)
    };
    let pane = StandardMaterial {
        base_color: Vec4::new(0.6, 0.7, 0.8, 0.4),
        alpha_mode: AlphaMode::Blend,
        ..StandardMaterial::default()
    };
    let plane = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(1.2))));
    for (material, at) in [
        (card, Vec3::new(1.0, 0.8, -1.5)),
        (pane, Vec3::new(-0.6, 0.9, -1.0)),
    ] {
        let material = world.add_material(&material);
        world.add_instance(Instance {
            mesh: plane,
            material,
            world_from_local: Mat4::from_rotation_translation(
                Quat::from_rotation_x(90f32.to_radians()),
                at,
            ),
            skin: None,
            shadow: Default::default(),
            appearance: Default::default(),
            previous_world_from_local: None,
        });
    }
    vec![card, pane]
}

/// `--first-draw [--warm-up]` (#322): the stall worldgen#154 measured, natively. A plain ruin
/// (`off`) draws for [`FIRST_DRAW_FRAMES`] frames, then the dressed one (`wet`: detail normals,
/// moss, wetness, triplanar sampling, plus a cut-out double-sided card and a blended pane)
/// replaces it, as when detail maps arrive mid-flight. Prints each frame's CPU milliseconds
/// (`prepare`, `encode` and submit, where pipelines compile) and its GPU wait. With `--warm-up`
/// the game declares the dressing's materials before the first frame
/// (`Warmup::of(&world).materials(..)`), as it would at kit load. Run with an empty driver shader
/// cache for a cold start (NVIDIA: `__GL_SHADER_DISK_CACHE_PATH=<empty dir>`).
fn first_draw(warm_up: bool) {
    let gpu = Headless::new().expect("a wgpu adapter");
    let renderer = gpu.renderer();
    let scene = scene();
    let kit_of = |world: &mut World| {
        let mut maps = |name: &str| {
            [
                world.add_texture(&texture(&format!("{name}.baseColor.png"), true)),
                world.add_texture(&texture(&format!("{name}.normal.png"), false)),
                world.add_texture(&texture(&format!("{name}.orm.png"), false)),
            ]
        };
        let (stone, bark) = (maps("stone.rock"), maps("wood.bark.oak"));
        Kit {
            stone,
            bark,
            detail: world.add_texture(&detail_normals()),
            mask: world.add_texture(&surface_mask()),
        }
    };
    let mut plain = World::new(renderer);
    let kit = kit_of(&mut plain);
    build(&mut plain, &kit, Variant::Off);
    let mut dressed = World::new(renderer);
    let kit = kit_of(&mut dressed);
    let mut declared = build(&mut dressed, &kit, Variant::Wet);
    declared.extend(dressing(&mut dressed, &kit));
    let mut viewport = Viewport::new(renderer, WIDTH, HEIGHT);
    let t = Instant::now();
    let warmed =
        warm_up.then(|| renderer.warm_up(&viewport, &Warmup::of(&plain).materials(&declared)));
    let warm_up_ms = t.elapsed().as_secs_f64() * 1e3;
    let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("first draw target"),
        size: wgpu::Extent3d {
            width: WIDTH,
            height: HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: render_engine::headless::COLOR_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    let mut cpu = Vec::new();
    let mut wait = Vec::new();
    for i in 0..2 * FIRST_DRAW_FRAMES {
        let world = if i < FIRST_DRAW_FRAMES {
            &plain
        } else {
            &dressed
        };
        let t = Instant::now();
        renderer.prepare(&mut viewport, world, &scene, &[]);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        renderer.encode(&mut encoder, &viewport, world, &view, None);
        gpu.queue.submit([encoder.finish()]);
        cpu.push(t.elapsed().as_secs_f64() * 1e3);
        let t = Instant::now();
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("GPU done");
        wait.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let max = |v: &[f64]| v.iter().copied().fold(0.0, f64::max);
    let n = FIRST_DRAW_FRAMES;
    println!(
        "{} ({:?}), {}: first frame CPU {:.1} ms (GPU wait {:.1}); plain frames 2–{n} max {:.1} ms; \
         the dressing's first frame CPU {:.1} ms (GPU wait {:.1}), its next frames max {:.1} ms; \
         pipelines compiled {}",
        gpu.adapter.name,
        gpu.adapter.backend,
        match warmed {
            Some(count) => format!("warm-up {count} pipelines in {warm_up_ms:.0} ms"),
            None => "no warm-up".to_owned(),
        },
        cpu[0],
        wait[0],
        max(&cpu[1..n]),
        cpu[n],
        wait[n],
        max(&cpu[n + 1..]),
        renderer.compiled_pipelines(),
    );
}
