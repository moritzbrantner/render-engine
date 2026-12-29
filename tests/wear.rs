//! Outpost kit wear (#215): the roof's unit drop against mmorpg's TypeScript reference
//! (`web/src/world/outpost-wear.ts`) on the CPU, the shader's drop against the CPU's on whatever
//! adapter is available, and a material at no wear drawn exactly as one without.

use glam::{Mat4, Vec2, Vec3, Vec4};
use render_engine::{
    headless::{Frame, Headless},
    material::{roof_wear, *},
    mesh::*,
    renderer::Viewport,
    scene::*,
    world::*,
};

/// (unit, uv, seam, origin, wear) and what mmorpg's `outpost-wear.ts` computes for them: the
/// placement key, the tile, `roofUnitHash`, `roofUnitGone` and the recess tone's byte
/// (`lowbias32(h) & 255`). Generated with bun from that file (its exported `lowbias32`,
/// `roofUnitHash`, `roofUnitGone`, and its GLSL's placement and tile keys in f32).
#[allow(clippy::type_complexity)]
const REFERENCE: [(u32, Vec2, bool, Vec3, f32, u32, [u32; 2], u32, bool, u32); 10] = [
    (
        0,
        Vec2::new(0.25, 0.5),
        false,
        Vec3::new(0.0, 0.0, 0.0),
        1.0,
        0x00000000,
        [32768, 32768],
        0x846ad56a,
        false,
        103,
    ),
    (
        5,
        Vec2::new(3.9, 1.2),
        false,
        Vec3::new(12.34, 0.5, -7.89),
        0.5,
        0xa89197b9,
        [32771, 32769],
        0x8eff048e,
        false,
        237,
    ),
    (
        63,
        Vec2::new(-2.3, 7.75),
        false,
        Vec3::new(-101.256, 3.004, 55.5),
        1.0,
        0x65b0225c,
        [32765, 32775],
        0x76a3077c,
        false,
        173,
    ),
    (
        17,
        Vec2::new(0.97, 2.1),
        true,
        Vec3::new(1.0, 2.0, 3.0),
        0.25,
        0x8a6aa218,
        [32769, 32770],
        0xdff26396,
        false,
        158,
    ),
    (
        17,
        Vec2::new(1.02, 2.1),
        true,
        Vec3::new(1.0, 2.0, 3.0),
        0.25,
        0x8a6aa218,
        [32769, 32770],
        0xdff26396,
        false,
        158,
    ),
    (
        42,
        Vec2::new(11.5, 0.01),
        false,
        Vec3::new(-0.005, -0.004, 0.006),
        0.8,
        0x04f9ffb7,
        [32779, 32768],
        0xc176dfad,
        false,
        36,
    ),
    (
        31,
        Vec2::new(100.25, -40.75),
        true,
        Vec3::new(2048.125, 9.875, -4096.5),
        1.0,
        0x0f54235f,
        [32868, 32727],
        0x9cf10fa2,
        false,
        105,
    ),
    (
        8,
        Vec2::new(6.6, 3.3),
        false,
        Vec3::new(0.1, 0.2, 0.3),
        0.07,
        0xae5f70bc,
        [32774, 32771],
        0x73da05a3,
        false,
        65,
    ),
    (
        23,
        Vec2::new(2.4, 5.6),
        false,
        Vec3::new(3.21, -0.5, 9.99),
        1.0,
        0x28d9eb4e,
        [32770, 32773],
        0x05d2c3e2,
        true,
        2,
    ),
    (
        27,
        Vec2::new(2.4, 5.6),
        false,
        Vec3::new(3.21, -0.5, 9.99),
        0.5,
        0x28d9eb4e,
        [32770, 32773],
        0x01296a64,
        true,
        162,
    ),
];

#[test]
fn the_roof_drop_matches_the_typescript_reference() {
    for (unit, uv, seam, origin, wear, placement, tile, h, gone, tone) in REFERENCE {
        let at = format!("unit {unit} at {uv} (seam {seam}) of {origin}");
        assert_eq!(roof_wear::placement(origin), placement, "{at}: placement");
        assert_eq!(roof_wear::tile(uv, seam), tile, "{at}: tile");
        assert_eq!(roof_wear::hash(unit, tile, placement), h, "{at}: hash");
        assert_eq!(roof_wear::gone(h, wear), gone, "{at}: gone at {wear}");
        let expected = 0.39 + 0.61 * tone as f32 / 255.0;
        assert!((roof_wear::recess_tone(h) - expected).abs() < 1e-6, "{at}");
    }
}

/// Tiles across and down the test roof, units per tile row and column, and texels per unit.
const TILES: u32 = 8;
const UNITS: u32 = 8;
const TEXELS: u32 = 8;
/// Frame pixels per tile: units cover 8 × 8 pixels.
const PIXELS: u32 = 64;
const SIZE: u32 = TILES * PIXELS;

/// The unit in row `row`, column `col` of the test mask: seven per row, the eighth column the
/// first one again, so in every row one unit straddles the 1 m seam as in the kit's masks.
fn unit(row: u32, col: u32) -> u32 {
    row * (UNITS - 1) + col % (UNITS - 1)
}

/// A mask of [`unit`]s (R `(k + 0.5) / 64`), no grime (G 0), moss from `moss` (B) and
/// a hole everywhere (A 1).
fn test_mask(moss: u8) -> TextureData {
    let side = UNITS * TEXELS;
    let mut texels = Vec::with_capacity((side * side * 4) as usize);
    for y in 0..side {
        for x in 0..side {
            let id = unit(y / TEXELS, x / TEXELS) as f32;
            texels.extend([((id + 0.5) / 64.0 * 255.0).round() as u8, 0, moss, 255]);
        }
    }
    TextureData {
        width: side,
        height: side,
        format: wgpu::TextureFormat::Rgba8Unorm,
        levels: vec![texels],
        sampler: Sampler::default(),
    }
}

/// A `TILES` m square facing +z from its origin's lower left, its V running down from the top
/// edge as a kit roof's runs down the slope.
fn roof_mesh() -> MeshData {
    let s = TILES as f32;
    MeshData {
        positions: vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(s, 0.0, 0.0),
            Vec3::new(s, s, 0.0),
            Vec3::new(0.0, s, 0.0),
        ],
        normals: vec![Vec3::Z; 4],
        uvs: vec![
            Vec2::new(0.0, s),
            Vec2::new(s, s),
            Vec2::new(s, 0.0),
            Vec2::new(0.0, 0.0),
        ],
        indices: vec![0, 1, 2, 0, 2, 3],
        ..MeshData::default()
    }
}

/// The roof filling a square frame exactly: the camera on its axis, so the frame maps to its
/// UVs affinely, `PIXELS` pixels per metre.
fn scene(origin: Vec3) -> Scene {
    let fov_y = 40f32.to_radians();
    let half = TILES as f32 / 2.0;
    let centre = origin + Vec3::new(half, half, 0.0);
    Scene {
        camera: Camera {
            eye: centre + Vec3::Z * (half / (fov_y / 2.0).tan()),
            target: centre,
            up: Vec3::Y,
            fov_y,
            near: 0.1,
            ev100: 12.0,
            shadow_filter: ShadowFilter::Hardware2x2,
            tonemapping: Tonemapping::TonyMcMapface,
        },
        clear_color: Vec3::ZERO,
        sun: None,
        moon: None,
        sky: None,
        point_lights: Vec::new(),
        spot_lights: Vec::new(),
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

fn luminance(frame: &Frame, x: u32, y: u32) -> u32 {
    let i = ((y * frame.width + x) * 4) as usize;
    frame.rgba[i..i + 3].iter().map(|&c| u32::from(c)).sum()
}

/// Which units the frame shows missing (dark at their centre), by tile and unit, row by row.
fn missing(frame: &Frame, pristine: &Frame) -> Vec<bool> {
    let step = PIXELS / UNITS;
    let mut out = Vec::new();
    for y in (0..SIZE).step_by(step as usize) {
        for x in (0..SIZE).step_by(step as usize) {
            let (cx, cy) = (x + step / 2, y + step / 2);
            out.push(luminance(frame, cx, cy) * 2 < luminance(pristine, cx, cy));
        }
    }
    out
}

/// The same, as `roof_wear` computes it for an instance at `origin`.
fn expected(origin: Vec3, wear: f32) -> Vec<bool> {
    let placement = roof_wear::placement(origin);
    let mut out = Vec::new();
    for v in 0..TILES * UNITS {
        for u in 0..TILES * UNITS {
            let (row, col) = (v % UNITS, u % UNITS);
            let uv = (Vec2::new(u as f32, v as f32) + 0.5) / UNITS as f32;
            let seam = col % (UNITS - 1) == 0;
            let h = roof_wear::hash(unit(row, col), roof_wear::tile(uv, seam), placement);
            out.push(roof_wear::gone(h, wear));
        }
    }
    out
}

#[test]
fn the_shader_drops_the_units_the_reference_drops() {
    let gpu = Headless::new().expect("an adapter");
    let mut world = World::new(gpu.renderer());
    let mesh = world.add_mesh(&roof_mesh());
    let mask = world.add_texture(&test_mask(255));
    let roof = |amount| StandardMaterial {
        unlit: true,
        wear: Some(Wear {
            mask,
            kind: WearKind::Roof,
            amount,
        }),
        ..StandardMaterial::color(Vec3::splat(0.5))
    };
    let mut viewport = Viewport::new(gpu.renderer(), SIZE, SIZE);
    let mut drops = Vec::new();
    for origin in [Vec3::new(1.25, -3.5, 2.0), Vec3::new(-20.37, 0.0, 5.01)] {
        let mut render = |amount| {
            let material = world.add_material(&roof(amount));
            let instance = Instance {
                mesh,
                material,
                world_from_local: Mat4::from_translation(origin),
                skin: None,
                shadow: ShadowCasting::NONE,
                appearance: Default::default(),
                previous_world_from_local: None,
            };
            gpu.render(&mut viewport, &world, &scene(origin), &[instance])
                .unwrap()
        };
        let pristine = render(0.0);
        let half = missing(&render(0.5), &pristine);
        let full = missing(&render(1.0), &pristine);
        for (wear, got) in [(0.5, &half), (1.0, &full)] {
            let want = expected(origin, wear);
            let wrong = got.iter().zip(&want).filter(|(g, w)| g != w).count();
            assert_eq!(wrong, 0, "{origin} at wear {wear}: {wrong} units differ");
        }
        // 7 % of 4096 at full wear, about 287; more wear only adds holes.
        let count = |d: &[bool]| d.iter().filter(|&&d| d).count();
        assert!((200..380).contains(&count(&full)), "{}", count(&full));
        assert!(count(&half) < count(&full));
        assert!(half.iter().zip(&full).all(|(h, f)| !h || *f));
        drops.push(full);
    }
    assert_ne!(drops[0], drops[1], "another placement drops other units");
}

#[test]
fn no_wear_draws_the_material_as_without() {
    let gpu = Headless::new().expect("an adapter");
    let mut world = World::new(gpu.renderer());
    let mesh = world.add_mesh(&roof_mesh());
    let mask = world.add_texture(&test_mask(128));
    let mut scene = scene(Vec3::ZERO);
    scene.sun = Some(Sun {
        direction: Vec3::new(0.3, -0.6, -1.0).normalize(),
        color: Vec3::ONE,
        illuminance: 20_000.0,
        shadows: None,
    });
    scene.ambient.brightness = 1000.0;
    let base = StandardMaterial {
        base_color: Vec4::new(0.5, 0.42, 0.33, 1.0),
        perceptual_roughness: 0.8,
        ..StandardMaterial::default()
    };
    let mut frame = |material: &StandardMaterial| {
        let material = world.add_material(material);
        let mut viewport = Viewport::new(gpu.renderer(), 64, 64);
        let instance = Instance {
            mesh,
            material,
            world_from_local: Mat4::IDENTITY,
            skin: None,
            shadow: ShadowCasting::NONE,
            appearance: Default::default(),
            previous_world_from_local: None,
        };
        gpu.render(&mut viewport, &world, &scene, &[instance])
            .unwrap()
            .rgba
    };
    let without = frame(&base);
    for kind in [
        WearKind::Plaster,
        WearKind::Wood,
        WearKind::Stone,
        WearKind::Roof,
    ] {
        let wear = |amount| StandardMaterial {
            wear: Some(Wear { mask, kind, amount }),
            ..base
        };
        assert!(without == frame(&wear(0.0)), "{kind:?} at no wear");
        assert!(without != frame(&wear(1.0)), "{kind:?} at full wear");
    }
}
