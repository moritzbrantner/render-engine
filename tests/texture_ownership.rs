//! Texture ownership and handle identity (#397): a material keeps the textures it binds when
//! their handles are removed, through quality changes and its own edits; a removed handle never
//! names what a later upload put in its slot.

use glam::{Mat4, Vec2, Vec3, Vec4};
use render_engine::{
    headless::Headless, material::*, mesh::*, particles::*, renderer::Viewport, scene::*, world::*,
};

/// A 2 × 2 texture of one colour, sampled at the world's anisotropy.
fn flat(rgba: [u8; 4]) -> TextureData {
    TextureData {
        width: 2,
        height: 2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        levels: vec![rgba.repeat(4), rgba.to_vec()],
        sampler: Sampler::default(),
    }
}

const RED: [u8; 4] = [255, 0, 0, 255];
const GREEN: [u8; 4] = [0, 255, 0, 255];

fn unlit(texture: Option<TextureId>) -> StandardMaterial {
    StandardMaterial {
        base_color_texture: texture,
        unlit: true,
        ..StandardMaterial::default()
    }
}

fn scene() -> Scene {
    Scene {
        camera: Camera {
            eye: Vec3::new(0.0, 2.0, 3.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y: 50f32.to_radians(),
            near: 0.1,
            ev100: 0.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::AcesFitted,
        },
        clear_color: Vec3::ZERO,
        sun: None,
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 0.0,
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

struct Fixture {
    gpu: Headless,
    world: World,
    viewport: Viewport,
    plane: MeshId,
}

impl Fixture {
    fn new() -> Self {
        let gpu = Headless::new().expect("a wgpu adapter");
        let mut world = World::new(gpu.renderer());
        let plane = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(50.0))));
        let viewport = Viewport::new(gpu.renderer(), 32, 32);
        Self {
            gpu,
            world,
            viewport,
            plane,
        }
    }

    /// The centre pixel of the plane drawn with `material`; the world does no work for it.
    fn centre(&mut self, material: MaterialId) -> [u8; 4] {
        let instance = Instance {
            mesh: self.plane,
            material,
            world_from_local: Mat4::IDENTITY,
            skin: None,
            shadow: Default::default(),
            appearance: Default::default(),
            previous_world_from_local: None,
        };
        let before = self.world.work();
        let frame = self
            .gpu
            .render(&mut self.viewport, &self.world, &scene(), &[instance])
            .unwrap();
        assert_eq!(self.world.work(), before, "a frame does no world work");
        let at = (16 * 32 + 16) * 4;
        frame.rgba[at..at + 4].try_into().unwrap()
    }
}

fn is_red(p: [u8; 4]) -> bool {
    p[0] > p[1] + 80 && p[0] > p[2] + 80
}

fn is_green(p: [u8; 4]) -> bool {
    p[1] > p[0] + 80 && p[1] > p[2] + 80
}

/// Material builds a `set_texture_anisotropy` does.
fn anisotropy_builds(world: &mut World, level: u16) -> u64 {
    let before = world.work();
    world.set_texture_anisotropy(level);
    let work = world.work() - before;
    assert_eq!((work.texture_uploads, work.upload_bytes), (0, 0));
    work.material_builds
}

#[test]
fn colour_edits_upload_only_the_two_vectors_and_draw_like_replacement() {
    let mut f = Fixture::new();
    let texture = f.world.add_texture(&flat([220, 120, 20, 255]));
    let mut material = StandardMaterial {
        base_color_texture: Some(texture),
        alpha_mode: AlphaMode::Mask(0.5),
        ..Default::default()
    };
    let edited = f.world.add_material(&material);
    let reference = f.world.add_material(&material);
    let dark = f.centre(edited);
    for alpha in [1.0, 0.25, 0.75] {
        material.base_color = Vec4::new(0.2, 0.8, 0.4, alpha);
        material.emissive = Vec3::new(0.5, 0.2, 1.0) * alpha;
        f.world.set_material(reference, &material);
        let before = f.world.work();
        f.world
            .set_material_colors(edited, material.base_color, material.emissive);
        let work = f.world.work() - before;
        assert_eq!((work.material_rewrites, work.material_builds), (1, 0));
        assert_eq!(work.upload_bytes, 32);
        let pixel = f.centre(edited);
        assert_eq!(pixel, f.centre(reference));
        if alpha > 0.5 {
            assert_ne!(pixel, dark);
        }
    }
}

#[test]
fn removed_textures_stay_bound_through_slot_reuse_quality_changes_and_edits() {
    let mut f = Fixture::new();
    let red = f.world.add_texture(&flat(RED));
    let other = f.world.add_texture(&flat([0, 0, 255, 255]));
    // Two textures, one of them removed below; one only of removed textures; and three that no
    // quality change concerns: none, a texture with its own anisotropy, a water material.
    let both = f.world.add_material(&StandardMaterial {
        emissive_texture: Some(other),
        ..unlit(Some(red))
    });
    let only_removed = f.world.add_material(&unlit(Some(red)));
    let plain = f.world.add_material(&unlit(None));
    let clamped = f.world.add_texture(&TextureData {
        sampler: Sampler {
            anisotropy_clamp: Some(4),
            ..Sampler::default()
        },
        ..flat(GREEN)
    });
    let own = f.world.add_material(&unlit(Some(clamped)));
    f.world.add_water_material(&WaterMaterial::default());
    assert!(is_red(f.centre(both)));

    f.world.remove_texture(red);
    let green = f.world.add_texture(&flat(GREEN));
    assert_ne!(green, red, "a removed handle is never handed out again");
    assert!(is_red(f.centre(both)), "the removed texture stays bound");
    let p = f.centre(own);
    assert!(is_green(p), "{p:?}");

    // Both materials binding the removed texture rebind it (one also `other`), nothing else.
    assert_eq!(anisotropy_builds(&mut f.world, 16), 2);
    assert!(is_red(f.centre(both)), "not the texture in its old slot");
    assert!(is_red(f.centre(only_removed)));
    assert!(is_green(f.centre(own)));
    assert_eq!(anisotropy_builds(&mut f.world, 16), 0, "unchanged level");
    let _ = plain;

    // A tint keeps the removed red texture. Green times red gives black, then
    // restoring white must reveal the same red texel without rebuilding.
    let before = f.world.work();
    f.world
        .set_material_colors(only_removed, Vec4::new(0., 1., 0., 1.), Vec3::ZERO);
    let work = f.world.work() - before;
    assert_eq!((work.material_rewrites, work.material_builds), (1, 0));
    let dark = f.centre(only_removed);
    assert!(dark[..3].iter().all(|v| *v < 20), "{dark:?}");
    f.world
        .set_material_colors(only_removed, Vec4::ONE, Vec3::ZERO);
    assert!(is_red(f.centre(only_removed)));

    // Editing a material with the removed texture's old handle keeps what it binds through it.
    let set = |f: &mut Fixture, id, material: &StandardMaterial| {
        let before = f.world.work();
        f.world.set_material(id, material);
        let work = f.world.work() - before;
        (work.material_rewrites, work.material_builds)
    };
    let mut tinted = StandardMaterial {
        emissive_texture: Some(other),
        ..unlit(Some(red))
    };
    tinted.base_color = Vec4::new(1.0, 1.0, 1.0, 1.0);
    tinted.emissive = Vec3::splat(0.0);
    assert_eq!(set(&mut f, both, &tinted), (1, 0), "same textures");
    assert!(is_red(f.centre(both)));
    // Dropping `other` rebuilds it, still holding the removed texture.
    assert_eq!(set(&mut f, both, &unlit(Some(red))), (0, 1));
    assert!(is_red(f.centre(both)));
    assert_eq!(anisotropy_builds(&mut f.world, 1), 2);
    assert!(is_red(f.centre(both)));
    // A live texture replaces it: the last owners let it go.
    assert_eq!(set(&mut f, both, &unlit(Some(green))), (0, 1));
    assert!(is_green(f.centre(both)));
    f.world.remove_material(only_removed);
    assert!(is_green(f.centre(own)));
}

#[test]
#[should_panic(expected = "material uses a removed texture")]
fn a_new_material_with_a_removed_handle_panics_even_after_slot_reuse() {
    let mut f = Fixture::new();
    let red = f.world.add_texture(&flat(RED));
    f.world.remove_texture(red);
    f.world.add_texture(&flat(GREEN));
    f.world.add_material(&unlit(Some(red)));
}

#[test]
#[should_panic(expected = "material uses a removed texture")]
fn a_removed_handle_the_material_does_not_bind_panics() {
    let mut f = Fixture::new();
    let red = f.world.add_texture(&flat(RED));
    let material = f.world.add_material(&unlit(None));
    f.world.remove_texture(red);
    f.world.add_texture(&flat(GREEN));
    f.world.set_material(material, &unlit(Some(red)));
}

#[test]
#[should_panic(expected = "an emitter uses a removed texture")]
fn an_emitter_with_a_removed_handle_panics_even_after_slot_reuse() {
    let mut f = Fixture::new();
    let red = f.world.add_texture(&flat(RED));
    f.world.remove_texture(red);
    f.world.add_texture(&flat(GREEN));
    f.world.add_emitter(&Emitter {
        capacity: 4,
        spawner: Spawner::once(4.0),
        seed: 1,
        init: vec![InitModifier::Lifetime(Value::Const(1.0))],
        accel: Vec3::ZERO,
        size_over_life: None,
        color_over_life: None,
        orient: Orient::CameraPlane,
        texture: Some(ParticleTexture {
            texture: red,
            mapping: TextureMapping::Modulate,
            flipbook: None,
        }),
        roundness: 1.0,
        depth_fade: 0.0,
        blend: ParticleBlend::Add,
        lighting: None,
        fog: false,
        active: true,
        cosmetic: false,
    });
}

/// Other handles share the generations: an old one neither removes nor names a newer item in
/// its slot.
#[test]
fn removed_handles_of_every_kind_leave_newer_items_alone() {
    let mut f = Fixture::new();
    let red = f.world.add_texture(&flat(RED));
    let first = f.world.add_material(&unlit(Some(red)));
    f.world.remove_material(first);
    let second = f.world.add_material(&unlit(Some(red)));
    assert_ne!(first, second);
    f.world.remove_material(first);
    assert!(is_red(f.centre(second)), "an old handle removes nothing");

    let old_mesh = f.world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::ONE)));
    f.world.remove_mesh(old_mesh);
    let mesh = f.world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::ONE)));
    assert_ne!(old_mesh, mesh);
    f.world.remove_mesh(old_mesh);
    f.world.set_coarser_level(mesh, None);

    let instance = Instance {
        mesh,
        material: second,
        world_from_local: Mat4::IDENTITY,
        skin: None,
        shadow: Default::default(),
        appearance: Default::default(),
        previous_world_from_local: None,
    };
    let old = f.world.add_instance(instance);
    f.world.remove_instance(old);
    let new = f.world.add_instance(instance);
    assert_ne!(old, new);
    let before = f.world.work();
    f.world.remove_instance(old);
    assert_eq!(f.world.work(), before, "an old handle edits nothing");
    assert_eq!(f.world.instance(new), instance);

    let skin = f.world.add_skin(&[Mat4::IDENTITY]);
    f.world.remove_skin(skin);
    assert_ne!(f.world.add_skin(&[Mat4::IDENTITY]), skin);
}

#[test]
#[should_panic(expected = "removed")]
fn an_old_instance_handle_panics_after_slot_reuse() {
    let mut f = Fixture::new();
    let material = f.world.add_material(&unlit(None));
    let instance = Instance {
        mesh: f.plane,
        material,
        world_from_local: Mat4::IDENTITY,
        skin: None,
        shadow: Default::default(),
        appearance: Default::default(),
        previous_world_from_local: None,
    };
    let old = f.world.add_instance(instance);
    f.world.remove_instance(old);
    f.world.add_instance(instance);
    f.world.set_instance(old, instance);
}
