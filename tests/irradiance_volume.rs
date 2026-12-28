//! Irradiance volumes (#669): inside one, a surface takes the voxels' light for the side it faces,
//! where an environment map of that light alone would give it (the materials here have no
//! specular reflection); its falloff blends with the environment map, overlapping volumes average,
//! occlusion darkens it, and outside, or without one, frames are byte-identical.

use glam::{Mat4, Quat, UVec3, Vec2, Vec3};
use render_engine::{
    headless::Headless, irradiance_volume::*, material::*, mesh::*, renderer::Viewport, scene::*,
    wgpu, world::*,
};
use std::sync::Arc;

const SIZE: u32 = 33;
const ALBEDO: Vec3 = Vec3::new(0.8, 0.7, 0.6);

fn uniform(light: Vec3) -> Arc<IrradianceVoxels> {
    Arc::new(IrradianceVoxels::from_fn(UVec3::ONE, |_, _| light))
}

/// An environment map of one radiance everywhere.
fn environment(radiance: Vec3) -> EnvironmentMap {
    let cube = Arc::new(Cubemap {
        size: 1,
        format: wgpu::TextureFormat::Rgb9e5Ufloat,
        levels: vec![uniform(radiance).texels()[0].to_le_bytes().repeat(6)],
    });
    EnvironmentMap {
        diffuse: cube.clone(),
        specular: cube,
        intensity: 1.0,
    }
}

/// A white-ish quad at the origin facing `normal`, seen head on.
struct Rig {
    gpu: Headless,
    world: World,
    viewport: Viewport,
    quad: MeshId,
    material: MaterialId,
}

impl Rig {
    fn new() -> Self {
        let gpu = Headless::new().expect("a wgpu adapter");
        let mut world = World::new(gpu.renderer());
        let quad = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(4.0))));
        let material = world.add_material(&StandardMaterial {
            reflectance: 0.0,
            perceptual_roughness: 1.0,
            ..StandardMaterial::color(ALBEDO)
        });
        let viewport = Viewport::new(gpu.renderer(), SIZE, SIZE);
        Self {
            gpu,
            world,
            viewport,
            quad,
            material,
        }
    }

    fn frame(
        &mut self,
        centre: Vec3,
        normal: Vec3,
        environment: Option<EnvironmentMap>,
    ) -> Vec<u8> {
        let scene = Scene {
            camera: Camera {
                eye: centre + normal * 3.0 + normal.any_orthonormal_vector() * 0.2,
                target: centre,
                up: Vec3::Y,
                fov_y: 20f32.to_radians(),
                near: 0.1,
                ev100: 9.0,
                shadow_filter: ShadowFilter::Gaussian,
                tonemapping: Tonemapping::AcesFitted,
            },
            clear_color: Vec3::ZERO,
            sun: None,
            moon: None,
            sky: None,
            ambient: Ambient {
                color: Vec3::ONE,
                brightness: 0.0,
            },
            point_lights: Vec::new(),
            spot_lights: Vec::new(),
            shadow_maps: ShadowMapSizes::default(),
            environment,
            fog: None,
            overlay: Vec::new(),
            time: 0.0,
        };
        let instance = Instance {
            mesh: self.quad,
            material: self.material,
            world_from_local: Mat4::from_rotation_translation(
                Quat::from_rotation_arc(Vec3::Y, normal),
                centre,
            ),
            skin: None,
            shadow: Default::default(),
            appearance: Default::default(),
            previous_world_from_local: None,
        };
        self.gpu
            .render(&mut self.viewport, &self.world, &scene, &[instance])
            .unwrap()
            .rgba
    }

    /// The centre pixel lit by an environment of `light` alone.
    fn expected(&mut self, centre: Vec3, normal: Vec3, light: Vec3) -> [u8; 3] {
        middle(&self.frame(centre, normal, Some(environment(light))))
    }
}

fn middle(rgba: &[u8]) -> [u8; 3] {
    let i = ((SIZE / 2 * SIZE + SIZE / 2) * 4) as usize;
    rgba[i..i + 3].try_into().unwrap()
}

fn assert_close(got: [u8; 3], want: [u8; 3], what: &str) {
    let worst = got.iter().zip(want).map(|(a, b)| a.abs_diff(b)).max();
    assert!(worst <= Some(1), "{what}: {got:?}, expected {want:?}");
}

fn volume(centre: Vec3, size: Vec3, voxels: Arc<IrradianceVoxels>) -> IrradianceVolume {
    IrradianceVolume {
        world_from_volume: Mat4::from_scale_rotation_translation(size, Quat::IDENTITY, centre),
        voxels,
        intensity: 1.0,
        falloff: Vec3::ZERO,
    }
}

#[test]
fn a_surface_takes_the_side_it_faces() {
    let mut rig = Rig::new();
    let light = |side: VoxelSide| {
        let k = side as u32 as f32;
        Vec3::new(40.0 + 60.0 * k, 400.0 - 60.0 * k, 90.0)
    };
    let expected = VoxelSide::ALL.map(|s| rig.expected(Vec3::ZERO, s.direction(), light(s)));
    let twice = IrradianceVoxels::from_fn(UVec3::new(3, 2, 4), |_, s| light(s) * 2.0);
    rig.world.add_irradiance_volume(&IrradianceVolume {
        intensity: 0.5,
        ..volume(Vec3::ZERO, Vec3::splat(6.0), Arc::new(twice))
    });
    for (side, want) in VoxelSide::ALL.into_iter().zip(expected) {
        // In the volume, the environment's own diffuse light is gone.
        for env in [None, Some(environment(Vec3::splat(900.0)))] {
            let got = middle(&rig.frame(Vec3::ZERO, side.direction(), env));
            assert_close(got, want, &format!("{side:?}"));
        }
    }
    // Between two sides, the squares of the normal weigh them.
    let normal = Vec3::new(0.6, 0.8, 0.0);
    let mixed = light(VoxelSide::PosX) * 0.36 + light(VoxelSide::PosY) * 0.64;
    let got = middle(&rig.frame(Vec3::ZERO, normal, None));
    let want = rig.expected(Vec3::new(50.0, 0.0, 0.0), normal, mixed);
    assert_close(got, want, "a slanted surface");
}

#[test]
fn voxels_are_filtered_between_their_centres() {
    let mut rig = Rig::new();
    // Four voxels of 2 m along x, y and z in turn: 100, 200, 400, 300 at −3, −1, 1, 3 m.
    let values = [100.0, 200.0, 400.0, 300.0];
    for axis in 0..3 {
        let mut resolution = UVec3::ONE;
        resolution[axis] = 4;
        let voxels = Arc::new(IrradianceVoxels::from_fn(resolution, |v, _| {
            Vec3::splat(values[v[axis] as usize])
        }));
        let id = rig
            .world
            .add_irradiance_volume(&volume(Vec3::ZERO, Vec3::splat(8.0), voxels));
        for (at, light) in [
            (-3.9, 100.0),
            (-1.0, 200.0),
            (0.5, 350.0),
            (2.0, 350.0),
            (3.9, 300.0),
        ] {
            let mut centre = Vec3::ZERO;
            centre[axis] = at;
            let got = middle(&rig.frame(centre, Vec3::Y, None));
            let outside = centre + Vec3::splat(100.0);
            let want = rig.expected(outside, Vec3::Y, Vec3::splat(light));
            assert_close(got, want, &format!("axis {axis} at {at}"));
        }
        rig.world.remove_irradiance_volume(id);
    }
}

#[test]
fn outside_and_removed_volumes_change_nothing() {
    let mut rig = Rig::new();
    let env = || Some(environment(Vec3::new(300.0, 200.0, 100.0)));
    let before = rig.frame(Vec3::ZERO, Vec3::Y, env());
    let away = volume(
        Vec3::new(0.0, -5.0, 0.0),
        Vec3::splat(8.0),
        uniform(Vec3::splat(900.0)),
    );
    let id = rig.world.add_irradiance_volume(&away);
    assert_eq!(rig.frame(Vec3::ZERO, Vec3::Y, env()), before, "outside");
    let around = volume(Vec3::ZERO, Vec3::splat(8.0), away.voxels.clone());
    let uploaded = rig.world.work().upload_bytes;
    rig.world.set_irradiance_volume(id, &around);
    assert_eq!(rig.world.work().upload_bytes, uploaded, "the same voxels");
    assert_ne!(rig.frame(Vec3::ZERO, Vec3::Y, env()), before, "inside");
    rig.world.remove_irradiance_volume(id);
    assert_eq!(rig.frame(Vec3::ZERO, Vec3::Y, env()), before, "removed");
}

#[test]
fn the_falloff_blends_with_the_environment_and_overlaps_average() {
    let mut rig = Rig::new();
    let (baked, sky) = (
        Vec3::new(500.0, 300.0, 100.0),
        Vec3::new(100.0, 200.0, 400.0),
    );
    let far = Vec3::new(100.0, 0.0, 0.0);
    // 8 m wide, its weight rising over the outer 2 m.
    let falloff = Vec3::new(0.25, 0.0, 0.0);
    let id = rig.world.add_irradiance_volume(&IrradianceVolume {
        falloff,
        ..volume(Vec3::ZERO, Vec3::splat(8.0), uniform(baked))
    });
    for (x, weight) in [(1.5, 1.0), (2.5, 0.75), (3.5, 0.25)] {
        let at = Vec3::new(x, 0.0, 0.0);
        let got = middle(&rig.frame(at, Vec3::Y, Some(environment(sky))));
        let want = rig.expected(far, Vec3::Y, sky.lerp(baked, weight));
        assert_close(got, want, &format!("weight {weight}"));
    }
    // A second volume over the same ground: their average, and no sky.
    let other = Vec3::new(100.0, 100.0, 500.0);
    rig.world
        .add_irradiance_volume(&volume(Vec3::ZERO, Vec3::splat(8.0), uniform(other)));
    let got = middle(&rig.frame(Vec3::ZERO, Vec3::Y, Some(environment(sky))));
    let want = rig.expected(far, Vec3::Y, (baked + other) * 0.5);
    assert_close(got, want, "two volumes");
    rig.world.remove_irradiance_volume(id);
    let got = middle(&rig.frame(Vec3::ZERO, Vec3::Y, Some(environment(sky))));
    let want = rig.expected(far, Vec3::Y, other);
    assert_close(got, want, "the one left");
}

/// Twelve volumes in a row, their buffer growing as they come: each lights its own ground,
/// though a frame reads only the nearest eight.
#[test]
fn the_nearest_volumes_light_the_frame() {
    let mut rig = Rig::new();
    let light = |i: u32| Vec3::new(50.0 + 30.0 * i as f32, 400.0 - 30.0 * i as f32, 200.0);
    let at = |i: u32| Vec3::new(20.0 * i as f32, 0.0, 0.0);
    for i in 0..12 {
        let voxels = Arc::new(IrradianceVoxels::from_fn(
            UVec3::splat(2 + i % 3),
            |_, _| light(i),
        ));
        rig.world
            .add_irradiance_volume(&volume(at(i), Vec3::splat(6.0), voxels));
    }
    for i in [0, 5, 11] {
        let got = middle(&rig.frame(at(i), Vec3::Y, None));
        let want = rig.expected(at(i) + Vec3::new(0.0, 50.0, 0.0), Vec3::Y, light(i));
        assert_close(got, want, &format!("volume {i}"));
    }
}

#[test]
fn an_occlusion_map_darkens_the_baked_light() {
    let mut rig = Rig::new();
    let light = Vec3::new(500.0, 300.0, 100.0);
    let want = rig.expected(Vec3::ZERO, Vec3::Y, light * (51.0 / 255.0));
    let half = rig.world.add_texture(&TextureData {
        width: 1,
        height: 1,
        format: wgpu::TextureFormat::Rgba8Unorm,
        levels: vec![vec![51, 255, 0, 255]],
        sampler: Default::default(),
    });
    rig.material = rig.world.add_material(&StandardMaterial {
        reflectance: 0.0,
        perceptual_roughness: 1.0,
        occlusion_texture: Some(half),
        ..StandardMaterial::color(ALBEDO)
    });
    rig.world
        .add_irradiance_volume(&volume(Vec3::ZERO, Vec3::splat(8.0), uniform(light)));
    let got = middle(&rig.frame(Vec3::ZERO, Vec3::Y, None));
    assert_close(got, want, "occluded");
}

/// A mirrored world (WebGL 2, a tier gap) takes the same calls and sends the page nothing.
#[test]
fn a_mirrored_world_keeps_volumes_undrawn() {
    let mut world = World::mirrored();
    let v = volume(Vec3::ZERO, Vec3::ONE, uniform(Vec3::ONE));
    let id = world.add_irradiance_volume(&v);
    world.set_irradiance_volume(id, &v);
    world.remove_irradiance_volume(id);
    assert!(world.mirror_changes(&[]).is_empty());
}
