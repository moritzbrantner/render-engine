//! Back-face normals of double-sided materials (#278): flipped like Bevy by default, kept for
//! foliage cards whose authored normals point up, or mirrored through the face. A vertical card
//! with upward normals, lit from above, seen from its back: flipped it turns dark, kept and
//! mirrored it shades exactly like its front.

use glam::{Mat4, Vec2, Vec3, Vec4};
use render_engine::{
    headless::Headless, material::*, mesh::*, renderer::Viewport, scene::*, world::*,
};

#[test]
fn the_reference_flips_keeps_or_mirrors_through_the_face() {
    let n = Vec3::new(0.0, 0.8, 0.6);
    let face = Vec3::Z * 3.0;
    assert_eq!(BackFaceNormals::Flip.back_face_normal(n, face), -n);
    assert_eq!(BackFaceNormals::Keep.back_face_normal(n, face), n);
    // Its part along the face's normal flips, either orientation of the face; the rest stays.
    for face in [face, -face] {
        let m = BackFaceNormals::Mirror.back_face_normal(n, face);
        assert!((m - Vec3::new(0.0, 0.8, -0.6)).length() < 1e-6, "{m}");
    }
    assert_eq!(BackFaceNormals::default(), BackFaceNormals::Flip);
}

fn scene(eye_z: f32) -> Scene {
    Scene {
        camera: Camera {
            eye: Vec3::new(0.0, 0.0, eye_z),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y: 30f32.to_radians(),
            near: 0.1,
            ev100: 12.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::AcesFitted,
        },
        clear_color: Vec3::ZERO,
        // From above and slightly behind the front: both faces' up normals see it alike.
        sun: Some(Sun {
            direction: Vec3::new(0.0, -1.0, 0.0),
            color: Vec3::ONE,
            illuminance: 20_000.0,
            shadows: None,
        }),
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 100.0,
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

/// The mean of the frame's red, green and blue channels over its middle quarter.
fn mean(rgba: &[u8], w: usize, h: usize) -> f32 {
    let mut sum = 0u64;
    let mut n = 0u64;
    for y in h / 4..3 * h / 4 {
        for x in w / 4..3 * w / 4 {
            let p = &rgba[(y * w + x) * 4..][..3];
            sum += p.iter().map(|&c| u64::from(c)).sum::<u64>();
            n += 3;
        }
    }
    sum as f32 / n as f32
}

#[test]
fn back_faces_flip_keep_or_mirror_the_authored_normal() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    // A 2 m card in the XY plane facing +Z, its normals authored straight up.
    let card = MeshData {
        positions: vec![
            Vec3::new(-1.0, -1.0, 0.0),
            Vec3::new(1.0, -1.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(-1.0, 1.0, 0.0),
        ],
        normals: vec![Vec3::Y; 4],
        uvs: vec![Vec2::ZERO; 4],
        indices: vec![0, 1, 2, 0, 2, 3],
        ..MeshData::default()
    };
    let mesh = world.add_mesh(&card);
    let (w, h) = (64, 64);
    let mut viewport = Viewport::new(gpu.renderer(), w, h);
    let mut frame = |world: &mut World, double_sided, back_face_normals, eye_z| {
        let material = world.add_material(&StandardMaterial {
            base_color: Vec4::new(0.5, 0.5, 0.5, 1.0),
            perceptual_roughness: 0.9,
            double_sided,
            back_face_normals,
            ..StandardMaterial::default()
        });
        let instance = Instance {
            mesh,
            material,
            world_from_local: Mat4::IDENTITY,
            skin: None,
            shadow: Default::default(),
            appearance: Default::default(),
            previous_world_from_local: None,
        };
        gpu.render(&mut viewport, world, &scene(eye_z), &[instance])
            .unwrap()
            .rgba
    };
    use BackFaceNormals::*;
    let front = frame(&mut world, true, Flip, 6.0);
    // Front faces never change, and a single-sided material ignores the mode.
    for mode in [Keep, Mirror] {
        assert_eq!(frame(&mut world, true, mode, 6.0), front, "{mode:?}");
        assert_eq!(
            frame(&mut world, false, mode, 6.0),
            frame(&mut world, false, Flip, 6.0),
            "{mode:?}"
        );
    }
    let lit = mean(&front, w as usize, h as usize);
    let flipped = mean(&frame(&mut world, true, Flip, -6.0), w as usize, h as usize);
    assert!(flipped < lit * 0.5, "flipped {flipped}, front {lit}");
    // An up normal lies in the card's plane: kept or mirrored, the back shades as the front.
    for mode in [Keep, Mirror] {
        let back = mean(&frame(&mut world, true, mode, -6.0), w as usize, h as usize);
        assert!(
            (back - lit).abs() < 1.0,
            "{mode:?}: back {back}, front {lit}"
        );
    }
}
