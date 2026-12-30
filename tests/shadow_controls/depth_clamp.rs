//! An overhead sun casts four cards from above the camera and above the cascade's near plane.
use super::scene;
use glam::{Mat4, Vec2, Vec3, Vec4};
use render_engine::{
    headless::{Frame, Headless},
    material::{AlphaMode, StandardMaterial, TextureData},
    mesh::{MeshData, Shape},
    renderer::{Cascade, Viewport, look_at},
    scene::{Scene, SunShadows},
    wgpu::{Features, TextureFormat},
    world::{Instance, ShadowCasting, World},
};

const SIZE: u32 = 160;
const ALTITUDE: f32 = 32.0;
const CLIP: Features = Features::DEPTH_CLIP_CONTROL;
const CENTRES: [(f32, f32); 4] = [(-1.3, -1.3), (1.3, -1.3), (-1.3, 1.3), (1.3, 1.3)];

struct Cards {
    gpu: Headless,
    world: World,
    scene: Scene,
    viewport: Viewport,
    casters: [Instance; 4],
}

impl Cards {
    fn new(gpu: Headless) -> Self {
        let renderer = gpu.renderer();
        let mut world = World::new(renderer);
        let mut card = MeshData::shape(Shape::Plane(Vec2::splat(1.8)));
        card.uvs = vec![Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y];
        let plain = world.add_mesh(&card);
        card.joints = vec![[1, 0, 0, 0]; card.positions.len()];
        card.weights = vec![Vec4::X; card.positions.len()];
        let skinned = world.add_mesh(&card);
        let pose = Vec3::X * 2.5;
        let skin = world.add_skin(&[Mat4::IDENTITY, Mat4::from_translation(pose)]);
        let white = world.add_material(&StandardMaterial::default());
        let cutout = world.add_texture(&TextureData {
            width: 2,
            height: 1,
            format: TextureFormat::Rgba8UnormSrgb,
            levels: vec![vec![255, 255, 255, 0, 255, 255, 255, 255]],
            sampler: Default::default(),
        });
        let mask = world.add_material(&StandardMaterial {
            base_color_texture: Some(cutout),
            alpha_mode: AlphaMode::Mask(0.5),
            ..Default::default()
        });
        let casters = std::array::from_fn(|i| {
            let (x, z) = CENTRES[i];
            let skinned_card = i >= 2;
            let position = Vec3::new(x, ALTITUDE, z);
            Instance {
                mesh: if skinned_card { skinned } else { plain },
                material: if i % 2 == 0 { white } else { mask },
                world_from_local: Mat4::from_translation(if skinned_card {
                    position - pose
                } else {
                    position
                }),
                skin: skinned_card.then_some(skin),
                shadow: ShadowCasting::ALL,
                appearance: Default::default(),
                previous_world_from_local: None,
            }
        });
        let floor = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(16.0))));
        world.add_instance(Instance {
            mesh: floor,
            material: white,
            world_from_local: Mat4::IDENTITY,
            shadow: ShadowCasting::NONE,
            ..casters[0]
        });
        let shadows = SunShadows {
            num_cascades: 1,
            max_distance: 12.0,
            ..Default::default()
        };
        let eye = Vec3::Y * 8.0;
        let mut scene = scene(Some(shadows), eye);
        scene.camera.target = Vec3::ZERO;
        scene.sun.as_mut().unwrap().direction = Vec3::NEG_Y;
        scene.shadow_maps.directional = 256;
        let cascade = Cascade::fit(
            shadows.min_distance,
            shadows.max_distance,
            scene.shadow_maps.directional,
            Vec3::NEG_Y,
            scene.camera.fov_y,
            1.0,
            look_at(eye, Vec3::ZERO, Vec3::Y).inverse(),
        );
        assert!(cascade.clip_from_world.project_point3(Vec3::Y * ALTITUDE).z > 1.0);
        let viewport = Viewport::new(renderer, SIZE, SIZE);
        Self {
            gpu,
            world,
            scene,
            viewport,
            casters,
        }
    }

    /// Repeat the four draw groups at successive heights above the cascade.
    fn stack(&self, count: usize) -> Vec<Instance> {
        (0..count)
            .map(|i| {
                let mut card = self.casters[i % self.casters.len()];
                card.world_from_local.w_axis.y += (i / self.casters.len()) as f32 * 0.1;
                card
            })
            .collect()
    }

    fn render(&mut self, casters: &[Instance]) -> Frame {
        self.gpu
            .render(&mut self.viewport, &self.world, &self.scene, casters)
            .unwrap()
    }

    fn red(&self, frame: &Frame, x: f32, z: f32) -> u8 {
        let camera = &self.scene.camera;
        let clip = glam::camera::rh::proj::directx::perspective_infinite_reverse(
            camera.fov_y,
            1.0,
            camera.near,
        ) * look_at(camera.eye, camera.target, camera.up);
        let p = clip.project_point3(Vec3::new(x, 0.0, z));
        let col = ((p.x + 1.0) * 0.5 * SIZE as f32) as usize;
        let row = ((1.0 - p.y) * 0.5 * SIZE as f32) as usize;
        frame.rgba[4 * (row * SIZE as usize + col)]
    }
}

fn shadow_image(gpu: Headless) -> Frame {
    let mut cards = Cards::new(gpu);
    let clear = cards.render(&[]);
    let casters = cards.casters;
    let frame = cards.render(&casters);
    for (i, (x, z)) in CENTRES.into_iter().enumerate() {
        let mut dark = 0;
        for dx in [-0.45, 0.45] {
            for dz in [-0.45, 0.45] {
                let lit = cards.red(&clear, x + dx, z + dz);
                let shadow = cards.red(&frame, x + dx, z + dz);
                dark += usize::from(lit.saturating_sub(shadow) > 25);
            }
        }
        assert_eq!(dark, if i % 2 == 0 { 4 } else { 2 }, "card {i}");
        // An oversized shadow can still cover all the interior samples (#709). The
        // strips between the cards must stay lit on both axes.
        for (u, v) in [(0.0, z), (x, 0.0)] {
            let lit = cards.red(&clear, u, v);
            let shadow = cards.red(&frame, u, v);
            assert!(
                lit.saturating_sub(shadow) <= 25,
                "shadow spilled into ({u}, {v})"
            );
        }
    }
    assert_eq!(cards.viewport.work().shadow_visible, 4);
    frame
}

#[test]
fn masked_and_skinned_casters_above_the_near_plane_shadow_their_projected_footprints() {
    let gpu = Headless::new().unwrap();
    let hardware_clamp = gpu.device.features().contains(CLIP);
    let reference = shadow_image(gpu);
    if hardware_clamp {
        let fallback = shadow_image(Headless::without(CLIP).unwrap());
        assert_eq!(super::differing(&reference, &fallback), 0);
    }
}

const SCALE: [usize; 3] = [4, 32, 128];

#[test]
fn emulated_shadow_work_scales_with_the_visible_casters() {
    let mut cards = Cards::new(Headless::without(CLIP).unwrap());
    for count in SCALE {
        let casters = cards.stack(count);
        cards.render(&casters);
        let work = cards.viewport.work();
        assert_eq!(work.shadow_visible as usize, count);
        assert_eq!(work.cpu_shadow_triangles, (2 * count) as u64);
        assert_eq!(work.shadow_draws, 4);
        super::evidence::record(
            "sun-shadow-depth-clamp",
            serde_json::json!({ "casters": count }),
            serde_json::json!({
                "submitted_triangles": work.cpu_shadow_triangles,
                "draws": work.shadow_draws,
            }),
        );
    }
}

fn time_pass(gpu: Headless) {
    let clamp = if gpu.device.features().contains(CLIP) {
        "hardware"
    } else {
        "emulated"
    };
    let mut cards = Cards::new(gpu);
    for count in SCALE {
        let casters = cards.stack(count);
        let times = cards
            .gpu
            .gpu_frame_times(
                &mut cards.viewport,
                &mut cards.world,
                &cards.scene,
                &casters,
                101,
                None,
            )
            .unwrap();
        let shadow = cards
            .viewport
            .pass_labels()
            .iter()
            .position(|label| *label == "shadow")
            .unwrap();
        let mut samples: Vec<_> = times.passes.iter().map(|frame| frame[shadow]).collect();
        samples.sort_by(f64::total_cmp);
        eprintln!(
            "{clamp}, {count} casters, median shadow pass {:.4} ms on {}",
            samples[samples.len() / 2],
            cards.gpu.adapter.name
        );
    }
}

#[test]
#[ignore = "release GPU timing under scripts/gpu-timing.sh"]
fn time_sun_shadow_depth_clamp() {
    let gpu = Headless::new().unwrap();
    let hardware = gpu.device.features().contains(CLIP);
    time_pass(gpu);
    if hardware {
        time_pass(Headless::without(CLIP).unwrap());
    }
}
