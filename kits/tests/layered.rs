//! The layered fixture kit (render-engine #393, `fixtures/make-layered-kit.py`): `_SURFACE_MASK`
//! into the mesh's surface masks, the descriptor's `surface` block, and the library into the
//! `LayeredSurface` asset-tooling's blend describes, at each weathering.
//! `packages/three-lighting/kits.test.js` reads the same kit to the same values.

use render_engine::{
    glam::Vec3,
    headless::Headless,
    layered::{LayerMasks, LayerProjection},
    material::Channel,
    world::World,
};
use render_engine_kits::{
    Dir, Kit, Loader,
    layered::{CAVITY_COLOR, MOSS_AMOUNT, MOSS_WIDTH},
};

fn kit() -> Kit<Dir> {
    Kit::open(Dir(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/layered-kit"
    )
    .into()))
    .expect("the layered fixture kit")
}

#[test]
fn surface_masks_and_block() {
    let kit = kit();
    let scene = kit.scene("fixture.kit.stone", "default").unwrap();
    let part = &scene.parts[0];
    assert_eq!(
        part.mesh.surface_mask,
        [
            [0, 0, 0, 0],
            [255, 0, 0, 64],
            [0, 200, 0, 128],
            [0, 0, 160, 255]
        ]
    );
    assert!(part.mesh.uvs.is_empty() && part.mesh.tangents.is_empty());
    assert_eq!(part.material.name, "fixture-rock-layered");

    let block = kit.surface_block().expect("a layered surface block");
    assert_eq!(block.material, "fixture-rock-layered");
    assert_eq!(block.library, "fixture.kit.surface-library");
    assert_eq!(block.base(), Some("limestone"));
    assert_eq!(block.channel("moss"), Some(Channel::G));
    assert_eq!(block.channel("cavity"), Some(Channel::A));
    assert_eq!(block.layers["moss"].tile_metres, 1.6);
    assert_eq!(block.weathering["heavy"].cavity, 1.4);
}

#[test]
fn library_into_a_layered_surface() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let kit = kit();
    let mut loader = Loader::default();
    for (weathering, moss, cavity) in [
        ("light", 0.6, 0.6),
        ("medium", 0.25, 1.0),
        ("heavy", 0.0, 1.4),
    ] {
        let s = loader
            .layered_surface(&mut world, &kit, weathering)
            .unwrap()
            .expect("a layered surface");
        assert_eq!(s.projection, LayerProjection::Object);
        assert_eq!(s.masks, LayerMasks::Attribute);
        assert_eq!(s.base.metres_per_tile, 2.7);
        assert!(s.base.normal.is_some());
        let [Some(m), Some(soil), Some(grass), None, None, None, None] = s.overlays else {
            panic!("three overlays: {:?}", s.overlays)
        };
        // Moss by G through the weathering's threshold.
        assert_eq!(m.cover.mask, Some(Channel::G.into()));
        let t = m.cover.threshold.expect("a threshold");
        assert_eq!(
            (t.start, t.width, m.cover.amount),
            (moss, MOSS_WIDTH, MOSS_AMOUNT)
        );
        assert_eq!(
            (m.layer.metres_per_tile, m.layer.perceptual_roughness),
            (1.6, 0.9)
        );
        assert!(m.layer.normal.is_none());
        // Soil by R, then moss again by B (the library has no grass).
        assert_eq!(
            (soil.cover.mask, soil.cover.threshold),
            (Some(Channel::R.into()), None)
        );
        assert_eq!(soil.layer.metres_per_tile, 2.0);
        assert_eq!(grass.cover.mask, Some(Channel::B.into()));
        assert_eq!(grass.layer, m.layer);
        // The library's layers in name order in its arrays: limestone, moss, soil; the normal
        // array holds limestone's alone.
        assert_eq!(
            (s.base.color, s.base.normal, m.layer.color, soil.layer.color),
            (0, Some(0), 1, 2)
        );
        assert!(s.library.normals.is_some());
        let c = s.cavity.expect("a cavity");
        assert_eq!(
            (c.mask, c.strength, c.color),
            (Channel::A.into(), cavity, CAVITY_COLOR)
        );
    }
    // Two arrays, once: the colours of limestone, moss and soil (in name order), and
    // limestone's normal map.
    assert_eq!(loader.texture_count(), 2);
    assert!(loader.layered_surface(&mut world, &kit, "soaked").is_err());

    // A piece's layered material takes the surface.
    let mut model = loader
        .model(&mut world, &kit, "fixture.kit.stone", "default")
        .unwrap();
    let surface = loader
        .layered_surface(&mut world, &kit, "medium")
        .unwrap()
        .unwrap();
    model.set_layered(&mut world, "fixture-rock-layered", surface);
    assert_eq!(model.parts[0].standard.layered, Some(surface));
    // Its shares at the third vertex's masks (G 200, A 128), facing up.
    let shares = surface.shares(
        [
            render_engine::glam::Vec4::new(0.0, 200.0 / 255.0, 0.0, 128.0 / 255.0),
            render_engine::glam::Vec4::ZERO,
        ],
        Vec3::Y,
    );
    assert!(
        shares.shares[1] > 0.85 && shares.shares[0] < 0.15,
        "{shares:?}"
    );
}

#[path = "layered/preparation.rs"]
mod preparation;

#[test]
fn loading_can_retry_a_library_that_arrives_after_the_descriptor() {
    let source = kit();
    let path = source
        .scene_path("fixture.kit.surface-library", "default")
        .unwrap();
    let available = std::cell::Cell::new(false);
    let kit = Kit::open(render_engine_kits::FromFn(|p: &str| {
        if p == path && !available.get() {
            return None;
        }
        source.read(p).ok().map(|bytes| bytes.into_owned())
    }))
    .unwrap();
    let gpu = Headless::new().unwrap();
    let mut world = World::new(gpu.renderer());
    let mut loader = Loader::default();
    assert!(loader.layered_surface(&mut world, &kit, "heavy").is_err());
    assert_eq!(loader.texture_count(), 0);
    available.set(true);
    let surface = loader
        .layered_surface(&mut world, &kit, "heavy")
        .unwrap()
        .unwrap();
    assert_eq!(surface.cavity.unwrap().strength, 1.4);
    assert_eq!(loader.texture_count(), 2);
}
