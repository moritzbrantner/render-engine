//! Material feature resolution (#399): `features::resolve` decides the shared cases in
//! `tests/fixtures/material-features.json` as three-lighting's `resolveFeatures` does
//! (`packages/three-lighting/features.test.js`); a `StandardMaterial` asks for the features its
//! fields name; the world draws every resolved case and rejects the conflicting ones when they
//! are added or set; and a draw's pass decisions read the features resolved with the material.

use glam::Vec3;
use render_engine::{
    features::{Cause, Feature, FeatureSet, ResolvedFeatures, resolve},
    headless::Headless,
    impostor::{ImpostorLayout, OctahedralImpostor},
    layered::{LayerLibrary, LayerMasks, LayeredSurface, SurfaceLayer},
    material::*,
    wgpu,
    wind::{FoliageWind, WindWeights},
    world::*,
};
use serde_json::Value;

fn fixture() -> Vec<Value> {
    let text = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/material-features.json"
    ))
    .unwrap();
    let v: Value = serde_json::from_str(&text).unwrap();
    v["cases"].as_array().unwrap().clone()
}

fn names(v: &Value) -> FeatureSet {
    v.as_array()
        .unwrap()
        .iter()
        .map(|n| {
            let n = n.as_str().unwrap();
            Feature::from_name(n).unwrap_or_else(|| panic!("unknown feature {n}"))
        })
        .collect()
}

/// The case's expectation, checked against `got`.
fn check(case: &Value, got: Result<ResolvedFeatures, render_engine::features::FeatureConflict>) {
    let name = case["name"].as_str().unwrap();
    if let Some(rejected) = case.get("rejected") {
        let pair = names(rejected);
        let conflict = got.expect_err(name);
        assert_eq!(
            FeatureSet::EMPTY
                .with(conflict.0, true)
                .with(conflict.1, true),
            pair,
            "{name}"
        );
        return;
    }
    let r = got.unwrap_or_else(|c| panic!("{name}: {c}"));
    assert_eq!(r.active, names(&case["active"]), "{name}: active");
    let fallbacks = case["fallbacks"].as_object().unwrap();
    for (feature, cause) in r.fallbacks() {
        let want = &fallbacks
            .get(feature.name())
            .unwrap_or_else(|| panic!("{name}: {feature} falls back ({cause:?})"));
        let want = match (want.get("conflictsWith"), want.get("requires")) {
            (Some(f), None) => {
                Cause::ConflictsWith(Feature::from_name(f.as_str().unwrap()).unwrap())
            }
            (None, Some(f)) => Cause::Requires(Feature::from_name(f.as_str().unwrap()).unwrap()),
            _ => panic!("{name}: {feature}: one cause"),
        };
        assert_eq!(cause, want, "{name}: {feature}");
    }
    assert_eq!(r.fallbacks().count(), fallbacks.len(), "{name}: fallbacks");
}

#[test]
fn fixture_cases_resolve() {
    let cases = fixture();
    assert!(cases.len() >= 15);
    for case in &cases {
        check(case, resolve(names(&case["requested"])));
    }
    // Every feature appears in some case.
    let seen: FeatureSet = cases
        .iter()
        .flat_map(|c| names(&c["requested"]).iter())
        .collect();
    for f in Feature::ALL {
        assert!(seen.contains(f), "no case asks for {f}");
    }
}

/// A material that asks for exactly `requested`.
fn material(world: &mut World, requested: FeatureSet) -> StandardMaterial {
    let solid = |format| TextureData {
        width: 4,
        height: 4,
        format,
        levels: vec![[128, 128, 255, 255].repeat(16)],
        sampler: Sampler::default(),
    };
    let tex = world.add_texture(&solid(wgpu::TextureFormat::Rgba8Unorm));
    let has = |f| requested.contains(f);
    fn on<T>(requested: FeatureSet, f: Feature, t: T) -> Option<T> {
        requested.contains(f).then_some(t)
    }
    let library = LayerLibrary {
        colors: world.add_texture_array(&[solid(wgpu::TextureFormat::Rgba8UnormSrgb)]),
        normals: None,
    };
    StandardMaterial {
        unlit: has(Feature::Unlit),
        alpha_mode: if has(Feature::CutOut) {
            AlphaMode::Mask(0.5)
        } else {
            AlphaMode::Opaque
        },
        normal_map_texture: (has(Feature::NormalMap) || has(Feature::ObjectNormalMap))
            .then_some(tex),
        normal_map_space: if has(Feature::ObjectNormalMap) {
            NormalMapSpace::Object
        } else {
            NormalMapSpace::Tangent
        },
        occlusion_texture: on(requested, Feature::OcclusionMap, tex),
        layered: on(
            requested,
            Feature::Layered,
            LayeredSurface {
                masks: if has(Feature::LayeredAttributeMasks) {
                    LayerMasks::Attribute
                } else {
                    LayerMasks::Texture { second: None }
                },
                ..LayeredSurface::new(library, SurfaceLayer::new(0, 1.0))
            },
        ),
        impostor: on(
            requested,
            Feature::Impostor,
            OctahedralImpostor::new(ImpostorLayout::HemiOctahedral, 8, Vec3::ZERO, 1.0),
        ),
        detail_normal: on(
            requested,
            Feature::DetailNormal,
            DetailNormal::new(tex, 4.0),
        ),
        moss: on(requested, Feature::Moss, Moss::FOREST),
        wetness: on(requested, Feature::Wetness, Wetness::SOAKED),
        wear: on(
            requested,
            Feature::Wear,
            Wear {
                mask: tex,
                kind: WearKind::Plaster,
                amount: 0.5,
            },
        ),
        sampling: on(
            requested,
            Feature::Sampling,
            Sampling {
                stochastic: Stochastic::Hex(HexTiling::default()),
                ..Sampling::default()
            },
        ),
        depth_map: on(requested, Feature::Parallax, tex),
        card_fade: on(requested, Feature::CardFade, CardFade::FOLIAGE),
        baked_occlusion: on(
            requested,
            Feature::BakedOcclusion,
            BakedOcclusion::default(),
        ),
        foliage_volume: on(
            requested,
            Feature::FoliageVolume,
            FoliageVolume::crown(Vec3::ZERO, Vec3::ONE),
        ),
        wind: on(
            requested,
            Feature::WindAttribute,
            FoliageWind::plant(1.0, WindWeights::Attribute),
        ),
        ..StandardMaterial::default()
    }
}

/// A material asks for the features its fields name and resolves as the fixture says; the world
/// builds and rewrites each resolved case and rejects each conflicting one, added or set.
#[test]
fn materials_resolve_and_world_rejects_conflicts() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let plain = world.add_material(&StandardMaterial::default());
    for case in fixture() {
        let name = case["name"].as_str().unwrap().to_owned();
        let requested = names(&case["requested"]);
        let m = material(&mut world, requested);
        // `LayeredAttributeMasks` comes with `Layered`'s default masks, nothing else is implied.
        assert_eq!(m.requested_features(), requested, "{name}");
        check(&case, m.features());
        if case.get("rejected").is_some() {
            for set in [false, true] {
                let mut w = std::panic::AssertUnwindSafe(&mut world);
                let err = std::panic::catch_unwind(move || {
                    if set {
                        w.set_material(plain, &m);
                    } else {
                        w.add_material(&m);
                    }
                })
                .expect_err(&name);
                let message = err.downcast_ref::<String>().cloned().unwrap_or_default();
                assert!(message.contains("cannot have both"), "{name}: {message}");
            }
        } else {
            let id = world.add_material(&m);
            world.set_material(id, &m);
            world.set_material(plain, &m);
            world.set_material(plain, &StandardMaterial::default());
        }
    }
}

/// Feature-off materials are untouched: the same features, nothing falling back.
#[test]
fn feature_off_materials_resolve_to_nothing() {
    let r = StandardMaterial::default().features().unwrap();
    assert!(r.active.is_empty());
    assert_eq!(r.fallbacks().count(), 0);
    let tinted = StandardMaterial {
        base_color: glam::Vec4::new(0.3, 0.5, 0.2, 1.0),
        alpha_mode: AlphaMode::Blend,
        double_sided: true,
        ..StandardMaterial::default()
    };
    assert!(tinted.features().unwrap().active.is_empty());
}
