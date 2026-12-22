//! Pipeline variant classification (#400): a material's [`MaterialVariant`], a draw's
//! [`DrawVariant`] and the pipelines it picks in each pass, and the warm-up naming exactly the
//! pipelines the draws use. CPU only: indices, no pipelines compiled.

use super::{
    pipelines::{DrawVariant, LIT_SLOTS, MaterialVariant, face_variant, shadow_pipeline_index},
    ssao::prepass_index,
    viewport::Phase,
    warm_up::{DrawPass, Warmup},
};
use crate::{
    features::{Feature, FeatureSet},
    impostor::{ImpostorLayout, OctahedralImpostor},
    material::{AlphaMode, StandardMaterial},
    mesh_pool::VertexKind,
    wind::FoliageWind,
};
use glam::Vec3;
use std::collections::HashSet;

/// A material's alpha mode, impostor, wind, pixel depth offset and faces.
#[derive(Clone, Copy, Default)]
struct Spec {
    alpha: Option<AlphaMode>,
    impostor: bool,
    wind: bool,
    depth_offset: bool,
    /// Parallax among its resolved features (a depth map to march).
    parallax: bool,
    double_sided: bool,
}

impl Spec {
    fn material(self) -> StandardMaterial {
        StandardMaterial {
            alpha_mode: self.alpha.unwrap_or(AlphaMode::Opaque),
            impostor: self.impostor.then(|| {
                OctahedralImpostor::new(ImpostorLayout::HemiOctahedral, 8, Vec3::ZERO, 1.0)
            }),
            wind: self.wind.then(|| FoliageWind::tree(4.0)),
            parallax_depth_offset: self.depth_offset,
            double_sided: self.double_sided,
            ..Default::default()
        }
    }

    fn active(self) -> FeatureSet {
        FeatureSet::default().with(Feature::Parallax, self.parallax)
    }

    fn variant(self) -> MaterialVariant {
        MaterialVariant::of(&self.material(), self.active())
    }
}

const MASK: Option<AlphaMode> = Some(AlphaMode::Mask(0.5));
const COVERAGE: Option<AlphaMode> = Some(AlphaMode::AlphaToCoverage);
const BLEND: Option<AlphaMode> = Some(AlphaMode::Blend);

/// The materials the tables run over: every alpha mode, impostors over each, wind, pixel depth
/// offsets with and without parallax, double-sided ones.
fn specs() -> Vec<(&'static str, Spec)> {
    let s = Spec::default();
    let offset = Spec {
        depth_offset: true,
        parallax: true,
        ..s
    };
    vec![
        ("opaque", s),
        ("mask", Spec { alpha: MASK, ..s }),
        (
            "coverage",
            Spec {
                alpha: COVERAGE,
                ..s
            },
        ),
        ("blend", Spec { alpha: BLEND, ..s }),
        (
            "opaque impostor",
            Spec {
                impostor: true,
                ..s
            },
        ),
        (
            "mask impostor",
            Spec {
                alpha: MASK,
                impostor: true,
                ..s
            },
        ),
        (
            "coverage impostor",
            Spec {
                alpha: COVERAGE,
                impostor: true,
                ..s
            },
        ),
        (
            "blend impostor",
            Spec {
                alpha: BLEND,
                impostor: true,
                ..s
            },
        ),
        ("opaque wind", Spec { wind: true, ..s }),
        (
            "mask wind",
            Spec {
                alpha: MASK,
                wind: true,
                ..s
            },
        ),
        ("opaque offset", offset),
        (
            "mask offset",
            Spec {
                alpha: MASK,
                ..offset
            },
        ),
        (
            "coverage offset",
            Spec {
                alpha: COVERAGE,
                ..offset
            },
        ),
        (
            "blend offset",
            Spec {
                alpha: BLEND,
                ..offset
            },
        ),
        (
            "offset without parallax",
            Spec {
                parallax: false,
                ..offset
            },
        ),
        (
            "double-sided",
            Spec {
                double_sided: true,
                ..s
            },
        ),
        (
            "double-sided coverage wind",
            Spec {
                alpha: COVERAGE,
                wind: true,
                double_sided: true,
                ..s
            },
        ),
    ]
}

#[test]
fn material_variant_reads_alpha_mode_impostor_wind_and_depth_offset() {
    // (name, phase, coverage, depth offset, wind)
    let expected = [
        ("opaque", Phase::Opaque, false, false, false),
        ("mask", Phase::Mask, false, false, false),
        ("coverage", Phase::Mask, true, false, false),
        ("blend", Phase::Blend, false, false, false),
        // An impostor always cuts out (#388), alpha-to-coverage staying so.
        ("opaque impostor", Phase::Mask, false, false, false),
        ("mask impostor", Phase::Mask, false, false, false),
        ("coverage impostor", Phase::Mask, true, false, false),
        ("blend impostor", Phase::Mask, false, false, false),
        ("opaque wind", Phase::Opaque, false, false, true),
        ("mask wind", Phase::Mask, false, false, true),
        ("opaque offset", Phase::Opaque, false, true, false),
        ("mask offset", Phase::Mask, false, true, false),
        ("coverage offset", Phase::Mask, true, true, false),
        // Blended draws write no depth, so no offset (#382).
        ("blend offset", Phase::Blend, false, false, false),
        (
            "offset without parallax",
            Phase::Opaque,
            false,
            false,
            false,
        ),
        ("double-sided", Phase::Opaque, false, false, false),
        ("double-sided coverage wind", Phase::Mask, true, false, true),
    ];
    let specs = specs();
    assert_eq!(specs.len(), expected.len());
    for ((name, spec), (row, phase, coverage, depth_offset, wind)) in
        specs.into_iter().zip(expected)
    {
        assert_eq!(name, row);
        let v = spec.variant();
        assert_eq!(
            (v.phase, v.coverage, v.depth_offset, v.wind, v.double_sided),
            (phase, coverage, depth_offset, wind, spec.double_sided),
            "{name}"
        );
    }
}

#[test]
fn draw_phase_overrides_water_and_fading_opaque_draws() {
    let opaque = Spec::default().variant();
    let blend = Spec {
        alpha: BLEND,
        ..Spec::default()
    }
    .variant();
    assert_eq!(opaque.draw_phase(false, false), Phase::Opaque);
    // A fading opaque instance dithers with the masked pipelines (#277)…
    assert_eq!(opaque.draw_phase(false, true), Phase::Mask);
    // …a blended one stays blended.
    assert_eq!(blend.draw_phase(false, true), Phase::Blend);
    assert_eq!(opaque.draw_phase(true, true), Phase::Water);
    assert_eq!(blend.draw_phase(true, false), Phase::Water);
}

/// Each pass's pipeline for a plain, single-sided draw: the main pass's slots, whether its
/// shadow caster reads the material, its prepass and its mirrored view's slot.
#[test]
fn draw_variant_picks_each_pass_pipeline() {
    let plain = |phase, coverage, depth_offset, wind| {
        let material = MaterialVariant {
            phase,
            coverage,
            depth_offset,
            wind,
            double_sided: false,
        };
        DrawVariant::new(VertexKind::Plain, 0, phase, material)
    };
    // (phase, coverage, depth offset, wind) → (main slots, shadow reads material, reflected slot)
    type Row = ((Phase, bool, bool, bool), (&'static [usize], bool, usize));
    let table: [Row; 9] = [
        ((Phase::Opaque, false, false, false), (&[0], false, 0)),
        ((Phase::Opaque, false, false, true), (&[0], true, 0)),
        ((Phase::Opaque, false, true, false), (&[8], false, 8)),
        // Masked: into the depth, then shaded over it (#327).
        ((Phase::Mask, false, false, false), (&[4, 5], true, 1)),
        // With a pixel depth offset, cut out and shaded at once (#382).
        ((Phase::Mask, false, true, false), (&[9], true, 9)),
        ((Phase::Mask, true, false, false), (&[6, 7], true, 1)),
        ((Phase::Mask, true, true, false), (&[10], true, 9)),
        ((Phase::Blend, false, false, false), (&[2], true, 2)),
        // Coverage is a masked draw's alone.
        ((Phase::Blend, true, false, false), (&[2], true, 2)),
    ];
    for ((phase, coverage, offset, wind), (main, reads, reflected)) in table {
        let v = plain(phase, coverage, offset, wind);
        let row = format!("{phase:?} coverage {coverage} offset {offset} wind {wind}");
        assert_eq!(v.main().collect::<Vec<_>>(), main, "{row}");
        assert_eq!(v.shadow_reads_material, reads, "{row}");
        assert_eq!(
            v.shadow(true),
            shadow_pipeline_index(VertexKind::Plain, true, 0, reads),
            "{row}"
        );
        assert_eq!(
            v.prepass(),
            prepass_index(VertexKind::Plain, 0, phase == Phase::Mask, offset),
            "{row}"
        );
        // The mirrored view flips the winding: face variant 1.
        assert_eq!(v.reflected(), LIT_SLOTS + reflected, "{row}");
    }
}

/// `Warmup::material` names every pipeline a draw of the material uses, in every pass, mirrored
/// or not, fading or not: what `prepare` and `encode` pick, through the same classification.
#[test]
fn warm_up_of_a_material_covers_its_draws() {
    for (name, spec) in specs() {
        let material = spec.material();
        let variant = MaterialVariant::of(&material, spec.active());
        // Without a depth map to resolve parallax from, the material alone names the rest.
        if !spec.parallax {
            assert_eq!(
                Warmup::default().material(&material),
                Warmup::default().material_variant(variant),
                "{name}"
            );
        }
        for (mirrored, fades) in [(false, false), (true, false), (false, true), (true, true)] {
            let warmup = Warmup {
                mirrored,
                // `Warmup::of`: a fading retained instance.
                masked: fades,
                local_shadows: true,
                ..Warmup::default()
            }
            .material_variant(variant);
            let named: HashSet<_> = warmup.draw_pipelines(true, true).into_iter().collect();
            for vertex in [VertexKind::Plain, VertexKind::Skinned] {
                let warmup = Warmup {
                    skinned: vertex.skinned(),
                    ..warmup
                };
                let named: HashSet<_> = if vertex.skinned() {
                    warmup.draw_pipelines(true, true).into_iter().collect()
                } else {
                    named.clone()
                };
                let phase = variant.draw_phase(false, fades);
                let face = face_variant(mirrored, material.double_sided);
                let draw = DrawVariant::new(vertex, face, phase, variant);
                let row = format!("{name}: mirrored {mirrored}, fades {fades}, {vertex:?}");
                assert!(warmup.draw_variants().contains(&draw), "{row}");
                let mut used: Vec<_> = draw.main().map(|i| (DrawPass::Main, i)).collect();
                for local in [false, true] {
                    used.push((DrawPass::Shadow, draw.shadow(local)));
                }
                if phase != Phase::Blend {
                    used.push((DrawPass::Prepass, draw.prepass()));
                    used.push((DrawPass::Reflection, draw.reflected()));
                }
                for pipeline in used {
                    assert!(named.contains(&pipeline), "{row}: {pipeline:?}");
                }
            }
        }
    }
}

/// Every flag on names as many draw pipelines as the handwritten enumeration before #400 did:
/// 388 main-pass and shadow pipelines (the shadows share the second UV set's and second mask's
/// kinds), 144 prepass and 144 reflection ones.
#[test]
fn warm_up_of_everything_keeps_its_pipeline_count() {
    let count = |prepass, reflections| {
        Warmup::ALL
            .draw_pipelines(prepass, reflections)
            .into_iter()
            .collect::<HashSet<_>>()
            .len()
    };
    let (kinds, faces) = (VertexKind::COUNT, 4);
    // Main: opaque, masked depth and shade, coverage depth and shade, blended, and the depth
    // offset's opaque, masked and coverage, for each kind and face.
    let main = kinds * faces * 9;
    assert_eq!(main, 324);
    assert_eq!(count(false, false), 388);
    // Prepass and reflections: opaque and masked, with and without an offset.
    assert_eq!(count(true, false), 388 + kinds * faces * 4);
    assert_eq!(count(true, true), 388 + kinds * faces * 8);
}

/// `Warmup::likely_variants` are the draws of the materials it was given, among those its flags
/// cross into, and none that only the crossing makes.
#[test]
fn a_warm_up_knows_its_materials_own_draws() {
    let mut warmup = Warmup::default();
    assert!(warmup.likely_variants().is_empty());
    let mut own = HashSet::new();
    for (name, spec) in specs() {
        let m = spec.variant();
        warmup = warmup.material_variant(m);
        let draw = DrawVariant::new(
            VertexKind::Plain,
            face_variant(false, m.double_sided),
            m.phase,
            m,
        );
        own.insert(draw);
        let likely: HashSet<_> = warmup.likely_variants().into_iter().collect();
        assert_eq!(likely, own, "{name}");
        let all: HashSet<_> = warmup.draw_variants().into_iter().collect();
        assert!(likely.is_subset(&all), "{name}");
    }
}

/// `Renderer::warm_up` compiles what the declared materials draw with before the variants its
/// flags only cross into: worldgen's opaque ground and double-sided leaves in the wind, with
/// compact meshes, name 40 more that its start never drew with.
#[test]
fn a_warm_up_compiles_the_declared_materials_first() {
    let Ok(gpu) = crate::headless::Headless::new() else {
        eprintln!("skipped: no wgpu adapter");
        return;
    };
    let renderer = gpu.renderer();
    let viewport = crate::renderer::Viewport::new(renderer, 32, 32);
    let leaves = Spec {
        alpha: MASK,
        wind: true,
        double_sided: true,
        ..Spec::default()
    };
    let materials = [Spec::default().material(), leaves.material()];
    let warmup = Warmup {
        compact: true,
        grass: true,
        ..Warmup::default()
    }
    .materials(&materials);
    let order = renderer.warm_up_variants(&viewport, &warmup);
    let place = |pass: DrawPass, index: usize| {
        let set = match pass {
            DrawPass::Main => &renderer.main_set(&viewport).lit,
            DrawPass::Shadow => &renderer.shadow_pipelines,
            _ => unreachable!("neither occlusion nor reflections"),
        };
        (order.iter()).position(|(s, i)| std::ptr::eq(*s, set) && *i == index)
    };
    let own: HashSet<_> = (warmup.pipelines_of(warmup.likely_variants(), false, false))
        .into_iter()
        .collect();
    let last = own.iter().map(|&(p, i)| place(p, i).expect("warmed up"));
    assert_eq!(last.max(), Some(own.len() - 1), "nothing goes between them");
    let all: HashSet<_> = warmup.draw_pipelines(false, false).into_iter().collect();
    assert!(all.len() >= 2 * own.len(), "{} of {}", own.len(), all.len());
    for (pass, index) in all {
        assert!(place(pass, index).is_some(), "every variant still compiles");
    }
}
