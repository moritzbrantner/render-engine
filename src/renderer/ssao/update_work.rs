//! Observe resource identity across same-depth look and quality edits.
use super::*;
use crate::headless::Headless;

#[test]
fn ssao_update_work() {
    let Ok(gpu) = Headless::new() else { return };
    let renderer = gpu.renderer();
    if renderer.supports_ambient_occlusion().is_err() {
        return;
    }
    let mut samples = Vec::new();
    for updates in [4, 16, 64] {
        let mut textures = 0;
        let mut groups = 0;
        let mut pipeline_changes = 0;
        for depth in [
            AmbientOcclusionDepth::Prepass,
            AmbientOcclusionDepth::MainPass,
        ] {
            let mut viewport = Viewport::new(renderer, 64, 36);
            let mut settings = AmbientOcclusion {
                depth,
                ..AmbientOcclusion::DEFAULT
            };
            viewport
                .set_ambient_occlusion(renderer, Some(settings))
                .unwrap();
            for i in 0..updates {
                let targets = viewport.ssao.as_ref().unwrap();
                let view = targets.ao_view.clone();
                let previous = [
                    targets.preprocess_group.clone(),
                    targets.ssao_group.clone(),
                    targets.denoise_group.clone(),
                ];
                let pipeline = targets.ssao_pipeline.clone();
                match i % 4 {
                    0 => settings.radius += 0.1,
                    1 => settings.thickness += 0.01,
                    2 => {
                        settings.quality = if i % 8 == 2 {
                            AmbientOcclusionQuality::Low
                        } else {
                            AmbientOcclusionQuality::High
                        }
                    }
                    _ => {}
                }
                viewport
                    .set_ambient_occlusion(renderer, Some(settings))
                    .unwrap();
                let next = viewport.ssao.as_mut().unwrap();
                next.prepare(renderer, Mat4::IDENTITY, Mat4::IDENTITY, false);
                textures += usize::from(next.ao_view != view);
                groups += [
                    &next.preprocess_group,
                    &next.ssao_group,
                    &next.denoise_group,
                ]
                .into_iter()
                .zip(previous)
                .filter(|(a, b)| *a != b)
                .count();
                pipeline_changes += usize::from(next.ssao_pipeline != pipeline);
            }
        }
        crate::work_evidence::record(
            "viewport-ssao-updates",
            serde_json::json!({"updates":updates}),
            serde_json::json!({"output_view_replacements":textures,"texture_group_replacements":groups,"quality_pipeline_changes":pipeline_changes}),
        );
        samples.push((updates, textures, groups, pipeline_changes));
    }
    for (updates, textures, groups, pipelines) in samples {
        assert_eq!((textures, groups, pipelines), (0, 0, updates / 2));
    }
}
