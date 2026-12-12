use super::*;
use std::sync::Arc;

fn cube(size: u32) -> Arc<Cubemap> {
    Arc::new(Cubemap {
        size,
        format: wgpu::TextureFormat::Rgba8Unorm,
        levels: (0..=size.ilog2())
            .map(|m| vec![127; ((size >> m).pow(2) * 4 * 6) as usize])
            .collect(),
    })
}

#[test]
fn environment_uploads_follow_changed_maps() {
    let f = Fixture::new();
    let r = f.gpu.renderer();
    let mut scene = scene(Lights::None);
    let mut observations = Vec::new();
    for size in [8, 32, 128] {
        let mut view = Viewport::new(r, 48, 48);
        let mut prepare = |environment| {
            scene.environment = environment;
            r.prepare(&mut view, &f.world, &scene, &[]);
            view.work()
        };
        prepare(None);
        let steady = prepare(None);
        let a = cube(1);
        let b = cube(1);
        let large = cube(size);
        let env = |d: &Arc<Cubemap>, s: &Arc<Cubemap>, intensity| {
            Some(EnvironmentMap {
                diffuse: d.clone(),
                specular: s.clone(),
                intensity,
            })
        };
        let delta = |w: PrepareWork| {
            (
                w.upload_bytes - steady.upload_bytes,
                w.allocations - steady.allocations,
            )
        };
        let cold = delta(prepare(env(&a, &large, 1.0)));
        let held = delta(prepare(env(&a, &large, 0.5)));
        let edit = delta(prepare(env(&b, &large, 0.5)));
        let swapped = delta(prepare(env(&large, &b, 0.5)));
        let alias = delta(prepare(env(&b, &b, 0.5)));
        let off = delta(prepare(None));
        let shared = delta(prepare(env(&large, &large, 1.0)));
        let bytes = large.levels.iter().map(|m| m.len() as u64).sum::<u64>();
        record(
            "environment-cube-edits",
            json!({"resident_side":size}),
            json!({
                "edited_bytes":edit.0, "edited_textures":edit.1,"held_bytes":held.0,
                "swapped_bytes":swapped.0,"aliased_bytes":alias.0,"cold_shared_textures":shared.1
            }),
        );
        observations.push((bytes, cold, held, edit, swapped, alias, off, shared));
    }
    for (bytes, cold, held, edit, swapped, alias, off, shared) in observations {
        assert_eq!(cold, (24 + bytes, 2));
        assert_eq!(held, (0, 0));
        assert_eq!(edit, (24, 1));
        assert_eq!(swapped, (0, 0));
        assert_eq!(alias, (0, 0));
        assert_eq!(off, (0, 0));
        assert_eq!(shared, (bytes, 1));
    }
}
