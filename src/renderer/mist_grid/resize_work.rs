use super::*;
use crate::{
    headless::Headless,
    height_fog::{HeightFog, MistShape, MistVolume},
};

#[test]
fn mist_grid_resize_work() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let r = gpu.renderer();
    let fog = HeightFog::new(Vec3::ONE, 0.0, 0.0, 0.0).with_volume(MistVolume {
        shape: MistShape::Sphere {
            center: Vec3::ZERO,
            radius: 2.0,
        },
        density: 0.2,
    });
    let mut samples = Vec::new();
    for changes in [4, 16, 64] {
        let mut v = Viewport::new(r, 256, 144);
        v.set_height_fog(Some(fog.clone()));
        let mut fields = r.prepare_mist_grid(&mut v, Vec3::ZERO).unwrap();
        let mut views = 0;
        let mut bindings = 0;
        for i in 0..changes {
            let previous = v.mist_grid.as_ref().unwrap();
            let view = previous.view.clone();
            let input = previous.frame_group.clone();
            let output = previous.grid_group.clone();
            v.set_render_scale(r, if i % 2 == 0 { 0.75 } else { 1.0 });
            let next_fields = r
                .prepare_mist_grid(&mut v, Vec3::X * (i + 1) as f32)
                .unwrap();
            assert_eq!((next_fields.z, next_fields.w), (128.0, 72.0));
            assert_ne!(
                next_fields.y, fields.y,
                "the current eye sets the far distance"
            );
            fields = next_fields;
            let grid = v.mist_grid.as_ref().unwrap();
            views += usize::from(view != grid.view);
            bindings +=
                usize::from(input != grid.frame_group) + usize::from(output != grid.grid_group);
        }
        let previous = v.mist_grid.as_ref().unwrap().view.clone();
        // A one-pixel output resize can keep the grid; rounding at the next scale
        // changes its aspect enough to require a different number of columns.
        v.resize(r, 255, 144);
        let same = r.prepare_mist_grid(&mut v, Vec3::ZERO).unwrap();
        assert_eq!((same.z, same.w), (128.0, 72.0));
        let same_view = previous == v.mist_grid.as_ref().unwrap().view;
        v.set_render_scale(r, 0.75);
        let fields = r.prepare_mist_grid(&mut v, Vec3::ZERO).unwrap();
        assert_eq!((fields.z, fields.w), (127.0, 72.0));
        assert_ne!(previous, v.mist_grid.as_ref().unwrap().view);
        crate::work_evidence::record(
            "mist-grid-resizes",
            serde_json::json!({"changes":changes}),
            serde_json::json!({"view_replacements":views, "group_replacements":bindings}),
        );
        samples.push((views, bindings, same_view));
    }
    for sample in samples {
        assert_eq!(sample, (0, 0, true), "the tile dimensions stayed fixed");
    }
}
