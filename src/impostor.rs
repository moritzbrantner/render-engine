//! Octahedral impostors (#388, Ryan Brucks, *Octahedral Impostors*, 2018): a piece drawn far
//! away as one camera-facing card that shows the views of an atlas baked around it, as
//! asset-tooling's kits ship their last level (`octahedral-impostor-v1`, asset-tooling#1060,
//! its `docs/impostors.md`).
//!
//! The atlas holds `frames × frames` orthographic views of the piece, each a square frame over
//! its bounding sphere: frame (col, row), row 0 at the top, looks along the direction
//! [`OctahedralImpostor::frame_direction`] gives (towards the viewer), its right
//! `normalize(+Y × view)` (+X at a pole) and its up `view × right`. Three maps: the albedo with the coverage in
//! alpha (`base_color_texture`), the normal in the piece's own frame with the depth in alpha
//! (`normal_map_texture`: `0.5 + dot(p − centre, view) / (2 · radius)`, 1 nearest the viewer) and
//! the translucency in red with the roughness in green (`metallic_roughness_texture`).
//!
//! A material with [`StandardMaterial::impostor`](crate::material::StandardMaterial::impostor)
//! draws [`OctahedralImpostor::card`]'s mesh as that card: per instance it faces the camera (or,
//! in the shadow maps, the light) over the sphere; per fragment the view's place on the grid picks
//! three frames and their weights ([`OctahedralImpostor::blend`]); each is sampled where the
//! fragment's ray meets the surface its depth gives (two parallax steps,
//! [`OctahedralImpostor::frame_uv`]), the three blended by their coverage. The fragment then
//! shades at that surface point with the blended normal through the instance's normal matrix,
//! like any lit material (translucency scaled per texel, a crown volume, fog, cloud shadows),
//! and sways with the wind's main bend from the instance's origin. This module is the CPU
//! reference `lit.wgsl`'s impostor section and three-lighting's `impostor.ts` follow.

use crate::mesh::MeshData;
use glam::{UVec2, Vec2, Vec3, Vec4};

/// Which directions an atlas's frames cover.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ImpostorLayout {
    /// The upper hemisphere (asset-tooling's `hemi-octahedral`): trees and bushes, seen from the
    /// ground and from above. A view from below takes the frames at the horizon.
    #[default]
    HemiOctahedral,
    /// The whole sphere (`octahedral`): pieces also seen from below.
    Octahedral,
}

/// An octahedral impostor atlas's layout (`octahedral-impostor-v1`), in the frame of the mesh
/// its card replaces.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OctahedralImpostor {
    pub layout: ImpostorLayout,
    /// Views per side of the atlas (4 to 32).
    pub frames: u32,
    /// The bounding sphere every frame covers: its centre and radius (m, the mesh's frame).
    pub center: Vec3,
    pub radius: f32,
    /// What the depth map's 0 and 1 stand for along a frame's view (m from the centre, towards
    /// the viewer): `[−radius, radius]` in asset-tooling's atlases.
    pub depth_range: Vec2,
}

impl OctahedralImpostor {
    /// An atlas of `frames × frames` views over the sphere at `center`, `radius` across, its
    /// depth over the whole sphere.
    pub fn new(layout: ImpostorLayout, frames: u32, center: Vec3, radius: f32) -> Self {
        Self {
            layout,
            frames,
            center,
            radius,
            depth_range: Vec2::new(-radius, radius),
        }
    }

    /// The unit direction (towards the viewer, mesh frame) frame `(col, row)` was baked from:
    /// asset-tooling's view rule.
    pub fn frame_direction(&self, frame: UVec2) -> Vec3 {
        #[cfg(test)]
        tests::FRAME_DIRECTIONS.set(tests::FRAME_DIRECTIONS.get() + 1);
        let n = self.frames as f32;
        let u = 2.0 * (frame.x as f32 + 0.5) / n - 1.0;
        let v = 2.0 * (frame.y as f32 + 0.5) / n - 1.0;
        let d = match self.layout {
            ImpostorLayout::HemiOctahedral => {
                let (x, z) = ((u + v) * 0.5, (u - v) * 0.5);
                Vec3::new(x, 1.0 - x.abs() - z.abs(), z)
            }
            ImpostorLayout::Octahedral => {
                let y = 1.0 - u.abs() - v.abs();
                if y < 0.0 {
                    Vec3::new(
                        (1.0 - v.abs()) * u.signum(),
                        y,
                        (1.0 - u.abs()) * v.signum(),
                    )
                } else {
                    Vec3::new(u, y, v)
                }
            }
        };
        d.normalize()
    }

    /// Where the view direction `view` (towards the viewer, mesh frame) lies on the grid of
    /// frames: frame `(col, row)` at its own direction, continuous between them, clamped to the
    /// grid. The inverse of [`Self::frame_direction`].
    pub fn grid(&self, view: Vec3) -> Vec2 {
        // Not zero for an exact axis, so the octahedron's lower faces fold the right way.
        let sign = |x: f32| if x < 0.0 { -1.0 } else { 1.0 };
        let mut d = view;
        if self.layout == ImpostorLayout::HemiOctahedral {
            d.y = d.y.max(0.0);
        }
        let p = d / (d.x.abs() + d.y.abs() + d.z.abs()).max(1e-12);
        let uv = match self.layout {
            ImpostorLayout::HemiOctahedral => Vec2::new(p.x + p.z, p.x - p.z),
            ImpostorLayout::Octahedral if p.y < 0.0 => {
                Vec2::new((1.0 - p.z.abs()) * sign(p.x), (1.0 - p.x.abs()) * sign(p.z))
            }
            ImpostorLayout::Octahedral => Vec2::new(p.x, p.z),
        };
        let n = self.frames as f32;
        ((uv + 1.0) * 0.5 * n - 0.5).clamp(Vec2::ZERO, Vec2::splat(n - 1.0))
    }

    /// The three frames a view blends and their weights (summing to 1; Brucks): the corners of
    /// the grid triangle its place lies in, weighted by their barycentric coordinates.
    pub fn blend(&self, view: Vec3) -> [(UVec2, f32); 3] {
        let g = self.grid(view);
        let last = self.frames.max(2) as f32 - 2.0;
        let base = g.floor().min(Vec2::splat(last));
        let f = g - base;
        let b = base.as_uvec2();
        if f.x + f.y <= 1.0 {
            [
                (b, 1.0 - f.x - f.y),
                (b + UVec2::X, f.x),
                (b + UVec2::Y, f.y),
            ]
        } else {
            [
                (b + UVec2::ONE, f.x + f.y - 1.0),
                (b + UVec2::X, 1.0 - f.y),
                (b + UVec2::Y, 1.0 - f.x),
            ]
        }
    }

    /// A frame's right and up axes (mesh frame) for its direction `view`.
    pub fn frame_axes(view: Vec3) -> (Vec3, Vec3) {
        let horizontal = Vec3::Y.cross(view);
        // The baker fixes the right axis to +X when the view is vertical.
        let right = if horizontal.length_squared() < 1e-18 {
            Vec3::X
        } else {
            horizontal.normalize()
        };
        (right, view.cross(right))
    }

    /// Where `point` (mesh frame) lies in frame `frame` of the atlas, as texture coordinates of
    /// the whole atlas: its frame's orthographic projection, kept half a texel (`texels`
    /// texels per frame) inside the frame.
    pub fn frame_uv(&self, frame: UVec2, point: Vec3, texels: f32) -> Vec2 {
        let view = self.frame_direction(frame);
        self.frame_projection(frame, view, texels)(point)
    }

    #[inline]
    fn frame_projection(&self, frame: UVec2, view: Vec3, texels: f32) -> impl Fn(Vec3) -> Vec2 {
        let (right, up) = Self::frame_axes(view);
        let inset = 0.5 / texels.max(1.0);
        move |point| {
            let q = point - self.center;
            let st = Vec2::new(
                0.5 + q.dot(right) / (2.0 * self.radius),
                0.5 - q.dot(up) / (2.0 * self.radius),
            )
            .clamp(Vec2::splat(inset), Vec2::splat(1.0 - inset));
            (frame.as_vec2() + st) / self.frames as f32
        }
    }

    /// The distance (m) along frame `view`'s direction from the centre that a depth-map value
    /// stands for.
    pub fn depth_offset(&self, depth: f32) -> f32 {
        self.depth_range.x + depth * (self.depth_range.y - self.depth_range.x)
    }

    /// Where the ray from `origin` along `ray` (mesh frame) meets the plane `offset` metres from
    /// the centre towards frame direction `view`.
    pub fn ray_hit(&self, origin: Vec3, ray: Vec3, view: Vec3, offset: f32) -> Vec3 {
        self.plane_intersection(origin, ray, view)(offset)
    }

    #[inline]
    fn plane_intersection(&self, origin: Vec3, ray: Vec3, view: Vec3) -> impl Fn(f32) -> Vec3 {
        let denom = ray.dot(view);
        let denom = if denom.abs() < 1e-4 { -1e-4 } else { denom };
        let plane = (origin - self.center).dot(view);
        move |offset| origin + ray * ((offset - plane) / denom)
    }

    /// Frame `frame`'s texture coordinates on the ray from `origin` along `ray` (mesh frame),
    /// after the parallax steps: the ray meets the frame's middle plane, then (`depth` reading
    /// the depth map there, `steps` times) the plane the depth found gives.
    pub fn parallax_uv(
        &self,
        frame: UVec2,
        origin: Vec3,
        ray: Vec3,
        texels: f32,
        steps: u32,
        depth: impl Fn(Vec2) -> f32,
    ) -> Vec2 {
        let view = self.frame_direction(frame);
        let project = self.frame_projection(frame, view, texels);
        let hit = self.plane_intersection(origin, ray, view);
        let mut uv = project(hit(0.0));
        for _ in 0..steps {
            let offset = self.depth_offset(depth(uv));
            uv = project(hit(offset));
        }
        uv
    }

    /// The card an impostor material draws: four corners whose `TEXCOORD_0` places them on the
    /// camera-facing quad (the vertex shader ignores their positions), at corners of the
    /// sphere's box, so culling sees the whole sphere. Its white `COLOR_0` and +Y normals are
    /// unused.
    pub fn card(&self) -> MeshData {
        let r = self.radius;
        let c = self.center;
        MeshData {
            // Their box is the sphere's.
            positions: vec![
                c + Vec3::new(-r, r, r),
                c + Vec3::new(r, r, -r),
                c + Vec3::new(-r, -r, -r),
                c + Vec3::new(r, -r, r),
            ],
            normals: vec![Vec3::Y; 4],
            uvs: vec![
                Vec2::new(0.0, 0.0),
                Vec2::new(1.0, 0.0),
                Vec2::new(0.0, 1.0),
                Vec2::new(1.0, 1.0),
            ],
            colors: vec![Vec4::ONE; 4],
            // Counter-clockwise as seen from the viewer the card faces.
            indices: vec![2, 3, 1, 2, 1, 0],
            ..MeshData::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::cell::Cell;

    thread_local! { pub(super) static FRAME_DIRECTIONS: Cell<u32> = const { Cell::new(0) }; }

    #[test]
    fn parallax_work_follows_the_refinements() {
        let mut samples = Vec::new();
        for frames in [4, 15, 32] {
            let a = atlas(ImpostorLayout::Octahedral, frames);
            for steps in [0, 2, 16, 32] {
                FRAME_DIRECTIONS.set(0);
                let reads = Cell::new(0);
                let uv = a.parallax_uv(
                    UVec2::new(2, 1),
                    Vec3::new(1.0, 7.0, 2.0),
                    Vec3::NEG_Y,
                    32.0,
                    steps,
                    |uv| {
                        reads.set(reads.get() + 1);
                        0.25 + 0.5 * uv.x
                    },
                );
                assert!(uv.is_finite());
                let directions = FRAME_DIRECTIONS.get();
                samples.push(
                    serde_json::json!({
                        "dimensions": {"frames": frames, "projections": steps + 1},
                        "metrics": {"frame_directions": directions, "depth_reads": reads.get()}
                    })
                    .to_string(),
                );
                assert_eq!((directions, reads.get()), (1, steps));
            }
        }
        if let Some(dir) = std::env::var_os("RENDER_WORK_DIR") {
            std::fs::write(
                std::path::Path::new(&dir).join("impostor-parallax-native.jsonl"),
                samples.join("\n"),
            )
            .unwrap();
        }
    }

    fn atlas(layout: ImpostorLayout, frames: u32) -> OctahedralImpostor {
        OctahedralImpostor::new(layout, frames, Vec3::new(0.5, 6.0, -0.2), 7.0)
    }

    #[test]
    fn every_frame_lies_at_its_own_place_on_the_grid() {
        for layout in [ImpostorLayout::HemiOctahedral, ImpostorLayout::Octahedral] {
            for frames in [4, 5, 8, 15, 16, 31, 32] {
                let a = atlas(layout, frames);
                for col in 0..frames {
                    for row in 0..frames {
                        let f = UVec2::new(col, row);
                        let g = a.grid(a.frame_direction(f));
                        assert!(
                            (g - f.as_vec2()).abs().max_element() < 1e-4,
                            "{layout:?} {frames}: {f} at {g}"
                        );
                        // Seen along its own direction, a frame blends with no other.
                        let own: f32 = a
                            .blend(a.frame_direction(f))
                            .iter()
                            .filter(|b| b.0 == f)
                            .map(|b| b.1)
                            .sum();
                        assert!(own > 0.9999, "{layout:?} {frames}: {f} weighs {own}");
                    }
                }
            }
        }
    }

    #[test]
    fn the_weights_sum_to_one_and_move_continuously() {
        let a = atlas(ImpostorLayout::HemiOctahedral, 16);
        let mut last: Option<[f32; 256]> = None;
        for i in 0..2000 {
            let t = i as f32 / 2000.0 * std::f32::consts::TAU;
            let view = Vec3::new(t.cos(), 0.4 + 0.3 * (3.0 * t).sin(), t.sin()).normalize();
            let blend = a.blend(view);
            let sum: f32 = blend.iter().map(|b| b.1).sum();
            assert!((sum - 1.0).abs() < 1e-5, "{sum}");
            let mut weights = [0.0; 256];
            for (f, w) in blend {
                assert!(w >= -1e-5, "{w}");
                weights[(f.y * 16 + f.x) as usize] += w;
            }
            if let Some(last) = last {
                let change: f32 = last.iter().zip(&weights).map(|(a, b)| (a - b).abs()).sum();
                assert!(change < 0.2, "a step of {change}");
            }
            last = Some(weights);
        }
    }

    #[test]
    fn a_view_from_below_the_horizon_takes_the_horizons_frames() {
        let a = atlas(ImpostorLayout::HemiOctahedral, 16);
        let below = Vec3::new(0.6, -0.5, 0.3).normalize();
        let level = Vec3::new(0.6, 0.0, 0.3).normalize();
        assert!((a.grid(below) - a.grid(level)).length() < 1e-5);
    }

    #[test]
    fn odd_atlas_centres_use_the_bakers_polar_axes() {
        for layout in [ImpostorLayout::HemiOctahedral, ImpostorLayout::Octahedral] {
            let a = OctahedralImpostor::new(layout, 5, Vec3::ZERO, 2.0);
            let f = UVec2::splat(2);
            let view = a.frame_direction(f);
            assert_eq!(view, Vec3::Y);
            assert_eq!(OctahedralImpostor::frame_axes(view), (Vec3::X, Vec3::NEG_Z));
            assert_eq!(
                a.frame_uv(f, Vec3::new(1.0, 0.0, 1.0), 32.0),
                Vec2::splat(0.55)
            );
        }
    }

    #[test]
    fn ray_hit_uses_the_translated_plane_and_guards_grazing_rays() {
        let a = atlas(ImpostorLayout::Octahedral, 8);
        let origin = a.center + Vec3::new(1.0, 3.0, -2.0);
        for (ray, offset, t) in [
            (Vec3::new(2.0, -1.0, 0.5), 1.0, 2.0),
            (Vec3::new(2.0, 1.0, 0.5), -1.0, -4.0),
            (Vec3::X, 2.0, 10_000.0),
            (Vec3::new(1.0, 0.00005, 0.0), 2.0, 10_000.0),
        ] {
            let hit = a.ray_hit(origin, ray, Vec3::Y, offset);
            assert!(hit.abs_diff_eq(origin + ray * t, 1e-5), "{ray}: {hit}");
        }
    }

    #[test]
    fn each_polar_refinement_reads_the_last_hits_uv() {
        let mut a = OctahedralImpostor::new(ImpostorLayout::Octahedral, 5, Vec3::ZERO, 2.0);
        a.depth_range = Vec2::new(-0.25, 0.75);
        // From (1,3,1) the ray reaches y=h at x=1-0.2(3-h), z=1+0.1(3-h).
        let uv_at = |h: f32| {
            (Vec2::splat(2.5) + Vec2::new(1.0 - 0.2 * (3.0 - h), 1.0 + 0.1 * (3.0 - h)) / 4.0) / 5.0
        };
        let h = Cell::new(0.0);
        let reads = Cell::new(0);
        let uv = a.parallax_uv(
            UVec2::splat(2),
            Vec3::new(1.0, 3.0, 1.0),
            Vec3::new(-0.2, -1.0, 0.1).normalize(),
            32.0,
            4,
            |uv| {
                assert!((uv - uv_at(h.get())).abs().max_element() < 1e-6);
                reads.set(reads.get() + 1);
                let depth = uv.x * uv.y;
                h.set(-0.25 + depth);
                depth
            },
        );
        assert_eq!(reads.get(), 4);
        assert!((uv - uv_at(h.get())).abs().max_element() < 1e-6);
    }

    #[test]
    fn a_point_on_the_centre_plane_projects_where_its_frame_shows_it() {
        let a = atlas(ImpostorLayout::Octahedral, 8);
        let f = UVec2::new(5, 2);
        let view = a.frame_direction(f);
        let (right, up) = OctahedralImpostor::frame_axes(view);
        // The frame's top left quarter.
        let p = a.center + (-right + up) * 0.5 * a.radius;
        let uv = a.frame_uv(f, p, 32.0);
        let want = (f.as_vec2() + Vec2::splat(0.25)) / 8.0;
        assert!((uv - want).length() < 1e-5, "{uv} {want}");
        // Seen along its own direction, the parallax lands where the depth puts the surface.
        let origin = p + view * 50.0;
        let got = a.parallax_uv(f, origin, -view, 32.0, 2, |_| 0.9);
        assert!((got - want).length() < 1e-5, "{got} {want}");
    }
}
