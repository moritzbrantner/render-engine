//! Which sun cascades a frame redraws (`SunShadows::cascade_update_intervals`, #184).
//!
//! Bevy fits and draws every cascade every frame, and so does a default frame here. A cascade
//! with an interval above 1 is redrawn on its frames only and otherwise keeps its map and the
//! matrices it was drawn with, so its texels stay where they were and nothing swims; a moving
//! caster's shadow in it lags by up to `interval − 1` frames. The far cascades change least
//! from one frame to the next and are the ones worth keeping.
//!
//! A kept cascade is fitted with a margin, so the view can move on inside it, and is redrawn
//! early when the view slice no longer fits inside it with texels to spare for the biases and
//! the filter, or when the sun has turned. Every cascade is redrawn when the settings, the map
//! size or the world change, or when the shadow maps are replaced. As
//! `packages/three-lighting`'s `StaggeredCascades` (cascades.js).

use super::projection::Cascade;
use crate::scene::{MAX_CASCADES, STAGGER_MARGIN, SunShadows};
use arrayvec::ArrayVec;
use glam::{Mat4, Vec3};

/// A kept cascade follows a sun that turned less than this since it was drawn (cos 0.5°).
const SUN_TURN_COS: f32 = 0.999_961_9;
/// Texels a kept cascade keeps to spare around the view slice.
const SLICE_MARGIN_TEXELS: f32 = 8.0;

/// One of a frame's cascades.
#[derive(Clone, Copy, Debug)]
pub(super) struct FrameCascade {
    /// The slice's far bound (view distance).
    pub(super) far: f32,
    pub(super) cascade: Cascade,
    /// Whether this frame draws its map; otherwise the map of an earlier frame stands.
    pub(super) redraw: bool,
}

#[derive(Default)]
pub(super) struct StaggeredCascades {
    /// What the kept cascades were fitted for: the settings, the map size and the world.
    key: Option<(SunShadows, u32, u64)>,
    ranges: ArrayVec<(f32, f32), MAX_CASCADES>,
    /// Per cascade its last fit and the sun's direction then.
    kept: [Option<(Cascade, Vec3)>; MAX_CASCADES],
    /// The cascades the last frame was to redraw: their maps hold that fit only once the frame
    /// is encoded.
    redrawn: [bool; MAX_CASCADES],
    frame: u64,
}

impl StaggeredCascades {
    /// Forgets every kept cascade: the next frame redraws all.
    pub(super) fn reset(&mut self) {
        self.key = None;
        self.kept = [None; MAX_CASCADES];
    }

    /// The frame last prepared was never encoded: the cascades it was to redraw still hold an
    /// older frame's map (or none), which their new fit does not describe, so the next frame
    /// redraws them. The cascades it kept stand as they were.
    pub(super) fn not_drawn(&mut self) {
        for (kept, redrawn) in self.kept.iter_mut().zip(self.redrawn) {
            if redrawn {
                *kept = None;
            }
        }
    }

    /// This frame's cascades, nearest first. `world` is the id of the world drawn.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn update(
        &mut self,
        shadows: &SunShadows,
        map_size: u32,
        sun_direction: Vec3,
        fov_y: f32,
        aspect: f32,
        world_from_view: Mat4,
        world: u64,
    ) -> ArrayVec<FrameCascade, MAX_CASCADES> {
        let key = (*shadows, map_size, world);
        if self.key != Some(key) {
            self.reset();
            self.ranges = shadows.iter_cascade_ranges().collect();
            self.key = Some(key);
        }
        let sun = sun_direction.normalize();
        let frame = self.frame;
        self.frame += 1;
        self.redrawn = [false; MAX_CASCADES];
        self.ranges
            .iter()
            .copied()
            .enumerate()
            .map(|(i, (near, far))| {
                let interval = u64::from(shadows.cascade_update_intervals[i].max(1));
                if interval > 1
                    && !(frame + i as u64).is_multiple_of(interval)
                    && let Some((cascade, drawn_for)) = self.kept[i]
                    && drawn_for.dot(sun) >= SUN_TURN_COS
                    && cascade.holds_slice(
                        near,
                        far,
                        map_size,
                        fov_y,
                        aspect,
                        world_from_view,
                        SLICE_MARGIN_TEXELS,
                    )
                {
                    return FrameCascade {
                        far,
                        cascade,
                        redraw: false,
                    };
                }
                let margin = if interval > 1 { STAGGER_MARGIN } else { 0.0 };
                let cascade = Cascade::fit_with_margin(
                    near,
                    far,
                    map_size,
                    sun_direction,
                    fov_y,
                    aspect,
                    world_from_view,
                    margin,
                );
                self.kept[i] = (interval > 1).then_some((cascade, sun));
                self.redrawn[i] = true;
                FrameCascade {
                    far,
                    cascade,
                    redraw: true,
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::renderer::projection::look_at;

    fn frame(
        staggered: &mut StaggeredCascades,
        shadows: &SunShadows,
        eye: Vec3,
        sun: Vec3,
        world: u64,
    ) -> Vec<bool> {
        let world_from_view = look_at(eye, eye + Vec3::new(0.0, -0.3, -1.0), Vec3::Y).inverse();
        staggered
            .update(shadows, 2048, sun, 0.9, 16.0 / 9.0, world_from_view, world)
            .iter()
            .map(|c| c.redraw)
            .collect()
    }

    const SUN: Vec3 = Vec3::new(0.3, -1.0, -0.4);

    #[test]
    fn default_intervals_redraw_every_cascade_with_bevys_fit() {
        let shadows = SunShadows::default();
        let mut staggered = StaggeredCascades::default();
        let eye = Vec3::new(3.0, 4.0, 5.0);
        for _ in 0..3 {
            assert_eq!(frame(&mut staggered, &shadows, eye, SUN, 1), [true; 4]);
        }
        let world_from_view = look_at(eye, eye + Vec3::new(0.0, -0.3, -1.0), Vec3::Y).inverse();
        let cascades = staggered.update(&shadows, 2048, SUN, 0.9, 16.0 / 9.0, world_from_view, 1);
        for (c, (near, far)) in cascades.iter().zip(shadows.cascade_ranges()) {
            let bevy = Cascade::fit(near, far, 2048, SUN, 0.9, 16.0 / 9.0, world_from_view);
            assert_eq!(c.cascade.clip_from_world, bevy.clip_from_world);
            assert_eq!(c.cascade.texel_size, bevy.texel_size);
        }
    }

    #[test]
    fn cascades_of_one_interval_take_turns_and_keep_their_matrices_in_between() {
        let shadows = SunShadows {
            cascade_update_intervals: [1, 2, 2, 3],
            ..SunShadows::default()
        };
        let mut staggered = StaggeredCascades::default();
        let eye = Vec3::new(3.0, 4.0, 5.0);
        // The first frame draws all; then (frame + cascade) % interval picks.
        assert_eq!(frame(&mut staggered, &shadows, eye, SUN, 1), [true; 4]);
        assert_eq!(
            frame(&mut staggered, &shadows, eye, SUN, 1),
            [true, true, false, false]
        );
        assert_eq!(
            frame(&mut staggered, &shadows, eye, SUN, 1),
            [true, false, true, false]
        );
        assert_eq!(
            frame(&mut staggered, &shadows, eye, SUN, 1),
            [true, true, false, true]
        );
        let world_from_view = look_at(eye, eye + Vec3::new(0.0, -0.3, -1.0), Vec3::Y).inverse();
        let a = staggered.update(&shadows, 2048, SUN, 0.9, 16.0 / 9.0, world_from_view, 1);
        // A few centimetres on: a kept cascade's matrix is the one it was drawn with.
        let moved = look_at(
            eye + Vec3::X * 0.05,
            eye + Vec3::new(0.05, -0.3, -1.0),
            Vec3::Y,
        )
        .inverse();
        let b = staggered.update(&shadows, 2048, SUN, 0.9, 16.0 / 9.0, moved, 1);
        let kept: Vec<usize> = (0..4).filter(|&i| !b[i].redraw).collect();
        assert!(!kept.is_empty());
        for i in kept {
            assert_eq!(a[i].cascade.clip_from_world, b[i].cascade.clip_from_world);
        }
    }

    #[test]
    fn a_kept_cascade_is_redrawn_when_the_view_leaves_it_the_sun_turns_or_the_key_changes() {
        let shadows = SunShadows {
            cascade_update_intervals: [8; 4],
            ..SunShadows::default()
        };
        let mut staggered = StaggeredCascades::default();
        let eye = Vec3::new(3.0, 4.0, 5.0);
        assert_eq!(frame(&mut staggered, &shadows, eye, SUN, 1), [true; 4]);
        // Standing still, each cascade waits for its turn (cascade 3's is frame 5).
        assert_eq!(frame(&mut staggered, &shadows, eye, SUN, 1), [false; 4]);
        // Far away: no slice fits its kept cascade.
        let far = eye + Vec3::new(500.0, 0.0, 300.0);
        assert_eq!(frame(&mut staggered, &shadows, far, SUN, 1), [true; 4]);
        assert_eq!(frame(&mut staggered, &shadows, far, SUN, 1), [false; 4]);
        // The sun turned by more than half a degree.
        let turned = Vec3::new(0.32, -1.0, -0.4);
        assert_eq!(frame(&mut staggered, &shadows, far, turned, 1), [true; 4]);
        // Another world, other settings.
        assert_eq!(frame(&mut staggered, &shadows, far, turned, 2), [true; 4]);
        let finer = SunShadows {
            min_caster_texels: 2.0,
            ..shadows
        };
        assert_eq!(frame(&mut staggered, &finer, far, turned, 2), [true; 4]);
    }

    #[test]
    fn changing_the_split_distances_replaces_cached_ranges_with_the_same_count() {
        let mut state = StaggeredCascades::default();
        let initial = SunShadows {
            cascade_update_intervals: [u32::MAX; MAX_CASCADES],
            ..SunShadows::default()
        };
        let view = Mat4::from_translation(Vec3::new(1.0, 3.0, 5.0));
        state.update(&initial, 2048, SUN, 0.9, 1.5, view, 1);
        let changed = SunShadows {
            max_distance: 250.0,
            overlap_proportion: 0.35,
            ..initial
        };
        let updated = state.update(&changed, 2048, SUN, 0.9, 1.5, view, 1);
        for (row, (near, far)) in updated.iter().zip(changed.cascade_ranges()) {
            let fit =
                Cascade::fit_with_margin(near, far, 2048, SUN, 0.9, 1.5, view, STAGGER_MARGIN);
            assert!(row.redraw);
            assert_eq!(row.far, far);
            assert_eq!(row.cascade.clip_from_world, fit.clip_from_world);
        }
    }

    /// A frame prepared but never encoded drew no map: what it was to redraw is redrawn by the
    /// next frame, and what it kept stays kept.
    #[test]
    fn a_frame_never_encoded_redraws_what_it_was_to_draw() {
        let shadows = SunShadows {
            cascade_update_intervals: [8; 4],
            ..SunShadows::default()
        };
        let mut staggered = StaggeredCascades::default();
        let eye = Vec3::new(3.0, 4.0, 5.0);
        assert_eq!(frame(&mut staggered, &shadows, eye, SUN, 1), [true; 4]);
        staggered.not_drawn();
        assert_eq!(frame(&mut staggered, &shadows, eye, SUN, 1), [true; 4]);
        // Drawn this time: the next frames keep them, encoded or not.
        assert_eq!(frame(&mut staggered, &shadows, eye, SUN, 1), [false; 4]);
        staggered.not_drawn();
        assert_eq!(frame(&mut staggered, &shadows, eye, SUN, 1), [false; 4]);
    }
}

#[cfg(test)]
#[path = "stagger_work.rs"]
mod work_tests;
