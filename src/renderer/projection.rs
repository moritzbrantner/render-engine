//! View and projection matrices and the sun's cascade fit.

use glam::{Mat3, Mat4, Vec3, Vec4};

/// The rotation of Bevy `Transform::looking_to(direction, up)`.
pub(super) fn looking_to(direction: Vec3, up: Vec3) -> Mat3 {
    // Bevy's fallbacks: no direction looks along −z, and one along `up` (a camera straight
    // above its target, a sun at the zenith) takes any right perpendicular to it.
    let back = -direction.try_normalize().unwrap_or(Vec3::NEG_Z);
    let right = up
        .cross(back)
        .try_normalize()
        .unwrap_or_else(|| up.normalize().any_orthonormal_vector());
    Mat3::from_cols(right, back.cross(right), back)
}

/// Right-handed view matrix (the inverse of Bevy `Transform::looking_at(target, up)`).
pub fn look_at(eye: Vec3, target: Vec3, up: Vec3) -> Mat4 {
    (Mat4::from_translation(eye) * Mat4::from_mat3(looking_to(target - eye, up))).inverse()
}

/// Bevy's right-handed infinite reverse-Z perspective projection.
pub(crate) fn perspective_infinite_reverse(fov_y: f32, aspect: f32, near: f32) -> Mat4 {
    let h = 1.0 / (0.5 * fov_y).tan();
    Mat4::from_cols(
        Vec4::new(h / aspect, 0.0, 0.0, 0.0),
        Vec4::new(0.0, h, 0.0, 0.0),
        Vec4::new(0.0, 0.0, 0.0, -1.0),
        Vec4::new(0.0, 0.0, near, 0.0),
    )
}

/// One sun shadow cascade, fitted to the camera frustum slice `near..far` (view distances)
/// exactly like Bevy's `calculate_cascade` (diameter rounded up to whole metres, centre snapped
/// to texels).
#[derive(Clone, Copy, Debug)]
pub struct Cascade {
    pub clip_from_world: Mat4,
    pub texel_size: f32,
    /// The cascade's depth, from the casters' side of the slice to its far side (m).
    pub depth_range: f32,
}

/// The eight view-space corners of the camera frustum slice `near..far`, near ones first.
fn slice_corners(near: f32, far: f32, fov_y: f32, aspect: f32) -> [[Vec3; 4]; 2] {
    let t = (fov_y * 0.5).tan();
    [-near, -far].map(|z| {
        let a = z.abs() * t;
        [
            Vec3::new(a * aspect, -a, z),
            Vec3::new(a * aspect, a, z),
            Vec3::new(-a * aspect, a, z),
            Vec3::new(-a * aspect, -a, z),
        ]
    })
}

impl Cascade {
    /// Bevy's fit.
    pub fn fit(
        near: f32,
        far: f32,
        map_size: u32,
        sun_direction: Vec3,
        fov_y: f32,
        aspect: f32,
        world_from_view: Mat4,
    ) -> Self {
        Self::fit_with_margin(
            near,
            far,
            map_size,
            sun_direction,
            fov_y,
            aspect,
            world_from_view,
            0.0,
        )
    }

    /// Whether the camera frustum slice `near..far` lies inside this cascade with
    /// `margin_texels` of its texels to spare on every side: then every receiver in the slice,
    /// moved by the normal and depth biases and sampled by the filter, still finds its texels in
    /// this cascade's map (`SunShadows::cascade_update_intervals`).
    #[allow(clippy::too_many_arguments)]
    pub fn holds_slice(
        &self,
        near: f32,
        far: f32,
        map_size: u32,
        fov_y: f32,
        aspect: f32,
        world_from_view: Mat4,
        margin_texels: f32,
    ) -> bool {
        let xy = 1.0 - 2.0 * margin_texels / map_size as f32;
        let z = margin_texels * self.texel_size / self.depth_range;
        slice_corners(near, far, fov_y, aspect)
            .as_flattened()
            .iter()
            .all(|c| {
                let p = self
                    .clip_from_world
                    .project_point3(world_from_view.transform_point3(*c));
                p.x.abs() <= xy && p.y.abs() <= xy && p.z >= z && p.z <= 1.0 - z
            })
    }

    /// [`Cascade::fit`], widened on every side by `margin_proportion` of its diameter, rounded
    /// up to whole metres (0: Bevy's fit); whole metres keep the texel size and its snapping
    /// stable.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_with_margin(
        near: f32,
        far: f32,
        map_size: u32,
        sun_direction: Vec3,
        fov_y: f32,
        aspect: f32,
        world_from_view: Mat4,
        margin_proportion: f32,
    ) -> Self {
        // Light orientation of Bevy `Transform::looking_to(direction, Vec3::Y)`.
        let world_from_light = Mat4::from_mat3(looking_to(sun_direction, Vec3::Y));
        let light_from_view = world_from_light.transpose() * world_from_view;

        let planes = slice_corners(near, far, fov_y, aspect);
        let corners = planes.as_flattened();
        let (mut min, mut max) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for &c in corners {
            let p = light_from_view.transform_point3(c);
            min = min.min(p);
            max = max.max(p);
        }
        let body = (corners[0] - corners[6]).length_squared();
        let far = (corners[4] - corners[6]).length_squared();
        let fitted = body.max(far).sqrt().ceil();
        let margin = if margin_proportion > 0.0 {
            (fitted * margin_proportion).ceil()
        } else {
            0.0
        };
        let diameter = fitted + 2.0 * margin;
        let texel_size = diameter / map_size as f32;
        let centre = Vec3::new(
            (0.5 * (min.x + max.x) / texel_size).floor() * texel_size,
            (0.5 * (min.y + max.y) / texel_size).floor() * texel_size,
            max.z + margin,
        );
        let depth_range = centre.z - (min.z - margin);
        let t = world_from_light.transpose();
        let cascade_from_world =
            Mat4::from_cols(t.x_axis, t.y_axis, t.z_axis, (-centre).extend(1.0));
        let r = depth_range.recip();
        let clip_from_cascade = Mat4::from_cols(
            Vec4::new(2.0 / diameter, 0.0, 0.0, 0.0),
            Vec4::new(0.0, 2.0 / diameter, 0.0, 0.0),
            Vec4::new(0.0, 0.0, r, 0.0),
            Vec4::new(0.0, 0.0, 1.0, 1.0),
        );
        Self {
            clip_from_world: clip_from_cascade * cascade_from_world,
            texel_size,
            depth_range,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cascade_covers_the_view_slice() {
        let eye = Vec3::new(6.0, 5.0, 8.0);
        let world_from_view = look_at(eye, Vec3::ZERO, Vec3::Y).inverse();
        let c = Cascade::fit(
            0.1,
            30.0,
            2048,
            Vec3::new(-0.4, -1.0, -0.3),
            45f32.to_radians(),
            16.0 / 9.0,
            world_from_view,
        );
        // A point the camera looks at, inside the shadow range, lands inside the cascade.
        let p = c.clip_from_world.project_point3(Vec3::ZERO);
        assert!(
            p.x.abs() < 1.0 && p.y.abs() < 1.0 && (0.0..=1.0).contains(&p.z),
            "{p}"
        );
        assert!(c.texel_size > 0.0 && c.texel_size < 0.05);
    }

    /// A sun at the zenith and a camera straight above its target have no right-hand side from
    /// `up × back`: Bevy takes any perpendicular one, and so do the cascades and the view.
    #[test]
    fn a_vertical_sun_and_a_vertical_camera_have_finite_matrices() {
        let eye = Vec3::new(6.0, 5.0, 8.0);
        let world_from_view = look_at(eye, Vec3::ZERO, Vec3::Y).inverse();
        for sun in [Vec3::NEG_Y, Vec3::Y, Vec3::new(0.0, -3.0, 0.0)] {
            let c = Cascade::fit(
                0.1,
                30.0,
                2048,
                sun,
                45f32.to_radians(),
                16.0 / 9.0,
                world_from_view,
            );
            assert!(c.clip_from_world.is_finite(), "sun {sun}");
            let p = c.clip_from_world.project_point3(Vec3::ZERO);
            assert!(
                p.x.abs() < 1.0 && p.y.abs() < 1.0 && (0.0..=1.0).contains(&p.z),
                "sun {sun}: {p}"
            );
        }
        // Straight down: the ground under the eye is at the view's centre, 12 m ahead.
        let down = look_at(
            Vec3::new(1.0, 12.0, -2.0),
            Vec3::new(1.0, 0.0, -2.0),
            Vec3::Y,
        );
        assert!(down.is_finite());
        let p = down.transform_point3(Vec3::new(1.0, 0.0, -2.0));
        assert!((p - Vec3::new(0.0, 0.0, -12.0)).length() < 1e-4, "{p}");
        assert!((down.determinant() - 1.0).abs() < 1e-4);
        // No direction at all looks along −z, as Bevy does.
        assert_eq!(looking_to(Vec3::ZERO, Vec3::Y), Mat3::IDENTITY);
    }

    /// `Camera::up` rolls the view about its own axis (#691): the centre stays, the picture turns.
    #[test]
    fn up_rolls_the_view_about_its_axis() {
        let (eye, target) = (Vec3::new(6.0, 5.0, 8.0), Vec3::new(0.0, 0.6, -0.5));
        let level = look_at(eye, target, Vec3::Y);
        let point = Vec3::new(1.0, 2.0, -1.0);
        for angle in [0.4_f32, 1.9, 3.1] {
            let roll = Mat4::from_rotation_z(angle);
            // The world direction the rolled view has at its top.
            let up = level
                .inverse()
                .transform_vector3(roll.transform_vector3(Vec3::Y));
            let seen = look_at(eye, target, up).transform_point3(point);
            let turned = roll
                .inverse()
                .transform_point3(level.transform_point3(point));
            assert!((seen - turned).length() < 1e-4, "{angle}: {seen} {turned}");
        }
    }

    #[test]
    fn cascade_bounds_honor_single_slice_and_overlapping_geometric_splits() {
        use crate::scene::SunShadows;
        let settings = SunShadows {
            min_distance: 0.5,
            first_cascade_far_bound: 4.0,
            max_distance: 256.0,
            overlap_proportion: 0.25,
            ..SunShadows::default()
        };
        assert_eq!(settings.far_bounds(), [4.0, 16.0, 64.0, 256.0]);
        assert_eq!(
            settings.cascade_ranges(),
            [(0.5, 4.0), (3.0, 16.0), (12.0, 64.0), (48.0, 256.0)]
        );
        let single = SunShadows {
            num_cascades: 1,
            ..settings
        };
        assert_eq!(single.far_bounds(), [256.0]);
        assert_eq!(single.cascade_ranges(), [(0.5, 256.0)]);
    }

    #[test]
    fn default_cascades_follow_bevy_spacing() {
        let ranges = crate::scene::SunShadows::default().cascade_ranges();
        let expected = [(0.1, 10.0), (8.0, 24.662), (19.73, 60.822), (48.66, 150.0)];
        assert_eq!(ranges.len(), expected.len());
        for ((near, far), (en, ef)) in ranges.into_iter().zip(expected) {
            assert!(
                (near - en).abs() < 0.01 && (far - ef).abs() < 0.01,
                "{near}..{far}"
            );
        }
    }
}
