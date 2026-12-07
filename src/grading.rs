//! Colour grading and debanding (#275): Bevy's `ColorGrading` (white balance, hue, exposure and
//! per-section saturation, contrast, lift, gamma and gain before tone mapping, saturation after)
//! and `DebandDither`, applied in the tone-mapping pass. A viewport takes them with
//! `Viewport::set_color_grading` and `Viewport::set_deband_dither`; the default is the identity
//! and no dither, and frames are then byte-identical to a build without grading. Grades for an
//! art direction or a time of day blend with [`ColorGrading::lerp`].

use bytemuck::{Pod, Zeroable};
use glam::{Mat3, UVec4, Vec2, Vec3, Vec4};

/// How the frame is graded (Bevy `ColorGrading`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColorGrading {
    pub global: ColorGradingGlobal,
    /// The darker parts of the image (below `global.midtones_range`).
    pub shadows: ColorGradingSection,
    pub midtones: ColorGradingSection,
    /// The lighter parts of the image (above `global.midtones_range`).
    pub highlights: ColorGradingSection,
}

/// Grading of the whole image (Bevy `ColorGradingGlobal`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColorGradingGlobal {
    /// Exposure offset in stops.
    pub exposure: f32,
    /// White balance: the CIE 1931 x of the white point moves by `−temperature` (positive values
    /// warm the image, negative cool it), luminance kept.
    pub temperature: f32,
    /// White balance: the white point's y moves by `tint` (positive towards magenta, negative
    /// towards green).
    pub tint: f32,
    /// Hue rotation in radians.
    pub hue: f32,
    /// Saturation after tone mapping (1 neutral, 0 grey).
    pub post_saturation: f32,
    /// The levels (mean of r, g and b) between shadows, midtones and highlights; the sections
    /// blend over ±0.1 around each. Bevy's 0.2 and 0.7.
    pub midtones_range: Vec2,
}

impl Default for ColorGradingGlobal {
    fn default() -> Self {
        Self {
            exposure: 0.0,
            temperature: 0.0,
            tint: 0.0,
            hue: 0.0,
            post_saturation: 1.0,
            midtones_range: Vec2::new(0.2, 0.7),
        }
    }
}

/// Grading of shadows, midtones or highlights (Bevy `ColorGradingSection`): saturation and
/// contrast, then the ASC CDL `(i × gain + lift)^(1 / gamma)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColorGradingSection {
    pub saturation: f32,
    pub contrast: f32,
    pub gamma: f32,
    pub gain: f32,
    pub lift: f32,
}

impl Default for ColorGradingSection {
    fn default() -> Self {
        Self {
            saturation: 1.0,
            contrast: 1.0,
            gamma: 1.0,
            gain: 1.0,
            lift: 0.0,
        }
    }
}

impl Default for ColorGrading {
    /// The identity.
    fn default() -> Self {
        Self {
            global: ColorGradingGlobal::default(),
            shadows: ColorGradingSection::default(),
            midtones: ColorGradingSection::default(),
            highlights: ColorGradingSection::default(),
        }
    }
}

impl ColorGradingSection {
    fn lerp(&self, other: &Self, t: f32) -> Self {
        let l = |a: f32, b: f32| a + (b - a) * t;
        Self {
            saturation: l(self.saturation, other.saturation),
            contrast: l(self.contrast, other.contrast),
            gamma: l(self.gamma, other.gamma),
            gain: l(self.gain, other.gain),
            lift: l(self.lift, other.lift),
        }
    }
}

impl ColorGrading {
    /// The same grading for shadows, midtones and highlights (Bevy
    /// `ColorGrading::with_identical_sections`).
    pub fn with_identical_sections(
        global: ColorGradingGlobal,
        section: ColorGradingSection,
    ) -> Self {
        Self {
            global,
            shadows: section,
            midtones: section,
            highlights: section,
        }
    }

    /// Every value blended linearly from `self` (t = 0) to `other` (t = 1): grades keyed to the
    /// time of day or a region, crossfaded as the consumer's clock or camera moves.
    pub fn lerp(&self, other: &Self, t: f32) -> Self {
        let l = |a: f32, b: f32| a + (b - a) * t;
        let (a, b) = (&self.global, &other.global);
        Self {
            global: ColorGradingGlobal {
                exposure: l(a.exposure, b.exposure),
                temperature: l(a.temperature, b.temperature),
                tint: l(a.tint, b.tint),
                hue: l(a.hue, b.hue),
                post_saturation: l(a.post_saturation, b.post_saturation),
                midtones_range: a.midtones_range.lerp(b.midtones_range, t),
            },
            shadows: self.shadows.lerp(&other.shadows, t),
            midtones: self.midtones.lerp(&other.midtones, t),
            highlights: self.highlights.lerp(&other.highlights, t),
        }
    }

    /// Bevy's white-balance matrix (`ColorGradingUniform::from`): RGB to LMS (CAM16), scaled
    /// from the adjusted white point to D65, and back.
    pub fn white_balance(&self) -> Mat3 {
        const RGB_TO_LMS: Mat3 = Mat3::from_cols(
            Vec3::new(0.311692, 0.0905138, 0.00764433),
            Vec3::new(0.652085, 0.901341, 0.0486554),
            Vec3::new(0.0362225, 0.00814478, 0.943700),
        );
        const LMS_TO_RGB: Mat3 = Mat3::from_cols(
            Vec3::new(4.06305, -0.40791, -0.0118812),
            Vec3::new(-2.93241, 1.40437, -0.0486532),
            Vec3::new(-0.130646, 0.00353630, 1.0605344),
        );
        const D65_XY: Vec2 = Vec2::new(0.31272, 0.32903);
        const D65_LMS: Vec3 = Vec3::new(0.975538, 1.01648, 1.08475);
        let xy = D65_XY + Vec2::new(-self.global.temperature, self.global.tint);
        let white_lms = Vec3::new(0.701634, 1.15856, -0.904175)
            + (Vec3::new(-0.051461, 0.045854, 0.953127)
                + Vec3::new(0.452749, -0.296122, -0.955206) * xy.x)
                / xy.y;
        LMS_TO_RGB * Mat3::from_diagonal(D65_LMS / white_lms) * RGB_TO_LMS
    }

    fn sections(&self, f: impl Fn(&ColorGradingSection) -> f32) -> Vec4 {
        Vec4::new(
            f(&self.shadows),
            f(&self.midtones),
            f(&self.highlights),
            0.0,
        )
    }
}

/// `tonemap.wgsl`'s `Grading`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct GradingUniform {
    balance: [Vec4; 3],
    saturation: Vec4,
    contrast: Vec4,
    gamma: Vec4,
    gain: Vec4,
    lift: Vec4,
    /// x, y the midtones range, z the exposure (stops), w the hue (radians).
    global: Vec4,
    /// x the post-tone-mapping saturation.
    post: Vec4,
    /// x the hue rotation, y the white balance, z the sectional grading, w the deband dither:
    /// each 1 when on, as Bevy's pipeline keys leave them out otherwise.
    flags: UVec4,
}

impl GradingUniform {
    pub(crate) fn new(g: &ColorGrading, dither: bool) -> Self {
        let balance = g.white_balance();
        let default = ColorGradingSection::default();
        let sectional = [g.shadows, g.midtones, g.highlights]
            .iter()
            .any(|s| *s != default);
        Self {
            balance: [
                balance.x_axis.extend(0.0),
                balance.y_axis.extend(0.0),
                balance.z_axis.extend(0.0),
            ],
            saturation: g.sections(|s| s.saturation),
            contrast: g.sections(|s| s.contrast),
            gamma: g.sections(|s| s.gamma),
            gain: g.sections(|s| s.gain),
            lift: g.sections(|s| s.lift),
            global: Vec4::new(
                g.global.midtones_range.x,
                g.global.midtones_range.y,
                g.global.exposure,
                g.global.hue,
            ),
            post: Vec4::new(g.global.post_saturation, 0.0, 0.0, 0.0),
            flags: UVec4::new(
                u32::from(g.global.hue != 0.0),
                u32::from(g.global.temperature != 0.0 || g.global.tint != 0.0),
                u32::from(sectional),
                u32::from(dither),
            ),
        }
    }
}
