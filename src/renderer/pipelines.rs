//! Creates the renderer's fixed GPU state: bind group layouts, pipelines and samplers.

use super::{
    DEPTH_FORMAT, HDR_FORMAT, LazyModule, MainTargets, Renderer,
    msaa::PerTargets,
    textures::{load_lut, upload_cube},
    viewport::{Draw, OverlayInstance, Phase},
    warm_up::{Family, LazyPipelines},
};
use crate::{
    features::{Feature, FeatureSet},
    material::{AlphaMode, DepthBias, StandardMaterial},
    mesh_pool::VertexKind,
    particle_pass::ParticlePipelines,
    particle_sim::SimPipelines,
    scene::{Cubemap, Tonemapping},
    sky::SkyPipelines,
    world::streams,
};
use std::{
    ops::Range,
    sync::{Arc, OnceLock},
};
use wgpu::util::DeviceExt;

const TONY_MC_MAPFACE_LUT: &[u8] = include_bytes!("../luts/tony_mc_mapface.ktx2");
const AGX_LUT: &[u8] = include_bytes!("../luts/AgX-default_contrast.ktx2");

/// Which faces a pipeline rasterises: bit 0 winds mirrored instances clockwise, bit 1 draws back
/// faces (double-sided materials).
pub(super) const FACE_VARIANTS: usize = 4;

pub(super) fn face_variant(mirrored: bool, double_sided: bool) -> usize {
    usize::from(mirrored) | usize::from(double_sided) << 1
}

/// Index into `Renderer::shadow_pipelines`, in the order `Renderer::new` creates them. An opaque
/// caster reads its positions (and skin) alone, so a mesh with a second UV set (#337) casts with
/// the pipelines of one without.
pub(super) fn shadow_pipeline_index(
    vertex: VertexKind,
    local: bool,
    face: usize,
    masked: bool,
) -> usize {
    // Shadows never read the second surface mask (#549).
    let vertex = if masked {
        vertex.without_mask1()
    } else {
        vertex.without_uv1()
    };
    ((vertex as usize * 2 + usize::from(local)) * FACE_VARIANTS + face) * 2 + usize::from(masked)
}

/// The main pass's pipelines per vertex kind and face variant: opaque, masked, blended and
/// alpha-to-coverage (#276), then the masked and alpha-to-coverage ones' depth prepass and
/// shading over it (#327, [`Masked`]), then opaque, masked and alpha-to-coverage with a pixel
/// depth offset (#382: writing their depth, so without early depth testing; masked ones cut out
/// and shaded at once, depth written, in every part they draw in).
pub(super) const LIT_SLOTS: usize = 11;

/// How the main pass draws an alpha-masked draw (#327).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Masked {
    /// Cut out and shaded at once, writing depth: the single-sampled water reflections.
    Whole,
    /// Cut out into the depth alone, no colour written.
    Depth,
    /// Cut out again and shaded where the depth kept is its own (`Equal`, no depth writes),
    /// after `Depth`.
    Shade,
}

/// Which optional material features a main-pass pipeline's fragment stage is compiled with
/// (`lit.wgsl`'s `LIT_*` constants). A driver compiles every branch it is given, so a pipeline
/// with all of them takes about twice as long to compile as one with what a material asks for
/// (`docs/consumer-integration.md`, "What a lit pipeline costs to compile"). Few kinds, so
/// that materials share pipelines. The vertex stages and the shadow, prepass and masked depth
/// pipelines have one variant for all.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(super) enum LitKind {
    /// Every feature: a material with wear, parallax or an impostor, or with features of more
    /// than one kind below. It draws any material as the material's own kind does.
    #[default]
    Everything,
    /// The material's maps and terms every pipeline has (detail normals, moss, wetness, baked
    /// occlusion, …) and nothing optional.
    Plain,
    /// A layered surface (#393).
    Layered,
    /// Translucency (#274), a crown's volume (#342) or a card fade (#299).
    Foliage,
    /// Non-repetitive sampling (#263).
    Sampled,
}

impl LitKind {
    pub(super) const ALL: [Self; 5] = [
        Self::Everything,
        Self::Plain,
        Self::Layered,
        Self::Foliage,
        Self::Sampled,
    ];

    /// The kind `material` is drawn with, `active` being its resolved features (#399).
    fn of(material: &StandardMaterial, active: FeatureSet) -> Self {
        let has = |features: &[Feature]| features.iter().any(|f| active.contains(*f));
        if has(&[Feature::Wear, Feature::Parallax, Feature::Impostor])
            || material.impostor.is_some()
        {
            return Self::Everything;
        }
        let layered = has(&[Feature::Layered]);
        let foliage = has(&[Feature::FoliageVolume, Feature::CardFade])
            || material.translucency.is_some()
            || material.card_fade.is_some();
        let sampled = has(&[Feature::Sampling]);
        match (layered, foliage, sampled) {
            (false, false, false) => Self::Plain,
            (true, false, false) => Self::Layered,
            (false, true, false) => Self::Foliage,
            (false, false, true) => Self::Sampled,
            _ => Self::Everything,
        }
    }

    /// The fragment stage's constants for it, `blend` those of blended draws.
    pub(super) fn constants(self, blend: bool) -> Vec<(&'static str, f64)> {
        let on = |kind| f64::from(u8::from(self == Self::Everything || self == kind));
        let mut constants = vec![
            ("LIT_LAYERED", on(Self::Layered)),
            ("LIT_FOLIAGE", on(Self::Foliage)),
            ("LIT_SAMPLING", on(Self::Sampled)),
            ("LIT_UNCOMMON", on(Self::Everything)),
        ];
        // Only blended draws carry the light water scatters in before them.
        if blend {
            constants.push(("LIT_BLENDED", 1.0));
        }
        constants
    }
}

/// The main-pass pipelines of one [`LitKind`].
const LIT_KIND_LEN: usize = VertexKind::COUNT * FACE_VARIANTS * LIT_SLOTS;
/// All of them.
pub(super) const LIT_LEN: usize = LitKind::ALL.len() * LIT_KIND_LEN;

/// The kind, vertex kind, face variant and slot of a [`lit_pipeline_index`].
pub(super) fn lit_pipeline_parts(index: usize) -> (LitKind, VertexKind, usize, usize) {
    let rest = index % LIT_KIND_LEN;
    (
        LitKind::ALL[index / LIT_KIND_LEN],
        VertexKind::from_index(rest / (LIT_SLOTS * FACE_VARIANTS)),
        rest / LIT_SLOTS % FACE_VARIANTS,
        rest % LIT_SLOTS,
    )
}

/// The slots of the masked and alpha-to-coverage depth parts (#327).
const DEPTH_PART_SLOTS: [usize; 2] = [4, 6];

/// The pipeline that draws what `index`'s does with every feature compiled in: the same image.
pub(super) fn lit_with_everything(index: usize) -> Option<usize> {
    (index >= LIT_KIND_LEN).then_some(index % LIT_KIND_LEN)
}

/// Pipelines that draw what `index`'s does without its optional feature: the surface is there,
/// plainer than it will be. None for [`LitKind::Everything`], whose impostors are no surface
/// without theirs.
pub(super) fn lit_without_its_feature(index: usize) -> impl Iterator<Item = usize> {
    (1..LitKind::ALL.len())
        .filter(move |_| index >= LIT_KIND_LEN)
        .map(move |kind| kind * LIT_KIND_LEN + index % LIT_KIND_LEN)
        .filter(move |other| *other != index)
}

/// Index into `Renderer::lit_pipelines`, in the order `Renderer::new` creates them; `coverage`
/// picks the alpha-to-coverage pipeline for a masked draw whose material asks for it, `masked`
/// its part (other phases ignore both), `depth_offset` the pixel depth offset's (#382,
/// `StandardMaterial::writes_depth_offset`; blended draws ignore it, masked ones their part),
/// `kind` the optional features compiled in.
pub(super) fn lit_pipeline_index(
    vertex: VertexKind,
    face: usize,
    phase: Phase,
    coverage: bool,
    masked: Masked,
    depth_offset: bool,
    kind: LitKind,
) -> usize {
    let slot = match phase {
        Phase::Opaque if depth_offset => 8,
        Phase::Mask if depth_offset => 9 + usize::from(coverage),
        Phase::Opaque => 0,
        Phase::Mask => {
            usize::from(coverage) * 2
                + match masked {
                    Masked::Whole => 1,
                    Masked::Depth => 4,
                    Masked::Shade => 5,
                }
        }
        _ => 2,
    };
    // The depth part shades nothing: one pipeline for every kind, whose cut-out the shading
    // parts repeat.
    let kind = if DEPTH_PART_SLOTS.contains(&slot) {
        LitKind::Everything
    } else {
        kind
    };
    kind as usize * LIT_KIND_LEN + (vertex as usize * FACE_VARIANTS + face) * LIT_SLOTS + slot
}

/// A [`DepthBias`] (#598) as a key of pipelines: equal where the pipelines would be.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct BiasKey {
    constant: i32,
    slope_scale_bits: u32,
}

impl BiasKey {
    pub(super) const NONE: Self = Self {
        constant: 0,
        slope_scale_bits: 0,
    };

    /// `write`'s [`depth`] state, biased. Depth is reverse Z, so positive is nearer as it is.
    pub(super) fn depth(self, write: bool) -> wgpu::DepthStencilState {
        wgpu::DepthStencilState {
            bias: wgpu::DepthBiasState {
                constant: self.constant,
                slope_scale: f32::from_bits(self.slope_scale_bits),
                clamp: 0.0,
            },
            ..depth(write)
        }
    }
}

impl From<DepthBias> for BiasKey {
    fn from(bias: DepthBias) -> Self {
        assert!(
            bias.slope_scale.is_finite(),
            "a depth bias needs a finite slope_scale, not {}",
            bias.slope_scale
        );
        Self {
            constant: bias.constant,
            // -0 + 0 is 0.
            slope_scale_bits: (bias.slope_scale + 0.0).to_bits(),
        }
    }
}

/// What a material decides of its draws' pipeline variants (#400): one reading of its alpha
/// mode, impostor, wind, pixel depth offset and depth bias, for `prepare` (a draw's phase), `encode` (a
/// draw's [`DrawVariant`]) and `Warmup::material` (the variants to compile ahead).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct MaterialVariant {
    /// Its draws' phase: opaque, masked or blended (water is the world's to decide, and an
    /// opaque instance that fades draws masked, #277).
    pub(super) phase: Phase,
    /// Alpha-to-coverage (#276).
    pub(super) coverage: bool,
    /// Writes a pixel depth offset (#382).
    pub(super) depth_offset: bool,
    /// Moves in the wind (#273): its opaque shadow casters read the material.
    pub(super) wind: bool,
    pub(super) double_sided: bool,
    /// The optional features its main-pass pipelines are compiled with.
    pub(super) kind: LitKind,
    /// Its main-pass and reflection pipelines' depth bias (#598).
    pub(super) bias: BiasKey,
}

impl MaterialVariant {
    /// `material`'s, with `active` its resolved features (#399).
    pub(super) fn of(material: &StandardMaterial, active: FeatureSet) -> Self {
        let alpha_mode = material.drawn_alpha_mode();
        Self {
            phase: match alpha_mode {
                AlphaMode::Opaque => Phase::Opaque,
                AlphaMode::Mask(_) | AlphaMode::AlphaToCoverage => Phase::Mask,
                AlphaMode::Blend => Phase::Blend,
            },
            coverage: alpha_mode == AlphaMode::AlphaToCoverage,
            depth_offset: material.writes_depth_offset(active),
            wind: material.wind.is_some(),
            double_sided: material.double_sided,
            kind: LitKind::of(material, active),
            bias: material.depth_bias.into(),
        }
    }

    /// A world material's, its features resolved when it was added or set.
    pub(super) fn of_world(material: &crate::world::GpuMaterial) -> Self {
        Self::of(&material.material, material.features)
    }

    /// The phase of an instance's draw with it: a `water` material's own, and the masked one for
    /// an opaque instance that `fades` (#277: the masked pipelines dither, so the opaque ones keep
    /// their early depth test).
    pub(super) fn draw_phase(self, water: bool, fades: bool) -> Phase {
        match self.phase {
            _ if water => Phase::Water,
            Phase::Opaque if fades => Phase::Mask,
            phase => phase,
        }
    }
}

/// The phases the shadow passes draw.
pub(super) const SHADOW_PHASES: Range<Phase> = Phase::Opaque..Phase::End;
/// The phases the ambient occlusion prepass (#232) and the water reflections (#228) draw.
pub(super) const DEPTH_PHASES: Range<Phase> = Phase::Opaque..Phase::Water;

/// Everything that selects a draw's pipeline in each pass that draws it (#400): `encode` reads
/// it from the draw and its material, [`Warmup`](super::Warmup) enumerates the ones it names,
/// and both map it to the same pipelines through these methods.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct DrawVariant {
    pub(super) vertex: VertexKind,
    pub(super) face: usize,
    pub(super) phase: Phase,
    /// A masked draw of an alpha-to-coverage material (#276).
    pub(super) coverage: bool,
    /// Writes a pixel depth offset (#382).
    pub(super) depth_offset: bool,
    /// Its shadow caster reads the material and surface streams: masked and blended cut-outs,
    /// and casters in the wind (#273). Others take the opaque path (#174).
    pub(super) shadow_reads_material: bool,
    /// The optional features its main-pass and reflection pipelines are compiled with.
    pub(super) kind: LitKind,
    /// Which of the main pass's and the reflections' families it draws with
    /// ([`LitPipelines::family`]).
    pub(super) bias: BiasKey,
}

impl DrawVariant {
    pub(super) fn of(d: &Draw, material: MaterialVariant) -> Self {
        Self::new(d.vertex, d.face, d.phase, material)
    }

    /// A draw of `vertex` kind, `face` variant and `phase` with `material`.
    pub(super) fn new(
        vertex: VertexKind,
        face: usize,
        phase: Phase,
        material: MaterialVariant,
    ) -> Self {
        Self {
            vertex,
            face,
            phase,
            coverage: phase == Phase::Mask && material.coverage,
            depth_offset: material.depth_offset,
            shadow_reads_material: phase != Phase::Opaque || material.wind,
            kind: material.kind,
            bias: material.bias,
        }
    }

    /// Whether the main pass draws it into the masked depth part first (#327): masked draws
    /// without a pixel depth offset, which cut out and shade at once (#382).
    pub(super) fn depth_part(self) -> bool {
        self.phase == Phase::Mask && !self.depth_offset
    }

    /// Its main-pass pipeline for `masked`'s part.
    pub(super) fn lit(self, masked: Masked) -> usize {
        lit_pipeline_index(
            self.vertex,
            self.face,
            self.phase,
            self.coverage,
            masked,
            self.depth_offset,
            self.kind,
        )
    }

    /// The main-pass pipelines it draws with: the depth and shading parts of a masked draw,
    /// the shading part of an opaque one and a blended one whole.
    pub(super) fn main(self) -> impl Iterator<Item = usize> {
        let parts: &[Masked] = match self.phase {
            Phase::Blend => &[Masked::Whole],
            _ if self.depth_part() => &[Masked::Depth, Masked::Shade],
            _ => &[Masked::Shade],
        };
        parts.iter().map(move |&part| self.lit(part))
    }

    /// Its pipeline in a water reflection's mirrored view (#228): single-sampled, so
    /// alpha-to-coverage cuts out like a mask, cut out and shaded at once, the winding flipped.
    pub(super) fn reflected(self) -> usize {
        lit_pipeline_index(
            self.vertex,
            self.face ^ 1,
            self.phase,
            false,
            Masked::Whole,
            self.depth_offset,
            self.kind,
        )
    }

    /// Its shadow caster's pipeline, into a local light's map with `local`.
    pub(super) fn shadow(self, local: bool) -> usize {
        shadow_pipeline_index(self.vertex, local, self.face, self.shadow_reads_material)
    }

    /// Its ambient occlusion prepass pipeline (#232).
    pub(super) fn prepass(self) -> usize {
        super::ssao::prepass_index(
            self.vertex,
            self.face,
            self.phase == Phase::Mask,
            self.depth_offset,
        )
    }
}

pub(super) fn primitive(face: usize) -> wgpu::PrimitiveState {
    wgpu::PrimitiveState {
        front_face: if face & 1 != 0 {
            wgpu::FrontFace::Cw
        } else {
            wgpu::FrontFace::Ccw
        },
        cull_mode: (face & 2 == 0).then_some(wgpu::Face::Back),
        ..Default::default()
    }
}

fn stream(
    stride: usize,
    attributes: &'static [wgpu::VertexAttribute],
) -> Option<wgpu::VertexBufferLayout<'static>> {
    Some(wgpu::VertexBufferLayout {
        array_stride: stride as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes,
    })
}

/// Positions, normals and the surface attributes (see `world::streams`), location 8 (the second
/// UV set) over the first's bytes and location 9 (the second surface mask, #549) over the wind
/// weights'.
pub(super) fn unskinned_streams() -> [Option<wgpu::VertexBufferLayout<'static>>; 3] {
    [
        stream(12, &streams::POSITIONS[..]),
        stream(12, &streams::NORMALS[..]),
        stream(
            std::mem::size_of::<crate::world::SurfaceVertex>(),
            &streams::SURFACE[..],
        ),
    ]
}

/// A mesh with a second UV set's (#337) or second surface mask's (#549) streams:
/// [`unskinned_streams`] without the aliases of the streams it has, the skin's slot (3) for
/// `skin`, the second UV set in slot 4 and the second surface mask in slot 5.
fn extra_streams(
    skin: Option<wgpu::VertexBufferLayout<'static>>,
    uv1: bool,
    mask1: bool,
) -> Vec<Option<wgpu::VertexBufferLayout<'static>>> {
    let mut list = unskinned_streams().to_vec();
    let surface: &'static [wgpu::VertexAttribute] = match (uv1, mask1) {
        (true, true) => &streams::SURFACE_UV1_MASK1,
        (true, false) => &streams::SURFACE_UV1,
        (false, true) => &streams::SURFACE_MASK1,
        (false, false) => &streams::SURFACE,
    };
    list[2] = stream(std::mem::size_of::<crate::world::SurfaceVertex>(), surface);
    list.push(skin);
    list.push(uv1.then(|| stream(8, &streams::UV1[..])).flatten());
    if mask1 {
        list.push(stream(4, &streams::MASK1[..]));
    }
    list
}

/// Compact vertices' streams (`crate::compact`): quantized positions, the normal and colour, and
/// uv and tangent read at stride 0, in the plain streams' slots.
pub(super) fn compact_streams() -> [Option<wgpu::VertexBufferLayout<'static>>; 3] {
    [
        stream(8, &streams::COMPACT_POSITIONS[..]),
        stream(8, &streams::COMPACT_NORMALS[..]),
        stream(0, &streams::CONSTANT_SURFACE[..]),
    ]
}

/// The streams a mesh of `vertex` kind is drawn from.
pub(super) fn streams_of(vertex: VertexKind) -> Vec<Option<wgpu::VertexBufferLayout<'static>>> {
    match vertex {
        VertexKind::Plain => unskinned_streams().to_vec(),
        VertexKind::Skinned => skinned_streams(),
        VertexKind::Compact => compact_streams().to_vec(),
        VertexKind::PlainUv1 => extra_streams(None, true, false),
        VertexKind::SkinnedUv1 => extra_streams(skin_stream(), true, false),
        VertexKind::PlainMask1 => extra_streams(None, false, true),
        VertexKind::SkinnedMask1 => extra_streams(skin_stream(), false, true),
        VertexKind::PlainUv1Mask1 => extra_streams(None, true, true),
        VertexKind::SkinnedUv1Mask1 => extra_streams(skin_stream(), true, true),
    }
}

/// The unskinned streams plus the joints and weights.
pub(super) fn skinned_streams() -> Vec<Option<wgpu::VertexBufferLayout<'static>>> {
    let mut streams_list = unskinned_streams().to_vec();
    streams_list.push(skin_stream());
    streams_list
}

/// The joints and weights, after the streams read by this pass.
fn skin_stream() -> Option<wgpu::VertexBufferLayout<'static>> {
    stream(
        std::mem::size_of::<crate::world::SkinVertex>(),
        &streams::SKIN[..],
    )
}

/// Keep the opaque shadow inputs contiguous (#709). Only positions and, for a
/// skinned caster, joints and weights are read. See `bind_slab` for the matching slots.
pub(super) fn opaque_shadow_streams(
    vertex: VertexKind,
) -> Vec<Option<wgpu::VertexBufferLayout<'static>>> {
    let mut streams = streams_of(vertex.without_uv1());
    streams.drain(1..3);
    streams
}

/// Reverse Z everywhere: nearer is larger.
pub(super) fn depth(write: bool) -> wgpu::DepthStencilState {
    wgpu::DepthStencilState {
        format: DEPTH_FORMAT,
        depth_write_enabled: Some(write),
        depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
        stencil: wgpu::StencilState::default(),
        bias: wgpu::DepthBiasState::default(),
    }
}
/// The main pass's pipelines over `layout` and `shader`, indexed by [`lit_pipeline_index`]: the
/// reference path's (three bind groups) or `LightAssignment::Clustered`'s (a fourth for its
/// cluster tables), with `samples` per pixel (the main pass's, `Viewport::set_msaa`; 1 for the
/// water reflections, #228) and, with `motion`, motion vectors from the opaque part's draws
/// (#356). Each compiles on first use (#245).
pub(super) fn lit_pipelines(
    device: &wgpu::Device,
    cache: Option<&wgpu::PipelineCache>,
    layout: &wgpu::PipelineLayout,
    shader: &LazyModule,
    samples: u32,
    motion: bool,
) -> LitPipelines {
    LitPipelines::new(
        BiasKey::NONE,
        LazyPipelines::new(
            device,
            cache,
            shader,
            Family::Lit {
                layout: layout.clone(),
                samples,
                motion,
                bias: BiasKey::NONE,
            },
        ),
    )
}

/// The lit pipelines without a depth bias and, created on first use, those with each one drawn
/// with (#598): the same family over the same module per bias, in a list that only grows, so a
/// frame borrows from it while another thread's warm-up adds to it.
pub(super) struct LitPipelines {
    bias: BiasKey,
    family: LazyPipelines,
    next: OnceLock<Box<LitPipelines>>,
}

impl LitPipelines {
    fn new(bias: BiasKey, family: LazyPipelines) -> Self {
        Self {
            bias,
            family,
            next: OnceLock::new(),
        }
    }

    /// The pipelines with `bias`, indexed by [`lit_pipeline_index`].
    pub(super) fn family(&self, bias: BiasKey) -> &LazyPipelines {
        let mut at = self;
        while at.bias != bias {
            at = at
                .next
                .get_or_init(|| Box::new(Self::new(bias, self.family.with_depth_bias(bias))));
        }
        &at.family
    }

    /// The families created so far.
    pub(super) fn families(&self) -> impl Iterator<Item = &LazyPipelines> {
        std::iter::successors(Some(self), |p| p.next.get().map(|n| &**n)).map(|p| &p.family)
    }
}

/// The main pass's lit and water pipelines over one light assignment's module (the reference
/// loop's or the clustered one's), per [`MainTargets`] (#356): a set's pipeline families are
/// created by the first viewport that renders into its targets, and its variants compile on
/// first use as ever, its module with the first of them.
pub(super) struct MainPipelines {
    /// The light assignment's lit source (`lit.wgsl` or its clustered variant).
    lit: Arc<str>,
    label: &'static str,
    /// The renderer's pipeline cache (#391).
    cache: Option<wgpu::PipelineCache>,
    lit_layout: wgpu::PipelineLayout,
    /// The water part's layouts over the multisampled and the single-sampled scene depth.
    water_layouts: [wgpu::PipelineLayout; 2],
    sets: PerTargets<MainSet>,
}

/// One [`MainTargets`]' lit and water pipelines.
pub(super) struct MainSet {
    pub(super) lit: LitPipelines,
    pub(super) water: LazyPipelines,
}

impl MainPipelines {
    /// `default_shader`, where another family has it already, is the module of
    /// [`MainTargets::DEFAULT`]'s set, [`lit_source`] of `lit`: that set is created now, the
    /// others (and it, without one) on first use.
    pub(super) fn new(
        device: &wgpu::Device,
        cache: Option<&wgpu::PipelineCache>,
        lit: String,
        label: &'static str,
        lit_layout: wgpu::PipelineLayout,
        water_layouts: [wgpu::PipelineLayout; 2],
        default_shader: Option<&LazyModule>,
    ) -> Self {
        let pipelines = Self {
            lit: lit.into(),
            label,
            cache: cache.cloned(),
            lit_layout,
            water_layouts,
            sets: Default::default(),
        };
        if let Some(shader) = default_shader {
            pipelines.sets.get(MainTargets::DEFAULT, || {
                pipelines.new_set(device, shader, MainTargets::DEFAULT)
            });
        }
        pipelines
    }

    fn new_set(&self, device: &wgpu::Device, shader: &LazyModule, targets: MainTargets) -> MainSet {
        MainSet {
            lit: lit_pipelines(
                device,
                self.cache.as_ref(),
                &self.lit_layout,
                shader,
                targets.samples,
                targets.motion,
            ),
            water: water_pipelines(
                device,
                self.cache.as_ref(),
                &self.water_layouts[usize::from(!targets.multisampled())],
                shader,
                targets.samples,
            ),
        }
    }

    /// The set for `targets`, created now if this is its first use.
    pub(super) fn set(&self, device: &wgpu::Device, targets: MainTargets) -> &MainSet {
        self.sets.get(targets, || {
            let lit = self.lit.clone();
            let shader = LazyModule::new(self.label, move || main_source(&lit, targets));
            self.new_set(device, &shader, targets)
        })
    }

    /// The sets created so far.
    pub(super) fn sets(&self) -> impl Iterator<Item = &MainSet> {
        self.sets.built()
    }
}

/// The main pass's module for `targets`: [`lit_source`] of `lit` with motion vectors (#356) and
/// the scene depth read single-sampled where they say.
pub(super) fn main_source(lit: &str, targets: MainTargets) -> String {
    let mut source = lit_source(lit);
    if targets.motion {
        source = super::taa::motion_source(&source);
    }
    super::msaa::source_for(&source, targets.samples)
}

/// The ambient occlusion prepass's pipelines (#232), indexed by `ssao::prepass_index`: the lit
/// vertex stages, single-sampled, writing depth and the world normal (Bevy's depth and normal
/// prepass). Group 1 is `empty_layout`: the prepass reads no lighting. Each compiles on first
/// use (#245).
pub(super) fn prepass_pipelines(
    renderer: &Renderer,
    empty_layout: &wgpu::BindGroupLayout,
) -> LazyPipelines {
    let device = &renderer.device;
    let shader = LazyModule::new("ssao prepass", || {
        lit_source(include_str!("../shaders/lit.wgsl"))
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("ssao prepass"),
        bind_group_layouts: &[
            Some(&renderer.frame_layout),
            Some(empty_layout),
            Some(&renderer.material_layout),
        ],
        immediate_size: 0,
    });
    LazyPipelines::new(
        device,
        renderer.pipeline_cache(),
        &shader,
        Family::Prepass { layout },
    )
}

/// The main pass's module: `lit` (`lit.wgsl`, or its clustered variant) followed by the water
/// surface's entry point (`water.wgsl`) and the grass blades' (`grass.wgsl`, #298), which shade
/// with its functions. Lit pipelines never touch the water's or the grass's bindings, so their
/// layouts need not have them.
pub(super) fn lit_source(lit: &str) -> String {
    let water = include_str!("../shaders/water.wgsl");
    let grass = include_str!("../shaders/grass.wgsl");
    let volume = WATER_VOLUME_SOURCE;
    let mut out = String::with_capacity(lit.len() + water.len() + grass.len() + volume.len() + 3);
    out.push_str(lit);
    out.push('\n');
    out.push_str(water);
    out.push('\n');
    out.push_str(grass);
    out.push('\n');
    out.push_str(volume);
    out
}

/// The water volume's helpers (#230), which every module with `lit.wgsl` or `particles.wgsl`
/// appends once.
pub(crate) const WATER_VOLUME_SOURCE: &str = include_str!("../shaders/water_volume.wgsl");

/// The water part's pipelines over `layout` (the lit layout with the water lighting group as
/// group 1) and `shader` ([`lit_source`]), indexed by face variant, with `samples` per pixel:
/// depth tested but not written, writing the surface's whole colour (it reads what is behind
/// it itself). Each compiles on first use (#245).
pub(super) fn water_pipelines(
    device: &wgpu::Device,
    cache: Option<&wgpu::PipelineCache>,
    layout: &wgpu::PipelineLayout,
    shader: &LazyModule,
    samples: u32,
) -> LazyPipelines {
    LazyPipelines::new(
        device,
        cache,
        shader,
        Family::Water {
            layout: layout.clone(),
            samples,
        },
    )
}

/// The underwater part's fullscreen draws (#230, `water.wgsl`), in order: with dual-source
/// blending one draw per MSAA sample (the frame times the water's transmittance plus its
/// in-scattered light); without it the transmittance per sample, then the in-scattered light per
/// pixel.
pub(super) struct UnderwaterPipelines {
    pub(super) draws: Vec<wgpu::RenderPipeline>,
}

impl UnderwaterPipelines {
    /// Over the frame and water lighting groups (the water part's layout without a material),
    /// on the reference path's module: the draws loop over no local lights, so clustered
    /// viewports use them too. With `samples` per pixel (#356): single-sampled, one draw.
    fn new(renderer: &Renderer, samples: u32) -> Self {
        let device = &renderer.device;
        let cache = renderer.pipeline_cache();
        let dual = device
            .features()
            .contains(wgpu::Features::DUAL_SOURCE_BLENDING);
        let mut source = lit_source(include_str!("../shaders/lit.wgsl"));
        if dual {
            source = format!(
                "enable dual_source_blending;\n{source}\n{}",
                include_str!("../shaders/underwater_dual.wgsl")
            );
        }
        let source = super::msaa::source_for(&source, samples);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("underwater"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("underwater"),
            bind_group_layouts: &[
                Some(&renderer.frame_layout),
                Some(renderer.water_lighting_layout(samples)),
            ],
            immediate_size: 0,
        });
        let pipeline = |entry_point: &str, src_factor, dst_factor| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("underwater"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("underwater_vs"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                // The depth is attached read-only, so the draws read it as a texture.
                depth_stencil: Some(wgpu::DepthStencilState {
                    depth_compare: Some(wgpu::CompareFunction::Always),
                    ..depth(false)
                }),
                multisample: wgpu::MultisampleState {
                    count: samples,
                    ..Default::default()
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(entry_point),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: Some(wgpu::BlendState {
                            color: wgpu::BlendComponent {
                                src_factor,
                                dst_factor,
                                operation: wgpu::BlendOperation::Add,
                            },
                            // The frame's alpha stays.
                            alpha: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::Zero,
                                dst_factor: wgpu::BlendFactor::One,
                                operation: wgpu::BlendOperation::Add,
                            },
                        }),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache,
            })
        };
        use wgpu::BlendFactor::{One, Src, Src1, Zero};
        let draws = if dual {
            vec![pipeline("underwater_dual_fs", One, Src1)]
        } else {
            vec![
                pipeline("underwater_transmit_fs", Zero, Src),
                pipeline("underwater_scatter_fs", One, One),
            ]
        };
        Self { draws }
    }
}

impl Renderer {
    /// The underwater part's pipelines for a main pass of `samples` per pixel, compiled by the
    /// first frame that looks from inside a water volume.
    pub(super) fn underwater_pipelines(&self, samples: u32) -> &UnderwaterPipelines {
        self.underwater_pipelines[usize::from(samples == 1)]
            .get_or_init(|| UnderwaterPipelines::new(self, samples))
    }

    /// The lit and water pipelines `viewport` draws its main pass with: its light assignment's,
    /// for its targets (#356).
    pub(super) fn main_set<'a>(&'a self, viewport: &'a super::Viewport) -> &'a MainSet {
        viewport
            .clustered
            .as_ref()
            .map_or(&self.main, |c| &*c.main)
            .set(&self.device, viewport.main_targets())
    }

    /// The water part's lighting layout over a main pass of `samples` per pixel.
    pub(super) fn water_lighting_layout(&self, samples: u32) -> &wgpu::BindGroupLayout {
        &self.water_lighting_layouts[usize::from(samples == 1)]
    }
}

/// Group 1 of the water part: the lighting group's `entries` plus the scene depth (binding 11,
/// `multisampled` like the main pass), the resolved scene colour (12) and the water reflections
/// (14, 15; #228).
pub(super) fn water_lighting_entries(
    entries: &[wgpu::BindGroupLayoutEntry],
    multisampled: bool,
) -> Vec<wgpu::BindGroupLayoutEntry> {
    let mut out = entries.to_vec();
    out.extend([
        wgpu::BindGroupLayoutEntry {
            binding: 11,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Depth,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 12,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        },
        // The water reflections (#228): one layer per plane, and their linear sampler.
        wgpu::BindGroupLayoutEntry {
            binding: 14,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2Array,
                multisampled: false,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 15,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        },
    ]);
    out
}

/// The tone-mapping pipeline: the shader's `METHOD` constant, plus 3 for a scene rendered below
/// the output's size (#203).
pub(super) fn tonemap_index(t: Tonemapping, scaled: bool) -> usize {
    3 * usize::from(scaled)
        + match t {
            Tonemapping::AcesFitted => 0,
            Tonemapping::TonyMcMapface => 1,
            Tonemapping::AgX => 2,
        }
}

impl Renderer {
    /// Creates the pipelines on the consumer's device for frames written to `color_format` (tone
    /// mapped; an sRGB format encodes the output) and uploads the tone-mapping LUTs. Unclipped
    /// sun shadow depth uses `DEPTH_CLIP_CONTROL` where the device has it enabled; the sky
    /// blends with `DUAL_SOURCE_BLENDING` where enabled (as Bevy does) and needs
    /// `FLOAT32_FILTERABLE`.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        color_format: wgpu::TextureFormat,
    ) -> Self {
        Self::with_pipeline_cache(device, queue, color_format, None)
    }

    /// [`Renderer::new`] passing `pipeline_cache` to every render and compute pipeline it
    /// creates, now and later, on the frame, in [`Renderer::warm_up`] and on the pipeline
    /// workers (#391): from [`create_pipeline_cache`](super::create_pipeline_cache), `None` where
    /// the device has no `Features::PIPELINE_CACHE` (then exactly [`Renderer::new`]).
    pub fn with_pipeline_cache(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        color_format: wgpu::TextureFormat,
        pipeline_cache: Option<wgpu::PipelineCache>,
    ) -> Self {
        let cache = pipeline_cache.as_ref();
        // The shadows' and the reference light loop's.
        let shader = LazyModule::new("lit", || lit_source(include_str!("../shaders/lit.wgsl")));
        let frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("frame"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // Every skinned instance's joint palette (Bevy `joint_matrices`).
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // The mist grid (#301): the fog reads the mist volumes' optical depth from it,
                // per fragment, and per vertex where a draw is lit per vertex (grass, #298),
                // filtered.
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                // The frame before's instance rows, which motion vectors reproject (#356,
                // `motion.wgsl`).
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let cube = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::Cube,
                multisampled: false,
            },
            count: None,
        };
        // Main pass: lights, shadow maps and the environment map. The vertex stage reads them too:
        // grass blades (#298) are lit per vertex.
        let lighting_entries = [
            cube(3),
            cube(4),
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 7,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::CubeArray,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 8,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                // The blocker search's depth sampler: linear natively (Bevy's). WebGPU rejects a
                // filtering sampler on a depth texture, so the browser point-samples it.
                ty: wgpu::BindingType::Sampler(if cfg!(target_arch = "wasm32") {
                    wgpu::SamplerBindingType::NonFiltering
                } else {
                    wgpu::SamplerBindingType::Filtering
                }),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            // The sun's shadow maps are read in the vertex stage too: grass blades (#298) take
            // their sun shadow per vertex.
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 9,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 10,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            // The screen-space ambient occlusion (#232), loaded per pixel; a 1×1 texture the
            // shader never reads while it is off.
            wgpu::BindGroupLayoutEntry {
                binding: 13,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            // The irradiance volumes' voxels (#669). A storage buffer, not Bevy's 3D texture: the
            // lit fragment stage's 16 sampled textures are in use. Not in the vertex stage: the
            // grass's 8 storage buffers are too.
            wgpu::BindGroupLayoutEntry {
                binding: 16,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ];
        let lighting_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lighting"),
            entries: &lighting_entries,
        });
        // The water part's group 1: the same plus the scene depth and colour behind the surface,
        // over a multisampled and a single-sampled main pass (#356).
        let water_lighting_layouts = [true, false].map(|multisampled| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("water lighting"),
                entries: &water_lighting_entries(&lighting_entries, multisampled),
            })
        });
        // A material: its uniform, then eight texture/sampler pairs (base colour, emissive,
        // metallic-roughness, occlusion, normal map, wear mask, detail normal and surface mask,
        // #314). The vertex stage reads the uniform for the wind (#273). Water materials hold
        // the first six only (`water_material_layout`).
        let mut material_entries = vec![wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }];
        // The emissive's and the depth map's slots are 2D arrays: a layered surface's library
        // (#549, `world::ARRAY_SLOTS`), a plain texture as one layer.
        for i in 0..crate::world::MATERIAL_TEXTURES as u32 {
            material_entries.push(wgpu::BindGroupLayoutEntry {
                binding: 1 + 2 * i,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: if crate::world::ARRAY_SLOTS.contains(&(i as usize)) {
                        wgpu::TextureViewDimension::D2Array
                    } else {
                        wgpu::TextureViewDimension::D2
                    },
                    multisampled: false,
                },
                count: None,
            });
            material_entries.push(wgpu::BindGroupLayoutEntry {
                binding: 2 + 2 * i,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            });
        }
        let material_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("material"),
            entries: &material_entries,
        });
        let water_material_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("water material"),
                entries: &material_entries[..1 + 2 * crate::world::WATER_MATERIAL_TEXTURES],
            });
        // A shadow pass picks its view's matrix through a dynamic offset.
        // Impostors (#388) find their viewer from it in the fragment stage too.
        let shadow_view_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("shadow view"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(64),
                    },
                    count: None,
                }],
            });
        let shadow_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("shadow"),
                bind_group_layouts: &[
                    Some(&frame_layout),
                    Some(&shadow_view_layout),
                    Some(&material_layout),
                ],
                immediate_size: 0,
            });
        // An opaque caster's shadow reads only its positions (and joints and weights): no material
        // group, normal stream or surface stream (#174).
        let opaque_shadow_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("opaque shadow"),
            bind_group_layouts: &[Some(&frame_layout), Some(&shadow_view_layout)],
            immediate_size: 0,
        });
        // Unclipped depth like Bevy's directional shadow views: natively where the device has
        // `DEPTH_CLIP_CONTROL`, else clamped in a fragment shader (see `lit.wgsl`).
        let shadow_pipelines = LazyPipelines::new(
            device,
            cache,
            &shader,
            Family::Shadow {
                masked: shadow_pipeline_layout,
                opaque: opaque_shadow_layout,
                unclipped_depth: device
                    .features()
                    .contains(wgpu::Features::DEPTH_CLIP_CONTROL),
            },
        );

        let lit_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("lit"),
            bind_group_layouts: &[
                Some(&frame_layout),
                Some(&lighting_layout),
                Some(&material_layout),
            ],
            immediate_size: 0,
        });
        let water_pipeline_layouts = water_lighting_layouts.each_ref().map(|lighting| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("water"),
                bind_group_layouts: &[
                    Some(&frame_layout),
                    Some(lighting),
                    Some(&water_material_layout),
                ],
                immediate_size: 0,
            })
        });
        let main = MainPipelines::new(
            device,
            cache,
            include_str!("../shaders/lit.wgsl").to_owned(),
            "lit",
            lit_pipeline_layout,
            water_pipeline_layouts,
            Some(&shader),
        );

        let tonemap_shader = LazyModule::new("tonemap", || include_str!("../shaders/tonemap.wgsl"));
        let tonemap_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tonemap"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                // The viewport's colour grading (#275).
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let tonemap_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("tonemap"),
                bind_group_layouts: &[Some(&tonemap_layout)],
                immediate_size: 0,
            });
        // Per operator, at the output's size and then scaled (`tonemap_index`), each compiled
        // on first use (#245).
        let tonemap_pipelines = LazyPipelines::new(
            device,
            cache,
            &tonemap_shader,
            Family::Tonemap {
                layout: tonemap_pipeline_layout,
            },
        );
        let blit_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("blit"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let blit_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("blit"),
            layout: Some(
                &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("blit"),
                    bind_group_layouts: &[Some(&blit_layout)],
                    immediate_size: 0,
                }),
            ),
            vertex: wgpu::VertexState {
                module: tonemap_shader.get(device),
                entry_point: Some("tonemap_vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: tonemap_shader.get(device),
                entry_point: Some("blit_fs"),
                compilation_options: Default::default(),
                targets: &[Some(color_format.into())],
            }),
            multiview_mask: None,
            cache,
        });
        // The particle pass's texture layout doubles as the overlay image's: the world builds one
        // bind group per texture for both.
        let particles = ParticlePipelines::new(device, cache, &frame_layout, &lighting_layout);
        let overlay_shader =
            device.create_shader_module(wgpu::include_wgsl!("../shaders/overlay.wgsl"));
        let overlay_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("overlay"),
            layout: Some(
                &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("overlay"),
                    bind_group_layouts: &[Some(&particles.texture_layout)],
                    immediate_size: 0,
                }),
            ),
            vertex: wgpu::VertexState {
                module: &overlay_shader,
                entry_point: Some("overlay_vs"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<OverlayInstance>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &wgpu::vertex_attr_array![
                        0 => Float32x4, 1 => Float32x4, 2 => Float32x3, 3 => Float32x4
                    ],
                })],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &overlay_shader,
                entry_point: Some("overlay_fs"),
                compilation_options: Default::default(),
                // Bevy UI's blending: straight alpha, source-over.
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache,
        });
        // Bevy's tone-mapping LUT sampler: trilinear, clamped.
        let lut_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("tonemapping lut"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        // Hardware 2×2 PCF; the Gaussian filter combines 9 of these taps.
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("sun shadow"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::GreaterEqual),
            ..Default::default()
        });
        let shadow_blocker_filter = if cfg!(target_arch = "wasm32") {
            wgpu::FilterMode::Nearest
        } else {
            wgpu::FilterMode::Linear
        };
        let shadow_linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow linear"),
            mag_filter: shadow_blocker_filter,
            min_filter: shadow_blocker_filter,
            ..Default::default()
        });

        // Bevy `ImageSamplerDescriptor::linear()`.
        let environment_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("environment map"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let (no_environment, _) = upload_cube(
            device,
            queue,
            &Cubemap {
                size: 1,
                format: wgpu::TextureFormat::Rgba16Float,
                levels: vec![vec![0; 6 * 8]],
            },
        );

        Self {
            device: device.clone(),
            queue: queue.clone(),
            frame_layout,
            shadow_view_layout,
            lighting_layout,
            water_lighting_layouts,
            material_layout,
            water_material_layout,
            tonemap_layout,
            blit_layout,
            blit_pipeline,
            overlay_pipeline,
            shadow_pipelines,
            main,
            tonemap_pipelines,
            shadow_sampler,
            shadow_linear_sampler,
            environment_sampler,
            no_environment,
            tony_mc_mapface_lut: load_lut(device, queue, TONY_MC_MAPFACE_LUT),
            agx_lut: load_lut(device, queue, AGX_LUT),
            lut_sampler,
            sky: std::sync::OnceLock::new(),
            atmosphere_lut_sampler: SkyPipelines::lut_sampler(device),
            particles,
            sim: SimPipelines::new(device, cache),
            clustered_pipelines: std::sync::OnceLock::new(),
            bloom_pipelines: std::sync::OnceLock::new(),
            ssao_format: std::sync::OnceLock::new(),
            ssao_pipelines: std::sync::OnceLock::new(),
            underwater_pipelines: Default::default(),
            shafts_pipelines: Default::default(),
            grass_pipelines: std::sync::OnceLock::new(),
            scatter_pipelines: std::sync::OnceLock::new(),
            mist_grid_pipeline: std::sync::OnceLock::new(),
            no_mist_grid: device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("no mist grid"),
                    size: wgpu::Extent3d::default(),
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: super::mist_grid::FORMAT,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default()),
            mist_grid_sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("mist grid"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                ..Default::default()
            }),
            async_pipelines: Default::default(),
            pipeline_cache,
            taa_pipelines: Default::default(),
            no_previous: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("no previous frame"),
                size: 64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }),
            no_irradiance: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("no irradiance volumes"),
                size: 4,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }),
            no_drawn_tilts: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("no drawn tilts"),
                size: 64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }),
            no_ambient_occlusion: device
                .create_texture_with_data(
                    queue,
                    &wgpu::TextureDescriptor {
                        label: Some("no ambient occlusion"),
                        size: wgpu::Extent3d::default(),
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: wgpu::TextureFormat::R32Float,
                        usage: wgpu::TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                    },
                    wgpu::util::TextureDataOrder::LayerMajor,
                    &1f32.to_le_bytes(),
                )
                .create_view(&Default::default()),
            no_transmittance: device
                .create_texture_with_data(
                    queue,
                    &wgpu::TextureDescriptor {
                        label: Some("no transmittance"),
                        size: wgpu::Extent3d::default(),
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: wgpu::TextureFormat::Rgba16Float,
                        usage: wgpu::TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                    },
                    wgpu::util::TextureDataOrder::LayerMajor,
                    &[0; 8],
                )
                .create_view(&Default::default()),
            no_reflection: device
                .create_texture_with_data(
                    queue,
                    &wgpu::TextureDescriptor {
                        label: Some("no water reflection"),
                        size: wgpu::Extent3d::default(),
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: wgpu::TextureFormat::Rgba16Float,
                        usage: wgpu::TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                    },
                    wgpu::util::TextureDataOrder::LayerMajor,
                    &[0; 8],
                )
                .create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2Array),
                    ..Default::default()
                }),
            reflection_pipelines: std::sync::OnceLock::new(),
        }
    }
}

#[test]
fn opaque_shadow_streams_pack_skin_immediately_after_positions() {
    for kind in VertexKind::ALL {
        let shadow = opaque_shadow_streams(kind);
        let full = streams_of(kind);
        assert_eq!(shadow.len(), 1 + usize::from(kind.skinned()), "{kind:?}");
        assert_eq!(shadow[0], full[0]);
        if kind.skinned() {
            assert_eq!(shadow[1], skin_stream());
        }
    }
}
