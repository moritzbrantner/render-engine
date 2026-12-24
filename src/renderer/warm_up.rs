//! Pipeline variants compiled on first use, the warm-up that compiles them ahead (#245), and
//! their background compiles (#322, #335).
//!
//! Each family of main-pass, water, shadow, prepass, tone-mapping, grass-blade and temporal
//! anti-aliasing pipelines is a [`LazyPipelines`]; the particle pass's, the sky's, bloom's and the
//! compute passes' (`compute_passes`) are a [`Lazy`] of their own (the underwater part compiles
//! whole): creating it compiles nothing, and a variant compiles when a frame
//! first draws with it or when the consumer names it in a [`Warmup`]. A game that never draws a
//! skinned, double-sided or water variant never compiles one, and a cold driver shader cache
//! costs only what the scene uses. With [`Renderer::set_async_pipelines`] a frame does not wait
//! for a variant: it starts compiling it and leaves out the draws that need it until it is ready.

use super::{
    HDR_FORMAT, LazyModule, MainTargets, ParticleWarmup, Renderer, Viewport,
    pipelines::{
        BiasKey, DEPTH_PHASES, DrawVariant, FACE_VARIANTS, LIT_LEN, LitKind, MaterialVariant,
        face_variant, lit_pipeline_parts, lit_with_everything, lit_without_its_feature,
        tonemap_index,
    },
    viewport::Phase,
};
use crate::{material::StandardMaterial, mesh_pool::VertexKind, world::World};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, OnceLock};

/// The pipeline variants [`Renderer::warm_up`] compiles before their first draw. Rigid,
/// single-sided, opaque draws, the sun's shadows and the viewport's tone mapping are always
/// included; each flag adds the variants of one kind of draw, crossed with the others.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Warmup {
    /// Skinned meshes (`MeshData::joints`).
    pub skinned: bool,
    /// Meshes in compact vertices (`World::add_compact_mesh`, #165).
    pub compact: bool,
    /// Meshes with a second UV set (`MeshData::uvs_1`, #337), skinned ones too with `skinned`.
    pub uv1: bool,
    /// Meshes with a second surface mask (`MeshData::surface_mask_1`, #549), crossed with
    /// `skinned` and `uv1`.
    pub surface_mask_1: bool,
    /// Instances with a mirroring transform (a negative determinant).
    pub mirrored: bool,
    /// Double-sided materials.
    pub double_sided: bool,
    /// Alpha-masked materials (`AlphaMode::Mask`), and opaque instances that fade
    /// (`Appearance::fade` below 1, #277): they draw with the masked variants.
    pub masked: bool,
    /// Blended materials (`AlphaMode::Blend`).
    pub blended: bool,
    /// Water materials (`World::add_water_material`), and the water reflections' pipelines
    /// where the viewport has them on.
    pub water: bool,
    /// The camera inside a water volume (`Viewport::set_water_volume`).
    pub underwater: bool,
    /// Spot and point light shadows as well as the sun's.
    pub local_shadows: bool,
    /// Particle variants at the viewport's sample count.
    pub particles: ParticleWarmup,
    /// A `Scene::sky`: the atmosphere's LUT, environment and sky passes.
    pub sky: bool,
    /// Materials moving in the wind (`StandardMaterial::wind`, #273): an opaque one's shadows
    /// read its material, as a masked caster's do.
    pub wind: bool,
    /// Alpha-to-coverage materials (`AlphaMode::AlphaToCoverage`, #276); their shadows and
    /// prepass are `masked`'s.
    pub alpha_to_coverage: bool,
    /// Procedural grass (`World::add_grass_tile`, #298): its placement and its near and far
    /// blade draws.
    pub grass: bool,
    /// Small meshes scattered through the grass (`World::set_grass_scatter`, #368): their
    /// placement. Its plants draw with their materials' variants, `masked`.
    pub grass_scatter: bool,
    /// Materials with a pixel depth offset (`StandardMaterial::parallax_depth_offset` with a
    /// depth map, #382): their opaque, masked and alpha-to-coverage draws (as `masked` and
    /// `alpha_to_coverage` say) in the main pass, the SSAO prepass and the water reflections.
    pub depth_offset: bool,
    /// The materials [`Warmup::material`] and [`Warmup::of`] were given. Their own draws compile
    /// first, with only the features they use; the variants the flags cross into besides compile
    /// with every feature, so they draw whatever material turns up. Only these name depth biases
    /// (`StandardMaterial::depth_bias`, #598): a biased material nobody named compiles on its
    /// first draw.
    pub named: NamedMaterials,
}

/// Which kinds of material a [`Warmup`] was given one of ([`Warmup::named`]): each once, in the
/// same order whatever order they were given in.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NamedMaterials(Vec<MaterialVariant>);

impl NamedMaterials {
    /// None.
    pub const NONE: Self = Self(Vec::new());

    fn insert(&mut self, m: MaterialVariant) {
        let key = |m: &MaterialVariant| {
            let flags = [m.double_sided, m.wind, m.depth_offset, m.coverage];
            (m.kind as usize, flags, m.phase, m.bias)
        };
        if let Err(at) = self.0.binary_search_by_key(&key(&m), key) {
            self.0.insert(at, m);
        }
    }

    fn iter(&self) -> impl Iterator<Item = MaterialVariant> {
        self.0.iter().copied()
    }
}

impl Warmup {
    /// Every variant: what `Renderer::new` and `Viewport::new` compiled before #245.
    pub const ALL: Self = Self {
        skinned: true,
        compact: true,
        uv1: true,
        surface_mask_1: true,
        mirrored: true,
        double_sided: true,
        masked: true,
        blended: true,
        water: true,
        underwater: true,
        local_shadows: true,
        particles: ParticleWarmup::ALL,
        sky: true,
        wind: true,
        alpha_to_coverage: true,
        grass: true,
        grass_scatter: true,
        depth_offset: true,
        named: NamedMaterials::NONE,
    };

    /// The variants `world`'s meshes, materials, emitters, grass and retained instances can
    /// draw with: skinned, compact and second-UV meshes, mirrored and fading retained instances,
    /// double-sided, masked, blended, alpha-to-coverage, wind and water materials, particles and
    /// grass ([`Warmup::material`] for each material). Listed instances, the sky, the camera
    /// underwater and local shadows are the scene's: set `mirrored` (a listed instance that
    /// mirrors), `masked` (one that fades), `sky`, `underwater` and `local_shadows` on top where
    /// the game draws them.
    pub fn of(world: &World) -> Self {
        let (skinned, mirrored, fading) = world.skinned_mirrored_and_fading();
        let mut warmup = Self {
            skinned,
            compact: world.has_compact(),
            uv1: world.has_uv1(),
            surface_mask_1: world.has_mask1(),
            mirrored,
            masked: fading,
            grass: !world.grass().is_empty(),
            grass_scatter: !world.grass().scatter.is_empty(),
            ..Self::default()
        };
        for (_, emitter) in world.emitter_ids() {
            warmup.particles = warmup.particles.with(&emitter.desc);
        }
        for gpu in world.materials() {
            // A water material draws, and casts, with the water's own pipelines.
            if gpu.water {
                warmup.water = true;
                warmup.blended = true;
                warmup.double_sided |= gpu.material.double_sided;
            } else {
                warmup = warmup.material(&gpu.material);
            }
        }
        warmup
    }

    /// Adds the variants `material` draws with, for a material the game will add or switch to
    /// later (a kit still loading, detail maps arriving mid-flight, #322): its alpha mode,
    /// double-sidedness, wind and pixel depth offset (#382), and whether it is layered, foliage
    /// (translucency, crown volume, card fade), sampled without repetition, none of these or
    /// something else (wear, parallax, impostors, mixtures): each is drawn with pipelines that
    /// compile only its own features. Its other features (detail normal, moss, wetness, baked
    /// occlusion, …) are branches of every lit shader on its uniforms. Water materials are
    /// [`Warmup::water`].
    #[must_use]
    pub fn material(self, material: &StandardMaterial) -> Self {
        self.material_variant(MaterialVariant::of(
            material,
            material
                .features()
                .map_or_else(|_| Default::default(), |r| r.active),
        ))
    }

    /// Adds the variants of an opaque material with a layered surface (#393), for one whose layer
    /// library is still loading: a [`LayeredSurface`](crate::layered::LayeredSurface) names its
    /// textures, so the material itself cannot be declared before them.
    #[must_use]
    pub fn layered(self) -> Self {
        let opaque = MaterialVariant::of(&StandardMaterial::default(), Default::default());
        self.material_variant(MaterialVariant {
            kind: LitKind::Layered,
            ..opaque
        })
    }

    /// Adds the variants a material of `variant` draws with.
    #[must_use]
    pub(super) fn material_variant(mut self, variant: MaterialVariant) -> Self {
        self.double_sided |= variant.double_sided;
        self.wind |= variant.wind;
        self.depth_offset |= variant.depth_offset;
        self.masked |= variant.phase == Phase::Mask;
        self.blended |= variant.phase == Phase::Blend;
        self.alpha_to_coverage |= variant.coverage;
        self.named.insert(variant);
        self
    }

    /// [`Warmup::material`] for each of `materials`: the feature combinations a game declares
    /// up front, such as every material of its kits.
    #[must_use]
    pub fn materials<'a>(self, materials: impl IntoIterator<Item = &'a StandardMaterial>) -> Self {
        materials.into_iter().fold(self, Self::material)
    }

    /// The vertex kinds it names.
    fn kinds(&self) -> impl Iterator<Item = VertexKind> + '_ {
        VertexKind::ALL.into_iter().filter(|k| {
            if *k == VertexKind::Compact {
                return self.compact;
            }
            (self.skinned || !k.skinned())
                && (self.uv1 || !k.uv1())
                && (self.surface_mask_1 || !k.mask1())
        })
    }

    /// The face variants it names.
    fn faces(&self) -> impl Iterator<Item = usize> + '_ {
        (0..FACE_VARIANTS)
            .filter(|f| (self.mirrored || f & 1 == 0) && (self.double_sided || f & 2 == 0))
    }

    /// The material variants it names, crossed with each other: opaque always, masked,
    /// alpha-to-coverage and blended draws as flagged, each with and without a pixel depth
    /// offset (#382, never blended) and wind (#273).
    fn material_variants(&self) -> Vec<MaterialVariant> {
        let mut list = Vec::new();
        for depth_offset in [false, self.depth_offset] {
            for wind in [false, self.wind] {
                let opaque = MaterialVariant {
                    phase: Phase::Opaque,
                    coverage: false,
                    depth_offset,
                    wind,
                    double_sided: false,
                    kind: LitKind::Everything,
                    bias: BiasKey::NONE,
                };
                list.push(opaque);
                let mask = MaterialVariant {
                    phase: Phase::Mask,
                    ..opaque
                };
                if self.masked {
                    list.push(mask);
                }
                if self.alpha_to_coverage {
                    list.push(MaterialVariant {
                        coverage: true,
                        ..mask
                    });
                }
                if self.blended && !depth_offset {
                    list.push(MaterialVariant {
                        phase: Phase::Blend,
                        ..opaque
                    });
                }
            }
        }
        list
    }

    /// The draw variants it names (#400), each once: the named materials' own, then its vertex
    /// kinds, faces and material variants crossed, with every feature compiled in, but for those
    /// a named material's own stand for. `Renderer::warm_up` compiles each one's pipelines in
    /// every pass that draws it, through the [`DrawVariant`] methods `encode` picks them with.
    ///
    /// With `asynchronous` compiles and materials named, the crossed ones are plain instead, in
    /// about half the time: they stand in for whatever material turns up while its own compile
    /// ([`Lazy::ready`]).
    pub(super) fn draw_variants(&self, asynchronous: bool) -> Vec<DrawVariant> {
        let mut materials = self.material_variants();
        // Only a named material has a depth bias (#598), whose own draws are the likely ones: what
        // is left is an opaque one's fading instances.
        if self.masked {
            let biased = |m: &MaterialVariant| m.phase == Phase::Opaque && m.bias != BiasKey::NONE;
            materials.extend(self.named.iter().filter(biased).map(|m| MaterialVariant {
                phase: Phase::Mask,
                kind: LitKind::Everything,
                ..m
            }));
        }
        let mut list = self.likely_variants();
        let everything = |v: DrawVariant| DrawVariant {
            kind: LitKind::Everything,
            ..v
        };
        let mut seen: std::collections::HashSet<_> = list.iter().copied().collect();
        // A fading instance (#277) draws an opaque material masked, with every feature.
        let fades = |v: &DrawVariant| {
            v.phase == Phase::Mask
                && !v.coverage
                && self.named.iter().any(|m| {
                    m.phase == Phase::Opaque
                        && m.depth_offset == v.depth_offset
                        && m.bias == v.bias
                        && m.double_sided == (v.face & 2 != 0)
                })
        };
        for v in list.clone() {
            if !fades(&v) {
                seen.insert(everything(v));
            }
        }
        for vertex in self.kinds() {
            for face in self.faces() {
                for &m in &materials {
                    if m.bias != BiasKey::NONE && m.double_sided != (face & 2 != 0) {
                        continue;
                    }
                    let mut v = DrawVariant::new(vertex, face, m.phase, m);
                    if !seen.insert(v) {
                        continue;
                    }
                    if asynchronous && self.named != NamedMaterials::NONE {
                        v.kind = LitKind::Plain;
                        if !seen.insert(v) {
                            continue;
                        }
                    }
                    list.push(v);
                }
            }
        }
        list
    }

    /// The draw variants of the materials it was given ([`Warmup::named`]) on each vertex kind,
    /// compact meshes last (they carry no maps, so few materials are theirs): some of
    /// [`Warmup::draw_variants`], the likeliest to be drawn. One of each phase comes first,
    /// plain surfaces and leaves before others: once it is compiled it stands in for the rest
    /// ([`Lazy::ready`]), and drivers compile its other faces from it in a tenth of the time.
    pub(super) fn likely_variants(&self) -> Vec<DrawVariant> {
        let mut kinds: Vec<_> = self.kinds().collect();
        kinds.sort_by_key(|k| *k == VertexKind::Compact);
        let mut named: Vec<_> = self.named.iter().collect();
        named.sort_by_key(|m| {
            let usual = match m.phase {
                Phase::Mask => LitKind::Foliage,
                _ => LitKind::Plain,
            };
            (m.phase, m.kind != usual)
        });
        let mut phases = std::collections::HashSet::new();
        let (first, rest): (Vec<_>, Vec<_>) =
            (named.into_iter()).partition(|m| phases.insert(m.phase));
        let named = [first, rest].concat();
        let mut list = Vec::new();
        for vertex in kinds {
            for mirrored in [false, self.mirrored] {
                list.extend(named.iter().map(|&m| {
                    let face = face_variant(mirrored, m.double_sided);
                    DrawVariant::new(vertex, face, m.phase, m)
                }));
            }
        }
        list
    }

    /// The pipelines of [`Warmup::likely_variants`] without reflections, in the order to compile
    /// them: for each vertex kind the main pass's, without which nothing shows, before the
    /// shadows. A browser compiles a few at a time and hands none over while its GPU process is
    /// busy starting up, so a shadow among the first holds a place that a surface needs.
    pub(super) fn likely_pipelines(&self, prepass: bool) -> Vec<(DrawPass, usize)> {
        let variants = self.likely_variants();
        let same_mesh =
            |a: &DrawVariant, b: &DrawVariant| (a.vertex, a.face & 1) == (b.vertex, b.face & 1);
        (variants.chunk_by(same_mesh))
            .flat_map(|variants| {
                let mut list = self.pipelines_of(variants.to_vec(), prepass, false);
                list.sort_by_key(|(pass, _)| !matches!(pass, DrawPass::Main(_)));
                list
            })
            .collect()
    }

    /// The scene draws' pipelines it names, by pass, with the ambient occlusion `prepass` and
    /// the water `reflections` where the viewport draws them: each draw variant through the
    /// passes that draw it, indexed as `encode` indexes them. A pipeline may be named twice.
    pub(super) fn draw_pipelines(
        &self,
        prepass: bool,
        reflections: bool,
        asynchronous: bool,
    ) -> Vec<(DrawPass, usize)> {
        self.pipelines_of(self.draw_variants(asynchronous), prepass, reflections)
    }

    /// [`Warmup::draw_pipelines`] of `variants`.
    pub(super) fn pipelines_of(
        &self,
        variants: Vec<DrawVariant>,
        prepass: bool,
        reflections: bool,
    ) -> Vec<(DrawPass, usize)> {
        let mut list = Vec::new();
        for v in variants {
            list.extend(v.main().map(|i| (DrawPass::Main(v.bias), i)));
            for local in [false, self.local_shadows] {
                list.push((DrawPass::Shadow, v.shadow(local)));
            }
            if DEPTH_PHASES.contains(&v.phase) {
                if prepass {
                    list.push((DrawPass::Prepass, v.prepass()));
                }
                if reflections {
                    list.push((DrawPass::Reflection(v.bias), v.reflected()));
                }
            }
        }
        list
    }
}

/// The passes that draw the scene's meshes, each with its own family of draw pipelines, the lit
/// ones with one per depth bias (#598).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum DrawPass {
    Main(BiasKey),
    Shadow,
    /// The ambient occlusion's depth and normal prepass (#232).
    Prepass,
    /// The water reflections' mirrored views (#228).
    Reflection(BiasKey),
}

/// What a [`LazyPipelines`] family compiles, and over which layouts.
pub(super) enum Family {
    /// The main pass's draws, indexed by [`lit_pipeline_index`], with `samples` per pixel (the
    /// main pass's, `Viewport::set_msaa`; 1 for the water reflections, #228). With `motion`
    /// (temporal anti-aliasing, #356) the opaque part's draws also write their motion vector
    /// into a second target. `bias` moves the depth they test and write (#598).
    Lit {
        layout: wgpu::PipelineLayout,
        samples: u32,
        motion: bool,
        bias: BiasKey,
    },
    /// The water part's draws, indexed by face variant, with `samples` per pixel.
    Water {
        layout: wgpu::PipelineLayout,
        samples: u32,
    },
    /// Shadow casters, indexed by [`shadow_pipeline_index`]: masked casters over `masked`,
    /// opaque ones over `opaque` (no material group, #174).
    Shadow {
        masked: wgpu::PipelineLayout,
        opaque: wgpu::PipelineLayout,
        unclipped_depth: bool,
    },
    /// The ambient occlusion's depth and normal prepass (#232), indexed by [`prepass_index`].
    Prepass { layout: wgpu::PipelineLayout },
    /// Tone mapping, indexed by [`tonemap_index`].
    Tonemap { layout: wgpu::PipelineLayout },
    /// Temporal anti-aliasing's resolve and sharpening (#356), indexed by [`super::taa::RESOLVE`]
    /// and [`super::taa::SHARPEN`]: compiled in the background like the main pass's (#371).
    Taa {
        resolve: wgpu::PipelineLayout,
        sharpen: wgpu::PipelineLayout,
    },
    /// The grass blades' near and far draws (#298) into the main pass's `targets`, motion
    /// vectors under temporal anti-aliasing (#356): compiled in the background too (#371).
    Grass {
        layout: wgpu::PipelineLayout,
        targets: MainTargets,
    },
}

impl Family {
    fn len(&self) -> usize {
        match self {
            Family::Lit { .. } => LIT_LEN,
            Family::Water { .. } => FACE_VARIANTS,
            Family::Shadow { .. } => VertexKind::COUNT * 2 * FACE_VARIANTS * 2,
            Family::Prepass { .. } => VertexKind::COUNT * FACE_VARIANTS * 4,
            Family::Tonemap { .. } => 6,
            Family::Taa { .. } => super::taa::PIPELINES,
            Family::Grass { .. } => 2,
        }
    }
}

/// A lit pipeline's colour targets: the HDR colour (blended for blended draws, not written by
/// the masked depth prepass) and, for the opaque part's draws with `motion` (#356), their motion
/// vectors, which the depth prepass leaves unwritten too.
fn lit_targets(blend: bool, prepass: bool, motion: bool) -> Vec<Option<wgpu::ColorTargetState>> {
    let write_mask = if prepass {
        wgpu::ColorWrites::empty()
    } else {
        wgpu::ColorWrites::ALL
    };
    let mut targets = vec![Some(wgpu::ColorTargetState {
        format: HDR_FORMAT,
        blend: blend.then_some(wgpu::BlendState::ALPHA_BLENDING),
        write_mask,
    })];
    if motion && !blend {
        targets.push(Some(wgpu::ColorTargetState {
            format: super::taa::MOTION_FORMAT,
            blend: None,
            write_mask,
        }));
    }
    targets
}

/// A pipeline a [`Lazy`] family compiles: a render or a compute one.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) trait Pipeline: Send + Sync + 'static {}
#[cfg(target_arch = "wasm32")]
pub(crate) trait Pipeline: super::async_pipelines::Kind + 'static {}
impl Pipeline for wgpu::RenderPipeline {}
impl Pipeline for wgpu::ComputePipeline {}

/// What a [`Lazy`] family compiles: one pipeline per index.
pub(crate) trait Variants: wgpu::WasmNotSendSync + 'static {
    /// Render or compute.
    type Pipeline: Pipeline;
    /// The device the family compiles on, for its background compiles in the browser.
    #[cfg(target_arch = "wasm32")]
    fn device(&self) -> &wgpu::Device;
    /// How many variants the family has.
    fn len(&self) -> usize;
    /// Compiles variant `index` now.
    fn create(&self, index: usize) -> Self::Pipeline;
    /// A variant that draws the same image as `index`'s: used where it is compiled and `index`'s
    /// is not.
    fn same_image(&self, _index: usize) -> Option<usize> {
        None
    }
    /// Variants that draw what `index`'s does more plainly: used while it compiles in the
    /// background, rather than leave the draw out.
    fn plainer(&self, _index: usize) -> impl Iterator<Item = usize> {
        std::iter::empty()
    }
}

/// A [`Lazy`] family whatever it compiles, as the warm-up and the counters see it.
pub(crate) trait Compiles {
    /// [`Lazy::warm`].
    fn warm(&self, index: usize, asynchronous: bool) -> bool;
    /// [`Lazy::start`].
    #[cfg(not(target_arch = "wasm32"))]
    fn start(&self, index: usize) -> bool;
    /// [`Lazy::is_compiled`].
    fn is_compiled(&self, index: usize) -> bool;
    /// [`Lazy::compiled`].
    fn compiled(&self) -> usize;
    /// [`Lazy::compiling`].
    fn compiling(&self) -> usize;
}

impl<V: Variants> Compiles for Lazy<V> {
    fn warm(&self, index: usize, asynchronous: bool) -> bool {
        self.warm(index, asynchronous)
    }
    #[cfg(not(target_arch = "wasm32"))]
    fn start(&self, index: usize) -> bool {
        self.start(index)
    }
    fn is_compiled(&self, index: usize) -> bool {
        self.is_compiled(index)
    }
    fn compiled(&self) -> usize {
        self.compiled()
    }
    fn compiling(&self) -> usize {
        self.compiling()
    }
}

/// A variant's native background compile ([`Lazy::jobs`]): none.
#[cfg(not(target_arch = "wasm32"))]
const IDLE: u8 = 0;
/// Queued or compiling on a pipeline worker.
#[cfg(not(target_arch = "wasm32"))]
const STARTED: u8 = 1;
/// The worker's compile panicked (a validation error): the next use compiles it on the frame,
/// which reports the error as a frame without background compiles would.
#[cfg(not(target_arch = "wasm32"))]
const FAILED: u8 = 2;

/// A family of pipelines, each compiled on its first [`Lazy::get`] (a draw) or
/// [`Lazy::warm`] (a warm-up), never before. With [`Renderer::set_async_pipelines`] (#322),
/// [`Lazy::ready`] and `warm` compile a variant in the background instead: natively on the
/// pipeline workers (`pipeline_workers`, #335), in the browser with WebGPU's asynchronous
/// creation (`async_pipelines`).
pub(crate) struct Lazy<V: Variants> {
    variants: Arc<V>,
    slots: Arc<[OnceLock<V::Pipeline>]>,
    /// Per variant, its compile on the pipeline workers: [`IDLE`], [`STARTED`] or [`FAILED`].
    #[cfg(not(target_arch = "wasm32"))]
    jobs: Arc<[AtomicU8]>,
    /// The family's jobs on the pipeline workers: dropping it cancels the queued ones and waits
    /// for those running.
    #[cfg(not(target_arch = "wasm32"))]
    workers: super::pipeline_workers::Jobs,
    /// Variants the browser is compiling, by index.
    #[cfg(target_arch = "wasm32")]
    pending: std::sync::Mutex<std::collections::BTreeMap<usize, super::async_pipelines::Ticket>>,
}

/// Compiles still running when the family is dropped (a device lost, a viewport's clustered
/// path switched off) leave the registry with it.
#[cfg(target_arch = "wasm32")]
impl<V: Variants> Drop for Lazy<V> {
    fn drop(&mut self) {
        for ticket in self.tickets().values() {
            super::async_pipelines::forget(*ticket);
        }
    }
}

impl<V: Variants> Lazy<V> {
    pub(crate) fn of(variants: V) -> Self {
        let len = variants.len();
        Self {
            variants: Arc::new(variants),
            slots: (0..len).map(|_| OnceLock::new()).collect(),
            #[cfg(not(target_arch = "wasm32"))]
            jobs: (0..len).map(|_| AtomicU8::new(IDLE)).collect(),
            #[cfg(not(target_arch = "wasm32"))]
            workers: Default::default(),
            #[cfg(target_arch = "wasm32")]
            pending: Default::default(),
        }
    }

    /// Variant `index`, compiled now if this is its first use: natively it waits for a worker
    /// compiling it, in the browser it takes a finished background compile.
    pub(crate) fn get(&self, index: usize) -> &V::Pipeline {
        #[cfg(target_arch = "wasm32")]
        if let Some(pipeline) = self.slots[index]
            .get()
            .or_else(|| self.finish_or_forget(index))
        {
            return pipeline;
        }
        self.slots[index].get_or_init(|| self.variants.create(index))
    }

    /// Variant `index` for a draw. With `asynchronous`, a variant not compiled yet starts
    /// compiling in the background and this returns `None` until it is ready: the caller leaves
    /// the draw out that frame rather than wait (#322). Otherwise (or on a device without
    /// asynchronous creation) it is [`Lazy::get`]. A compiled variant that draws the same
    /// ([`Variants::same_image`]) serves instead of compiling this one, and while this one
    /// compiles in the background a [`Variants::plainer`] one does.
    pub(crate) fn ready(&self, index: usize, asynchronous: bool) -> Option<&V::Pipeline> {
        if let Some(pipeline) = self.slots[index].get() {
            return Some(pipeline);
        }
        #[cfg(not(target_arch = "wasm32"))]
        let compiled = |i: usize| self.slots[i].get();
        #[cfg(target_arch = "wasm32")]
        let compiled = |i: usize| self.slots[i].get().or_else(|| self.finish(i));
        if let Some(same) = self.variants.same_image(index).and_then(compiled) {
            return Some(same);
        }
        let plainer = || self.variants.plainer(index).find_map(compiled);
        if asynchronous {
            // One a warm-up already queued is waited for rather than compiling both.
            let same = self.variants.same_image(index);
            let index = same
                .filter(|&same| self.queued(same) && !self.queued(index))
                .unwrap_or(index);
            #[cfg(not(target_arch = "wasm32"))]
            match self.jobs[index].load(Ordering::Acquire) {
                FAILED => {}
                _ => {
                    self.start(index);
                    return self.slots[index].get().or_else(plainer);
                }
            }
            #[cfg(target_arch = "wasm32")]
            {
                if let Some(pipeline) = self.finish(index) {
                    return Some(pipeline);
                }
                let waiting = self.tickets().contains_key(&index);
                if waiting || self.start(index) {
                    // The draw is left out or plainer until then: before a warm-up's other
                    // variants.
                    let ticket = self.tickets().get(&index).copied();
                    if let Some(ticket) = ticket {
                        super::async_pipelines::hurry(ticket);
                    }
                    return plainer();
                }
            }
        }
        Some(self.get(index))
    }

    /// Whether variant `index` is queued or compiling in the background.
    pub(crate) fn queued(&self, index: usize) -> bool {
        #[cfg(not(target_arch = "wasm32"))]
        return self.jobs[index].load(Ordering::Acquire) == STARTED;
        #[cfg(target_arch = "wasm32")]
        self.tickets().contains_key(&index)
    }

    /// Compiles variant `index` unless it is (with `asynchronous`, starts compiling it in the
    /// background unless it is compiling); whether this call compiled or started it.
    pub(crate) fn warm(&self, index: usize, asynchronous: bool) -> bool {
        if self.slots[index].get().is_some() {
            return false;
        }
        if asynchronous {
            #[cfg(not(target_arch = "wasm32"))]
            return self.start(index);
            #[cfg(target_arch = "wasm32")]
            {
                if self.finish(index).is_some() || self.tickets().contains_key(&index) {
                    return false;
                }
                if self.start(index) {
                    return true;
                }
            }
        }
        #[cfg(target_arch = "wasm32")]
        if !asynchronous && self.finish_or_forget(index).is_some() {
            return false;
        }
        let mut compiled = false;
        self.slots[index].get_or_init(|| {
            compiled = true;
            self.variants.create(index)
        });
        compiled
    }

    /// How many variants the family has.
    pub(crate) fn len(&self) -> usize {
        self.slots.len()
    }

    /// Whether variant `index` is compiled.
    pub(crate) fn is_compiled(&self, index: usize) -> bool {
        self.slots[index].get().is_some()
    }

    /// How many variants are compiled.
    pub(crate) fn compiled(&self) -> usize {
        self.slots.iter().filter(|s| s.get().is_some()).count()
    }

    /// How many variants are compiling in the background (in the browser, after taking those
    /// that finished).
    pub(crate) fn compiling(&self) -> usize {
        #[cfg(not(target_arch = "wasm32"))]
        {
            (0..self.slots.len())
                .filter(|&i| {
                    self.slots[i].get().is_none() && self.jobs[i].load(Ordering::Acquire) == STARTED
                })
                .count()
        }
        #[cfg(target_arch = "wasm32")]
        {
            let indices: Vec<usize> = self.tickets().keys().copied().collect();
            indices
                .into_iter()
                .filter(|&i| self.finish(i).is_none())
                .count()
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl<V: Variants> Lazy<V> {
    /// Queues variant `index` on the pipeline workers, which compile it into its slot, unless it
    /// is compiled, queued or failed there; whether this call queued it.
    pub(crate) fn start(&self, index: usize) -> bool {
        if self.slots[index].get().is_some()
            || self.jobs[index]
                .compare_exchange(IDLE, STARTED, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
        {
            return false;
        }
        let (variants, slots, jobs) =
            (self.variants.clone(), self.slots.clone(), self.jobs.clone());
        self.workers.run(move || {
            let compiled = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                slots[index].get_or_init(|| variants.create(index));
            }));
            if compiled.is_err() {
                jobs[index].store(FAILED, Ordering::Release);
            }
        });
        true
    }
}

#[cfg(target_arch = "wasm32")]
impl<V: Variants> Lazy<V> {
    /// Starts compiling variant `index` in the background; false where the device cannot.
    fn start(&self, index: usize) -> bool {
        let variants = self.variants.clone();
        match super::async_pipelines::start(self.variants.device(), move || variants.create(index))
        {
            Some(ticket) => {
                self.tickets().insert(index, ticket);
                true
            }
            None => false,
        }
    }

    /// Before filling a slot synchronously, adopt its finished compile or retire its
    /// outstanding ticket and release its queued descriptor.
    fn finish_or_forget(&self, index: usize) -> Option<&V::Pipeline> {
        if let Some(pipeline) = self.finish(index) {
            return Some(pipeline);
        }
        if let Some(ticket) = self.tickets().remove(&index) {
            super::async_pipelines::forget(ticket);
        }
        None
    }

    /// The variants compiling in the background.
    fn tickets(
        &self,
    ) -> std::sync::MutexGuard<'_, std::collections::BTreeMap<usize, super::async_pipelines::Ticket>>
    {
        self.pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Variant `index` once its background compile has finished, taken into its slot.
    fn finish(&self, index: usize) -> Option<&V::Pipeline> {
        let ticket = {
            let mut tickets = self.tickets();
            if !super::async_pipelines::settled(*tickets.get(&index)?) {
                return None;
            }
            tickets.remove(&index)?
        };
        Some(self.slots[index].get_or_init(|| {
            super::async_pipelines::finish(self.variants.device(), ticket, || {
                self.variants.create(index)
            })
        }))
    }
}

/// One family's variants over one shader module ([`Family`]).
pub(super) struct FamilyPipelines {
    device: wgpu::Device,
    /// The renderer's pipeline cache (#391).
    cache: Option<wgpu::PipelineCache>,
    shader: LazyModule,
    family: Family,
}

/// The main-pass, water, shadow, prepass and tone-mapping families.
pub(super) type LazyPipelines = Lazy<FamilyPipelines>;

impl LazyPipelines {
    pub(super) fn new(
        device: &wgpu::Device,
        cache: Option<&wgpu::PipelineCache>,
        shader: &LazyModule,
        family: Family,
    ) -> Self {
        Lazy::of(FamilyPipelines {
            device: device.clone(),
            cache: cache.cloned(),
            shader: shader.clone(),
            family,
        })
    }

    /// This lit family with depth `bias` instead of its own (#598), nothing compiled yet.
    pub(super) fn with_depth_bias(&self, bias: BiasKey) -> Self {
        let v = &self.variants;
        let Family::Lit {
            layout,
            samples,
            motion,
            ..
        } = &v.family
        else {
            unreachable!("only the lit families are biased");
        };
        let family = Family::Lit {
            layout: layout.clone(),
            samples: *samples,
            motion: *motion,
            bias,
        };
        Self::new(&v.device, v.cache.as_ref(), &v.shader, family)
    }
}

impl Variants for FamilyPipelines {
    type Pipeline = wgpu::RenderPipeline;

    #[cfg(target_arch = "wasm32")]
    fn device(&self) -> &wgpu::Device {
        &self.device
    }

    fn len(&self) -> usize {
        self.family.len()
    }

    fn same_image(&self, index: usize) -> Option<usize> {
        match self.family {
            Family::Lit { .. } => lit_with_everything(index),
            _ => None,
        }
    }

    fn plainer(&self, index: usize) -> impl Iterator<Item = usize> {
        matches!(self.family, Family::Lit { .. })
            .then(|| lit_without_its_feature(index))
            .into_iter()
            .flatten()
    }

    fn create(&self, index: usize) -> wgpu::RenderPipeline {
        use super::pipelines::{
            depth, opaque_shadow_streams, primitive, streams_of, unskinned_streams,
        };
        let device = &self.device;
        let cache = self.cache.as_ref();
        let shader = self.shader.get(device);
        match &self.family {
            Family::Lit {
                layout,
                samples,
                motion,
                bias,
            } => {
                let (kind, vertex, face, slot) = lit_pipeline_parts(index);
                // Alpha-to-coverage (#276) needs samples to cover; single-sampled passes cut out
                // at the cutoff instead, as Bevy does without MSAA.
                let coverage = matches!(slot, 3 | 6 | 7 | 10) && *samples > 1;
                // The masked depth prepass and the shading over it (#327, `Masked`).
                let (prepass, over_prepass) = (matches!(slot, 4 | 6), matches!(slot, 5 | 7));
                let (skinned, blend) = (vertex.skinned(), slot == 2);
                let fragment = match slot {
                    // Under temporal anti-aliasing opaque draws write their motion (#356).
                    0 if *motion => "lit_motion_fs",
                    0 | 2 => "lit_fs",
                    // A pixel depth offset (#382).
                    8 if *motion => "lit_motion_depth_offset_fs",
                    8 => "lit_depth_offset_fs",
                    9 | 10 if coverage => "lit_coverage_depth_offset_fs",
                    9 | 10 => "lit_masked_depth_offset_fs",
                    4 | 6 if coverage => "coverage_depth_fs",
                    4 | 6 => "masked_depth_fs",
                    _ if coverage => "lit_coverage_fs",
                    _ => "lit_masked_fs",
                };
                let streams = streams_of(vertex);
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(match slot {
                        4 | 6 => "lit masked depth",
                        8.. => "lit depth offset",
                        _ => "lit",
                    }),
                    layout: Some(layout),
                    vertex: wgpu::VertexState {
                        module: shader,
                        entry_point: Some(if skinned { "lit_skinned_vs" } else { "lit_vs" }),
                        compilation_options: lit_vertex_options(vertex),
                        buffers: &streams,
                    },
                    primitive: primitive(face),
                    // Blended fragments test depth but do not write it (Bevy); masked ones
                    // shaded over their depth prepass are where the depth kept is their own (the
                    // same bias moves both).
                    depth_stencil: Some(if over_prepass {
                        wgpu::DepthStencilState {
                            depth_compare: Some(wgpu::CompareFunction::Equal),
                            ..bias.depth(false)
                        }
                    } else {
                        bias.depth(!blend)
                    }),
                    multisample: wgpu::MultisampleState {
                        count: *samples,
                        alpha_to_coverage_enabled: coverage,
                        ..Default::default()
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: shader,
                        entry_point: Some(fragment),
                        compilation_options: wgpu::PipelineCompilationOptions {
                            constants: &kind.constants(blend),
                            ..Default::default()
                        },
                        targets: &lit_targets(blend, prepass, *motion),
                    }),
                    multiview_mask: None,
                    cache,
                })
            }
            Family::Water { layout, samples } => {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("water"),
                    layout: Some(layout),
                    vertex: wgpu::VertexState {
                        module: shader,
                        entry_point: Some("lit_vs"),
                        compilation_options: Default::default(),
                        buffers: &unskinned_streams(),
                    },
                    // Both faces: the underside is the surface seen from inside a water volume
                    // (#230); without one `water_fs` discards it unless the material is
                    // double-sided.
                    primitive: wgpu::PrimitiveState {
                        cull_mode: None,
                        ..primitive(index)
                    },
                    depth_stencil: Some(depth(false)),
                    multisample: wgpu::MultisampleState {
                        count: *samples,
                        ..Default::default()
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: shader,
                        entry_point: Some("water_fs"),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: HDR_FORMAT,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    multiview_mask: None,
                    cache,
                })
            }
            Family::Shadow {
                masked: masked_layout,
                opaque: opaque_layout,
                unclipped_depth,
            } => {
                let masked = index % 2 == 1;
                let face = index / 2 % FACE_VARIANTS;
                let local = index / (2 * FACE_VARIANTS) % 2 == 1;
                let vertex = VertexKind::from_index(index / (4 * FACE_VARIANTS));
                let skinned = vertex.skinned();
                let emulated = !local && !unclipped_depth;
                let fragment = match (emulated, masked) {
                    (false, false) => None,
                    (false, true) => Some("shadow_masked_fs"),
                    (true, false) => Some("shadow_emulated_fs"),
                    (true, true) => Some("shadow_emulated_masked_fs"),
                };
                let streams = if masked {
                    streams_of(vertex)
                } else {
                    opaque_shadow_streams(vertex)
                };
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(if local { "local shadow" } else { "sun shadow" }),
                    layout: Some(if masked { masked_layout } else { opaque_layout }),
                    vertex: wgpu::VertexState {
                        module: shader,
                        entry_point: Some(match (masked, emulated, skinned) {
                            (true, false, false) => "shadow_vs",
                            (true, true, false) => "shadow_emulated_vs",
                            (true, false, true) => "shadow_skinned_vs",
                            (true, true, true) => "shadow_emulated_skinned_vs",
                            (false, false, false) => "shadow_opaque_vs",
                            (false, true, false) => "shadow_opaque_emulated_vs",
                            (false, false, true) => "shadow_opaque_skinned_vs",
                            (false, true, true) => "shadow_opaque_emulated_skinned_vs",
                        }),
                        compilation_options: Default::default(),
                        buffers: &streams,
                    },
                    primitive: wgpu::PrimitiveState {
                        unclipped_depth: !local && *unclipped_depth,
                        ..primitive(face)
                    },
                    depth_stencil: Some(depth(true)),
                    multisample: wgpu::MultisampleState::default(),
                    fragment: fragment.map(|entry_point| wgpu::FragmentState {
                        module: shader,
                        entry_point: Some(entry_point),
                        compilation_options: Default::default(),
                        targets: &[],
                    }),
                    multiview_mask: None,
                    cache,
                })
            }
            Family::Prepass { layout } => {
                let masked = index % 2 == 1;
                let depth_offset = index / 2 % 2 == 1;
                let face = index / 4 % FACE_VARIANTS;
                let vertex = VertexKind::from_index(index / (4 * FACE_VARIANTS));
                let skinned = vertex.skinned();
                let streams = streams_of(vertex);
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("ssao prepass"),
                    layout: Some(layout),
                    vertex: wgpu::VertexState {
                        module: shader,
                        entry_point: Some(if skinned { "lit_skinned_vs" } else { "lit_vs" }),
                        compilation_options: lit_vertex_options(vertex),
                        buffers: &streams,
                    },
                    primitive: primitive(face),
                    depth_stencil: Some(depth(true)),
                    multisample: wgpu::MultisampleState::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: shader,
                        entry_point: Some(match (masked, depth_offset) {
                            (false, false) => "prepass_fs",
                            (true, false) => "prepass_masked_fs",
                            (false, true) => "prepass_depth_offset_fs",
                            (true, true) => "prepass_masked_depth_offset_fs",
                        }),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: super::ssao::NORMAL_FORMAT,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    multiview_mask: None,
                    cache,
                })
            }
            Family::Tonemap { layout } => {
                let constants = [("METHOD", (index % 3) as f64)];
                let (vs, fs) = if index < 3 {
                    ("tonemap_vs", "tonemap_fs")
                } else {
                    ("tonemap_scaled_vs", "tonemap_scaled_fs")
                };
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("tonemap"),
                    layout: Some(layout),
                    vertex: wgpu::VertexState {
                        module: shader,
                        entry_point: Some(vs),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: shader,
                        entry_point: Some(fs),
                        compilation_options: wgpu::PipelineCompilationOptions {
                            constants: &constants,
                            ..Default::default()
                        },
                        targets: &[Some(HDR_FORMAT.into())],
                    }),
                    multiview_mask: None,
                    cache,
                })
            }
            Family::Taa { resolve, sharpen } => {
                super::taa::pipeline(device, cache, shader, resolve, sharpen, index)
            }
            Family::Grass { layout, targets } => {
                super::grass::draw_pipeline(device, cache, shader, layout, *targets, index)
            }
        }
    }
}

/// The surfaces a background warm-up starts before the sky: one opaque and one cut out.
const FIRST_SURFACES: usize = 2;

impl Renderer {
    /// Compiles now the pipelines `warmup` names for draws into `viewport`, under its light
    /// assignment, ambient occlusion, water reflections, light shafts, mist grid and tone
    /// mapping, and returns how many it compiled (none when every one already is). Pipelines
    /// otherwise compile on the frame that first draws with them (#245): call this behind a
    /// loading screen, once the game's kits are loaded, so that a variant that first appears
    /// mid-play (a skinned figure, water coming into view) does not stall that frame. Natively
    /// the main-pass, water, shadow, prepass, tone-mapping, particle, grass-blade and temporal
    /// anti-aliasing variants compile in parallel on the pipeline workers (#335, #371) while this thread compiles the rest; the renderer
    /// is `Sync`, so the warm-up can also run on a thread of its own while the game loads, and a
    /// frame that needs a pipeline it is compiling waits for that one.
    ///
    /// With [`Renderer::set_async_pipelines`] on, those variants start compiling in the
    /// background instead (natively on the workers, in the browser with
    /// WebGPU's asynchronous pipeline creation) and count as compiled here; [`Renderer::pipelines_compiling`]
    /// says how many are not ready yet (#322). So do the sky, bloom and the grass's placement and
    /// scatter; the underwater part, light shafts, mist grid and particle simulation compile now
    /// as before, after the others are on their way.
    ///
    /// The variants are the viewport's: its multisampling and temporal anti-aliasing (#356) pick
    /// the main pass's targets, so set those before the warm-up (#371). A warm-up for 4× MSAA
    /// compiles nothing a viewport under temporal anti-aliasing draws with.
    pub fn warm_up(&self, viewport: &Viewport, warmup: &Warmup) -> usize {
        let asynchronous = self.async_pipelines();
        let samples = viewport.targets.samples;
        let mut compiled = 0;
        if asynchronous {
            // What the named materials draw with goes to the background before anything else is
            // created: a browser's GPU process takes each module below in turn, and the
            // background compiles after them. The sky follows the first surfaces: they are lit by
            // it, and it is what a frame shows before them.
            let likely = self.likely_draws(viewport, warmup);
            let (first, rest) = likely.split_at(likely.len().min(FIRST_SURFACES));
            let warm = |(set, i): &(&dyn Compiles, usize)| set.warm(*i, true);
            compiled += first.iter().filter(|v| warm(v)).count();
            if warmup.sky {
                compiled += (self.sky().variants(samples, false).filter(|v| warm(v))).count();
            }
            compiled += rest.iter().filter(|v| warm(v)).count();
        }
        let variants = self.warm_up_variants(viewport, warmup);
        if asynchronous {
            compiled += variants
                .iter()
                .filter(|(set, i)| set.warm(*i, true))
                .count();
            compiled += self.particles.warm_up(samples, warmup.particles, true);
        } else {
            // Counted before any compiles, whichever thread compiles them.
            compiled += variants
                .iter()
                .filter(|(set, i)| !set.is_compiled(*i))
                .count();
            compiled += self.particles.uncompiled(samples, warmup.particles);
            // Natively everything goes to the pipeline workers first, so it compiles in
            // parallel with what this thread compiles below.
            #[cfg(not(target_arch = "wasm32"))]
            {
                for (set, i) in &variants {
                    set.start(*i);
                }
                self.particles.start(samples, warmup.particles);
            }
        }
        // The underwater part: a family of its own, compiled whole.
        if warmup.underwater
            && self.underwater_pipelines[usize::from(samples == 1)]
                .get()
                .is_none()
        {
            compiled += self.underwater_pipelines(samples).draws.len();
        }
        // The light shafts (#279), where the viewport has them on.
        if viewport.light_shafts != crate::height_fog::LightShafts::Off
            && viewport.height_fog.is_some()
            && self.shafts_pipelines[usize::from(samples == 1)]
                .get()
                .is_none()
        {
            self.shafts_pipelines(samples);
            compiled += 2;
        }
        // The mist grid (#301), where the viewport evaluates its mist volumes in one.
        if viewport.mist_evaluation == crate::height_fog::MistEvaluation::Grid
            && viewport
                .height_fog
                .as_ref()
                .is_some_and(|fog| !fog.volumes.is_empty())
            && self.mist_grid_pipeline.get().is_none()
        {
            self.mist_grid_pipeline();
            compiled += 1;
        }
        if warmup.particles != ParticleWarmup::default() {
            self.sim.warm_up();
        }
        if !asynchronous {
            // Waits for the workers (or compiles here what none has started yet).
            for (set, i) in &variants {
                set.warm(*i, false);
            }
            self.particles.warm_up(samples, warmup.particles, false);
        }
        compiled
    }

    /// The pipelines `warmup`'s named materials draw with in the main pass, the shadow maps and
    /// the prepass: the first of [`Renderer::warm_up_variants`].
    fn likely_draws<'r>(
        &'r self,
        viewport: &'r Viewport,
        warmup: &Warmup,
    ) -> Vec<(&'r dyn Compiles, usize)> {
        let prepass = viewport
            .ssao
            .as_ref()
            .is_some_and(|s| !s.reads_main_depth());
        (warmup.likely_pipelines(prepass).into_iter())
            .map(|variant| self.draw_family(viewport, variant))
            .collect()
    }

    /// The family `pass` of a draw into `viewport` compiles in, created on first use, with the
    /// variant's index.
    fn draw_family<'r>(
        &'r self,
        viewport: &'r Viewport,
        (pass, index): (DrawPass, usize),
    ) -> (&'r dyn Compiles, usize) {
        let set = match pass {
            DrawPass::Main(bias) => self.main_set(viewport).lit.family(bias),
            DrawPass::Shadow => &self.shadow_pipelines,
            DrawPass::Prepass => &self.ssao_pipelines().prepass(self).draws,
            DrawPass::Reflection(bias) => self.reflection_pipelines().lit.family(bias),
        };
        (set, index)
    }

    /// The main-pass, water, shadow, prepass, reflection and tone-mapping variants `warmup`
    /// names for draws into `viewport`, by family, in the order to compile them (in the
    /// background a few at a time, so the last wait seconds on a cold shader cache): what the
    /// named materials draw with, the frame's own passes and the grass, the water and its
    /// reflections, then every other variant the flags cross into.
    pub(super) fn warm_up_variants<'r>(
        &'r self,
        viewport: &'r Viewport,
        warmup: &Warmup,
    ) -> Vec<(&'r dyn Compiles, usize)> {
        let mut variants = self.likely_draws(viewport, warmup);
        let set = self.main_set(viewport);
        let samples = viewport.targets.samples;
        let prepass = viewport
            .ssao
            .as_ref()
            .is_some_and(|s| !s.reads_main_depth());
        let reflections = warmup.water && viewport.reflections.is_some();
        let family = |variant| self.draw_family(viewport, variant);
        let tonemap = |scaled| {
            let index = tonemap_index(viewport.tonemapping, scaled);
            (&self.tonemap_pipelines as &dyn Compiles, index)
        };
        // The grass blades' draws into the viewport's targets, motion vectors under temporal
        // anti-aliasing (#298, #356): with the rest, on the workers or in the background (#371);
        // their trample variants too (#590), so the first interactor does not wait for them.
        let grass = |trampled| {
            (warmup.grass)
                .then(|| self.grass_draws(viewport.main_targets(), trampled))
                .into_iter()
                .flat_map(|draws| (0..2).map(move |i| (draws as &dyn Compiles, i)))
        };
        let likely = warmup.likely_variants();
        variants.push(tonemap(false));
        if warmup.sky {
            variants.extend(self.sky().variants(samples, false));
        }
        if let (Some(bloom), Some(draws)) = (&viewport.bloom, self.bloom_draws()) {
            variants.extend(bloom.variants().map(|i| (draws, i)));
        }
        // Temporal anti-aliasing's resolve, and its sharpening where the viewport sharpens
        // (#356, #371).
        if let Some(t) = &viewport.taa {
            let taa = &self.taa_pipelines(viewport.targets.samples).pipelines;
            let upscales = viewport.targets.taa.as_ref().is_some_and(|t| t.upscales);
            variants.push((taa, super::taa::resolve_index(upscales)));
            if t.settings.sharpening > 0.0 {
                variants.push((taa, super::taa::SHARPEN));
            }
        }
        // The grass's placement and its scatter's, without which no blade is drawn.
        if warmup.grass || warmup.grass_scatter {
            for passes in self.grass_passes(warmup.grass_scatter) {
                variants.extend((0..passes.len()).map(|i| (passes as &dyn Compiles, i)));
            }
        }
        variants.extend(grass(false));
        if warmup.water {
            variants.extend((warmup.faces()).map(|face| (&set.water as &dyn Compiles, face)));
        }
        if warmup.sky && reflections {
            variants.extend(self.sky().variants(samples, true));
        }
        variants.extend(
            (warmup
                .pipelines_of(likely, prepass, reflections)
                .into_iter())
            .map(family),
        );
        variants.extend(grass(true));
        variants.push(tonemap(true));
        let crossed = warmup.draw_pipelines(prepass, reflections, self.async_pipelines());
        variants.extend(crossed.into_iter().map(family));
        // A family's variant once, though the lists above name many twice.
        let mut seen = std::collections::HashSet::new();
        variants.retain(|(set, i)| seen.insert((std::ptr::from_ref(*set).cast::<()>(), *i)));
        variants
    }

    /// How many of the lazily compiled pipelines (#245) this renderer has compiled so far:
    /// the main pass's, water, shadow, prepass, particle and tone-mapping variants under either
    /// light assignment, the water reflections', the underwater part's, the light shafts', the
    /// mist grid's, the sky's, the grass's and temporal anti-aliasing's. Evidence for startup and first-use costs.
    pub fn compiled_pipelines(&self) -> usize {
        self.lazy_sets()
            .into_iter()
            .map(Compiles::compiled)
            .sum::<usize>()
            + self
                .underwater_pipelines
                .iter()
                .filter_map(std::sync::OnceLock::get)
                .map(|u| u.draws.len())
                .sum::<usize>()
            + 2 * self
                .shafts_pipelines
                .iter()
                .filter(|s| s.get().is_some())
                .count()
            + self.mist_grid_pipeline.get().map_or(0, |_| 1)
            + self.particles.compiled()
    }

    /// Compile pipeline variants in the background (#322, #335): with this on, a draw whose
    /// main-pass, water, shadow, prepass, reflection, particle or grass-blade variant is not
    /// compiled yet starts compiling it and is left out until it is ready, or drawn without its
    /// optional feature (its layers, foliage lighting or sampling) where such a pipeline is
    /// ([`EncodeWork::compiling`](super::EncodeWork::compiling) counts those draws), instead of
    /// the frame waiting for the compile (seconds on a cold shader cache). Under temporal
    /// anti-aliasing the resolve's pipelines compile so too (#371): until they are ready the frame
    /// is the main pass's, unresolved (counted as one draw left out), and the history starts at
    /// the first frame that resolves. The grass, its scatter and trample map wait alike for their
    /// compute passes, the sky's draw and bloom for theirs, each counted as one. What the sky
    /// lights would be black without its light: while the passes a [`Renderer::warm_up`] started
    /// for it compile, none of it is drawn; a sky no warm-up named compiles on its first frame, so
    /// turning one on in play never blanks the scene. Natively the variants
    /// compile on the pipeline workers (half the machine's threads, at most four); dropping the
    /// renderer cancels the queued ones and waits for those running. In the browser they compile
    /// with WebGPU's asynchronous creation, a quarter of `navigator.hardwareConcurrency` (1 to 4)
    /// at a time, and compute passes in a queue of their own, up to 8; on wgpu's
    /// WebGL 2 backend this changes nothing. [`Renderer::warm_up`] then starts its variants compiling and [`Renderer::pipelines_compiling`] counts those not
    /// ready, so a loading screen can wait for them. Off by default, so a frame draws everything
    /// it is given. Once a variant is ready its frames are the same as with this off.
    pub fn set_async_pipelines(&self, on: bool) {
        self.async_pipelines
            .store(on, std::sync::atomic::Ordering::Relaxed);
    }

    /// Whether [`Renderer::set_async_pipelines`] is on.
    pub fn async_pipelines(&self) -> bool {
        self.async_pipelines
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// How many pipeline variants are compiling in the background and not ready yet (#322):
    /// those [`Renderer::set_async_pipelines`] started, and natively those a waiting
    /// [`Renderer::warm_up`] queued on the workers. Their draws are left out until then. In the
    /// browser call it between frames (the browser finishes compiles between tasks): a loading
    /// screen that waits for 0 after [`Renderer::warm_up`] shows a first frame with everything it
    /// warmed.
    pub fn pipelines_compiling(&self) -> usize {
        self.lazy_sets()
            .into_iter()
            .map(Compiles::compiling)
            .sum::<usize>()
            + self.particles.compiling()
    }

    /// Every family of lazily compiled pipelines created so far.
    fn lazy_sets(&self) -> Vec<&dyn Compiles> {
        let mut sets: Vec<&dyn Compiles> = vec![&self.shadow_pipelines, &self.tonemap_pipelines];
        let clustered = self.clustered_pipelines.get().map(|c| &*c.main);
        for main in std::iter::once(&self.main).chain(clustered) {
            for set in main.sets() {
                sets.extend(set.lit.families().map(|f| f as &dyn Compiles));
                sets.push(&set.water);
            }
        }
        if let Some(r) = self.reflection_pipelines.get() {
            sets.extend(r.lit.families().map(|f| f as &dyn Compiles));
        }
        if let Some(s) = self.ssao_pipelines.get().and_then(|p| p.prepass.get()) {
            sets.push(&s.draws);
        }
        sets.extend(
            self.taa_pipelines
                .iter()
                .filter_map(OnceLock::get)
                .map(|t| &t.pipelines as &dyn Compiles),
        );
        sets.extend((self.grass_draw_sets().into_iter()).map(|set| set as &dyn Compiles));
        sets.extend(self.grass_passes_built().map(|set| set as &dyn Compiles));
        sets.extend(self.bloom_draws());
        if let Some(sky) = self.sky.get() {
            sets.extend(sky.families());
        }
        sets
    }
}

/// The lit vertex stages' constants for meshes of `vertex` kind: `lit.wgsl`'s `SURFACE_MASK_1`
/// on for those with a second surface mask (#549), whose stream location 9 then reads; the
/// others read it over the wind weights' bytes and drop it.
fn lit_vertex_options(vertex: VertexKind) -> wgpu::PipelineCompilationOptions<'static> {
    const MASK1: &[(&str, f64)] = &[("SURFACE_MASK_1", 1.0)];
    wgpu::PipelineCompilationOptions {
        constants: if vertex.mask1() { MASK1 } else { &[] },
        ..Default::default()
    }
}
