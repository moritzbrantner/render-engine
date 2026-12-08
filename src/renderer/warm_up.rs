//! Pipeline variants compiled on first use, and the warm-up that compiles them ahead (#245).
//!
//! Each family of main-pass, water, shadow, prepass and tone-mapping pipelines is a
//! [`LazyPipelines`] (the particle pass, the sky and the underwater part compile alike, on their
//! own): creating it compiles nothing, and a variant compiles when a frame first
//! draws with it or when the consumer names it in a [`Warmup`]. A game that never draws a
//! skinned, double-sided or water variant never compiles one, and a cold driver shader cache
//! costs only what the scene uses.

use super::{
    HDR_FORMAT, Renderer, SAMPLE_COUNT, Viewport,
    pipelines::{
        FACE_VARIANTS, LIT_SLOTS, Masked, lit_pipeline_index, shadow_pipeline_index, tonemap_index,
    },
    ssao::prepass_index,
    viewport::Phase,
};
use crate::{
    material::{AlphaMode, StandardMaterial},
    mesh_pool::VertexKind,
    world::World,
};
use std::sync::OnceLock;

/// The pipeline variants [`Renderer::warm_up`] compiles before their first draw. Rigid,
/// single-sided, opaque draws, the sun's shadows and the viewport's tone mapping are always
/// included; each flag adds the variants of one kind of draw, crossed with the others.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Warmup {
    /// Skinned meshes (`MeshData::joints`).
    pub skinned: bool,
    /// Meshes in compact vertices (`World::add_compact_mesh`, #165).
    pub compact: bool,
    /// Instances with a mirroring transform (a negative determinant).
    pub mirrored: bool,
    /// Double-sided materials.
    pub double_sided: bool,
    /// Alpha-masked materials (`AlphaMode::Mask`).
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
    /// Particle emitters: every blend, shaded and soft variant of the particle pass.
    pub particles: bool,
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
}

impl Warmup {
    /// Every variant: what `Renderer::new` and `Viewport::new` compiled before #245.
    pub const ALL: Self = Self {
        skinned: true,
        compact: true,
        mirrored: true,
        double_sided: true,
        masked: true,
        blended: true,
        water: true,
        underwater: true,
        local_shadows: true,
        particles: true,
        sky: true,
        wind: true,
        alpha_to_coverage: true,
        grass: true,
    };

    /// The variants `world`'s meshes, materials, emitters and retained instances can draw with:
    /// skinned meshes, mirrored retained instances, double-sided, masked, blended and water
    /// materials, particles. Listed instances, the sky, the camera underwater and local shadows
    /// are the scene's: set `mirrored`, `sky`, `underwater` and `local_shadows` on top where the
    /// game draws them.
    pub fn of(world: &World) -> Self {
        let (skinned, mirrored) = world.skinned_and_mirrored();
        let mut warmup = Self {
            skinned,
            compact: world.has_compact(),
            mirrored,
            particles: world.has_emitters(),
            grass: !world.grass().is_empty(),
            ..Self::default()
        };
        for gpu in world.materials() {
            // A water material's wind moves nothing (its shadows are the water's).
            let wind = warmup.wind;
            warmup = warmup.material(&gpu.material);
            if gpu.water {
                warmup.water = true;
                warmup.wind = wind;
            }
        }
        warmup
    }

    /// Adds the variants `material` draws with, for a material the game will add or switch to
    /// later (a kit still loading, detail maps arriving mid-flight, #322): its alpha mode,
    /// double-sidedness and wind. Its surface features (detail normal, moss, wetness, wear,
    /// non-repetitive sampling, specular anti-aliasing, card fade, …) are branches of the same
    /// lit shader on its uniforms, not variants of their own, so the variants this adds cover
    /// every combination of them. Water materials are [`Warmup::water`].
    #[must_use]
    pub fn material(mut self, material: &StandardMaterial) -> Self {
        self.double_sided |= material.double_sided;
        self.wind |= material.wind.is_some();
        match material.alpha_mode {
            AlphaMode::Opaque => {}
            AlphaMode::Mask(_) => self.masked = true,
            AlphaMode::Blend => self.blended = true,
            AlphaMode::AlphaToCoverage => {
                self.masked = true;
                self.alpha_to_coverage = true;
            }
        }
        self
    }

    /// [`Warmup::material`] for each of `materials`: the feature combinations a game declares
    /// up front, such as every material of its kits.
    #[must_use]
    pub fn materials<'a>(self, materials: impl IntoIterator<Item = &'a StandardMaterial>) -> Self {
        materials.into_iter().fold(self, Self::material)
    }
}

/// What a [`LazyPipelines`] family compiles, and over which layouts.
pub(super) enum Family {
    /// The main pass's draws, indexed by [`lit_pipeline_index`], with `samples` per pixel (the
    /// main pass's [`SAMPLE_COUNT`]; 1 for the water reflections, #228).
    Lit {
        layout: wgpu::PipelineLayout,
        samples: u32,
    },
    /// The water part's draws, indexed by face variant.
    Water { layout: wgpu::PipelineLayout },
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
}

impl Family {
    fn len(&self) -> usize {
        match self {
            Family::Lit { .. } => 3 * FACE_VARIANTS * LIT_SLOTS,
            Family::Water { .. } => FACE_VARIANTS,
            Family::Shadow { .. } => 6 * FACE_VARIANTS * 2,
            Family::Prepass { .. } => 3 * FACE_VARIANTS * 2,
            Family::Tonemap { .. } => 6,
        }
    }
}

/// A family of render pipelines over one shader module, each compiled on its first
/// [`LazyPipelines::get`] (a draw) or [`LazyPipelines::warm`] (a warm-up), never before. In the
/// browser with [`Renderer::set_async_pipelines`], [`LazyPipelines::ready`] and `warm` compile
/// a variant in the background instead (#322, `async_pipelines`).
pub(super) struct LazyPipelines {
    device: wgpu::Device,
    shader: wgpu::ShaderModule,
    family: Family,
    slots: Box<[OnceLock<wgpu::RenderPipeline>]>,
    /// Variants the browser is compiling, by index.
    #[cfg(target_arch = "wasm32")]
    pending: std::sync::Mutex<std::collections::BTreeMap<usize, super::async_pipelines::Ticket>>,
}

/// Compiles still running when the family is dropped (a device lost, a viewport's clustered
/// path switched off) leave the registry with it.
#[cfg(target_arch = "wasm32")]
impl Drop for LazyPipelines {
    fn drop(&mut self) {
        for ticket in self.tickets().values() {
            super::async_pipelines::forget(*ticket);
        }
    }
}

impl LazyPipelines {
    pub(super) fn new(device: &wgpu::Device, shader: &wgpu::ShaderModule, family: Family) -> Self {
        Self {
            device: device.clone(),
            shader: shader.clone(),
            slots: (0..family.len()).map(|_| OnceLock::new()).collect(),
            family,
            #[cfg(target_arch = "wasm32")]
            pending: Default::default(),
        }
    }

    /// Variant `index`, compiled now if this is its first use (taking a finished background
    /// compile where there is one).
    pub(super) fn get(&self, index: usize) -> &wgpu::RenderPipeline {
        #[cfg(target_arch = "wasm32")]
        if let Some(pipeline) = self.finish(index) {
            return pipeline;
        }
        self.slots[index].get_or_init(|| self.create(index))
    }

    /// Variant `index` for a draw. With `asynchronous` in the browser, a variant not compiled yet
    /// starts compiling in the background and this returns `None` until it is ready: the caller
    /// skips the draw that frame rather than wait (#322). Otherwise (natively, or a device without
    /// `createRenderPipelineAsync`) it is [`LazyPipelines::get`].
    pub(super) fn ready(&self, index: usize, asynchronous: bool) -> Option<&wgpu::RenderPipeline> {
        if let Some(pipeline) = self.slots[index].get() {
            return Some(pipeline);
        }
        #[cfg(target_arch = "wasm32")]
        if asynchronous {
            if let Some(pipeline) = self.finish(index) {
                return Some(pipeline);
            }
            if self.tickets().contains_key(&index) || self.start(index) {
                return None;
            }
        }
        let _ = asynchronous;
        Some(self.get(index))
    }

    /// Compiles variant `index` unless it is (with `asynchronous` in the browser, starts compiling
    /// it in the background unless it is compiling); whether this call compiled or started it.
    pub(super) fn warm(&self, index: usize, asynchronous: bool) -> bool {
        if self.slots[index].get().is_some() {
            return false;
        }
        #[cfg(target_arch = "wasm32")]
        if asynchronous {
            if self.finish(index).is_some() || self.tickets().contains_key(&index) {
                return false;
            }
            if self.start(index) {
                return true;
            }
        }
        let _ = asynchronous;
        let mut compiled = false;
        self.slots[index].get_or_init(|| {
            compiled = true;
            self.create(index)
        });
        compiled
    }

    /// How many variants are compiled.
    pub(super) fn compiled(&self) -> usize {
        self.slots.iter().filter(|s| s.get().is_some()).count()
    }

    /// How many variants are compiling in the background, after taking those that finished.
    pub(super) fn compiling(&self) -> usize {
        #[cfg(target_arch = "wasm32")]
        {
            let indices: Vec<usize> = self.tickets().keys().copied().collect();
            indices
                .into_iter()
                .filter(|&i| self.finish(i).is_none())
                .count()
        }
        #[cfg(not(target_arch = "wasm32"))]
        0
    }

    /// Starts compiling variant `index` in the background; false where the device cannot.
    #[cfg(target_arch = "wasm32")]
    fn start(&self, index: usize) -> bool {
        match super::async_pipelines::start(&self.device, || self.create(index)) {
            Some(ticket) => {
                self.tickets().insert(index, ticket);
                true
            }
            None => false,
        }
    }

    /// The variants compiling in the background.
    #[cfg(target_arch = "wasm32")]
    fn tickets(
        &self,
    ) -> std::sync::MutexGuard<'_, std::collections::BTreeMap<usize, super::async_pipelines::Ticket>>
    {
        self.pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Variant `index` once its background compile has finished, taken into its slot.
    #[cfg(target_arch = "wasm32")]
    fn finish(&self, index: usize) -> Option<&wgpu::RenderPipeline> {
        let ticket = {
            let mut tickets = self.tickets();
            if !super::async_pipelines::settled(*tickets.get(&index)?) {
                return None;
            }
            tickets.remove(&index)?
        };
        Some(self.slots[index].get_or_init(|| {
            super::async_pipelines::finish(&self.device, ticket, || self.create(index))
        }))
    }

    fn create(&self, index: usize) -> wgpu::RenderPipeline {
        use super::pipelines::{
            depth, opaque_shadow_streams, primitive, streams_of, unskinned_streams,
        };
        let device = &self.device;
        let shader = &self.shader;
        match &self.family {
            Family::Lit { layout, samples } => {
                let vertex = VertexKind::from_index(index / (LIT_SLOTS * FACE_VARIANTS));
                let (face, slot) = (index / LIT_SLOTS % FACE_VARIANTS, index % LIT_SLOTS);
                // Alpha-to-coverage (#276) needs samples to cover; single-sampled passes cut out
                // at the cutoff instead, as Bevy does without MSAA.
                let coverage = matches!(slot, 3 | 6 | 7) && *samples > 1;
                // The masked depth prepass and the shading over it (#327, `Masked`).
                let (prepass, over_prepass) = (matches!(slot, 4 | 6), matches!(slot, 5 | 7));
                let (skinned, blend) = (vertex == VertexKind::Skinned, slot == 2);
                let fragment = match slot {
                    0 | 2 => "lit_fs",
                    4 | 6 if coverage => "coverage_depth_fs",
                    4 | 6 => "masked_depth_fs",
                    _ if coverage => "lit_coverage_fs",
                    _ => "lit_masked_fs",
                };
                let streams = streams_of(vertex);
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(if prepass { "lit masked depth" } else { "lit" }),
                    layout: Some(layout),
                    vertex: wgpu::VertexState {
                        module: shader,
                        entry_point: Some(if skinned { "lit_skinned_vs" } else { "lit_vs" }),
                        compilation_options: Default::default(),
                        buffers: &streams,
                    },
                    primitive: primitive(face),
                    // Blended fragments test depth but do not write it (Bevy); masked ones
                    // shaded over their depth prepass are where the depth kept is their own.
                    depth_stencil: Some(if over_prepass {
                        wgpu::DepthStencilState {
                            depth_compare: Some(wgpu::CompareFunction::Equal),
                            ..depth(false)
                        }
                    } else {
                        depth(!blend)
                    }),
                    multisample: wgpu::MultisampleState {
                        count: *samples,
                        alpha_to_coverage_enabled: coverage,
                        ..Default::default()
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: shader,
                        entry_point: Some(fragment),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: HDR_FORMAT,
                            blend: blend.then_some(wgpu::BlendState::ALPHA_BLENDING),
                            write_mask: if prepass {
                                wgpu::ColorWrites::empty()
                            } else {
                                wgpu::ColorWrites::ALL
                            },
                        })],
                    }),
                    multiview_mask: None,
                    cache: None,
                })
            }
            Family::Water { layout } => {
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
                        count: SAMPLE_COUNT,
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
                    cache: None,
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
                let skinned = vertex == VertexKind::Skinned;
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
                    cache: None,
                })
            }
            Family::Prepass { layout } => {
                let masked = index % 2 == 1;
                let face = index / 2 % FACE_VARIANTS;
                let vertex = VertexKind::from_index(index / (2 * FACE_VARIANTS));
                let skinned = vertex == VertexKind::Skinned;
                let streams = streams_of(vertex);
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("ssao prepass"),
                    layout: Some(layout),
                    vertex: wgpu::VertexState {
                        module: shader,
                        entry_point: Some(if skinned { "lit_skinned_vs" } else { "lit_vs" }),
                        compilation_options: Default::default(),
                        buffers: &streams,
                    },
                    primitive: primitive(face),
                    depth_stencil: Some(depth(true)),
                    multisample: wgpu::MultisampleState::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: shader,
                        entry_point: Some(if masked {
                            "prepass_masked_fs"
                        } else {
                            "prepass_fs"
                        }),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: super::ssao::NORMAL_FORMAT,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    multiview_mask: None,
                    cache: None,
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
                    cache: None,
                })
            }
        }
    }
}

/// The sky's pipelines: eight compute passes and the fullscreen draw, compiled together.
const SKY_PIPELINES: usize = 9;

impl Renderer {
    /// Compiles now the pipelines `warmup` names for draws into `viewport`, under its light
    /// assignment, ambient occlusion, water reflections, light shafts and tone mapping, and
    /// returns how many it compiled (none when every one already is). Pipelines otherwise compile
    /// on the frame
    /// that first draws with them (#245): call this behind a loading screen so that a variant
    /// that first appears mid-play (a skinned figure, water coming into view) does not stall
    /// that frame. Natively the renderer is `Sync`, so it can run on a thread of its own while
    /// the game loads; a frame that needs a pipeline the warm-up is compiling waits for it.
    ///
    /// In the browser with [`Renderer::set_async_pipelines`] on, the material draws' variants
    /// (main pass, water, shadows, prepass, reflections, tone mapping) start compiling in the
    /// background instead and count as compiled here; [`Renderer::pipelines_compiling`] says how
    /// many are not ready yet (#322). The sky, particles, grass, underwater part and light shafts
    /// compile now as before.
    pub fn warm_up(&self, viewport: &Viewport, warmup: &Warmup) -> usize {
        // The underwater part: a family of its own, compiled whole.
        let mut compiled = if warmup.underwater && self.underwater_pipelines.get().is_none() {
            self.underwater_pipelines().draws.len()
        } else {
            0
        };
        // The light shafts (#279), where the viewport has them on.
        if viewport.light_shafts != crate::height_fog::LightShafts::Off
            && viewport.height_fog.is_some()
            && self.shafts_pipelines.get().is_none()
        {
            self.shafts_pipelines();
            compiled += 2;
        }
        if warmup.grass {
            compiled += self.warm_up_grass();
        }
        if warmup.sky && self.sky.get().is_none() {
            self.sky();
            compiled += SKY_PIPELINES;
        }
        if warmup.particles {
            compiled += self.particles.warm_up();
        }
        let asynchronous = self.async_pipelines();
        let mut warm = |set: &LazyPipelines, index: usize| {
            compiled += usize::from(set.warm(index, asynchronous));
        };
        let mut kinds = vec![VertexKind::Plain];
        if warmup.skinned {
            kinds.push(VertexKind::Skinned);
        }
        if warmup.compact {
            kinds.push(VertexKind::Compact);
        }
        let faces: Vec<usize> = (0..FACE_VARIANTS)
            .filter(|f| (warmup.mirrored || f & 1 == 0) && (warmup.double_sided || f & 2 == 0))
            .collect();
        let mut phases = vec![Phase::Opaque];
        if warmup.masked {
            phases.push(Phase::Mask);
        }
        if warmup.blended {
            phases.push(Phase::Blend);
        }
        let (lit, water) = match &viewport.clustered {
            Some(c) => (&*c.pipelines, &*c.water_pipelines),
            None => (&self.lit_pipelines, &self.water_pipelines),
        };
        let cutout = warmup.masked || warmup.blended || warmup.wind;
        for &vertex in &kinds {
            for &face in &faces {
                // Masked draws into the depth, then shaded over it (#327).
                for &phase in &phases {
                    for part in [Masked::Depth, Masked::Shade] {
                        warm(lit, lit_pipeline_index(vertex, face, phase, false, part));
                    }
                }
                if warmup.alpha_to_coverage {
                    for part in [Masked::Depth, Masked::Shade] {
                        warm(
                            lit,
                            lit_pipeline_index(vertex, face, Phase::Mask, true, part),
                        );
                    }
                }
                for local in [false, warmup.local_shadows] {
                    for masked in [false, cutout] {
                        warm(
                            &self.shadow_pipelines,
                            shadow_pipeline_index(vertex, local, face, masked),
                        );
                    }
                }
                if viewport
                    .ssao
                    .as_ref()
                    .is_some_and(|s| !s.reads_main_depth())
                {
                    for masked in [false, warmup.masked] {
                        warm(
                            &self.ssao_pipelines().prepass,
                            prepass_index(vertex, face, masked),
                        );
                    }
                }
                if warmup.water && viewport.reflections.is_some() {
                    // The mirrored views draw the opaque and masked phases with the winding
                    // flipped (`Renderer::encode`).
                    for &phase in phases.iter().filter(|p| **p != Phase::Blend) {
                        warm(
                            &self.reflection_pipelines().lit,
                            lit_pipeline_index(vertex, face ^ 1, phase, false, Masked::Whole),
                        );
                    }
                }
            }
        }
        if warmup.water {
            for &face in &faces {
                warm(water, face);
            }
        }
        for scaled in [false, true] {
            warm(
                &self.tonemap_pipelines,
                tonemap_index(viewport.tonemapping, scaled),
            );
        }
        compiled
    }

    /// How many of the lazily compiled pipelines (#245) this renderer has compiled so far:
    /// the main pass's, water, shadow, prepass, particle and tone-mapping variants under either
    /// light assignment, the water reflections', the underwater part's, the light shafts' and the
    /// sky's. Evidence
    /// for startup and first-use costs.
    pub fn compiled_pipelines(&self) -> usize {
        self.lazy_sets()
            .into_iter()
            .map(LazyPipelines::compiled)
            .sum::<usize>()
            + self.underwater_pipelines.get().map_or(0, |u| u.draws.len())
            + self.shafts_pipelines.get().map_or(0, |_| 2)
            + self.mist_grid_pipeline.get().map_or(0, |_| 1)
            + self.particles.compiled()
            + self.sky.get().map_or(0, |_| SKY_PIPELINES)
            + self.grass_compiled()
    }

    /// Compile material pipelines in the background in the browser (#322): with this on, a draw
    /// whose pipeline variant is not compiled yet starts compiling it with WebGPU's
    /// `createRenderPipelineAsync` and is skipped until it is ready, instead of the frame waiting
    /// for the compile (seconds on a cold shader cache). [`Renderer::warm_up`] then starts its
    /// variants compiling and [`Renderer::pipelines_compiling`] counts those not ready, so a
    /// loading screen can wait for them. Off by default, so a frame draws everything it is given;
    /// natively, and on wgpu's WebGL 2 backend, it changes nothing (pipelines compile on first use
    /// or in `warm_up`, as before). Once a variant is ready its frames are the same as with this
    /// off.
    pub fn set_async_pipelines(&self, on: bool) {
        self.async_pipelines
            .store(on, std::sync::atomic::Ordering::Relaxed);
    }

    /// Whether [`Renderer::set_async_pipelines`] is on.
    pub fn async_pipelines(&self) -> bool {
        self.async_pipelines
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// How many material pipeline variants are compiling in the background and not ready yet
    /// (#322); always 0 natively or with [`Renderer::set_async_pipelines`] off. Their draws are
    /// skipped until then. Call it between frames (the browser finishes compiles between tasks):
    /// a loading screen that waits for 0 after [`Renderer::warm_up`] shows a first frame with
    /// everything it warmed.
    pub fn pipelines_compiling(&self) -> usize {
        self.lazy_sets()
            .into_iter()
            .map(LazyPipelines::compiling)
            .sum()
    }

    /// Every family of lazily compiled pipelines created so far.
    fn lazy_sets(&self) -> Vec<&LazyPipelines> {
        let mut sets = vec![
            &self.lit_pipelines,
            &self.water_pipelines,
            &self.shadow_pipelines,
            &self.tonemap_pipelines,
        ];
        if let Some(c) = self.clustered_pipelines.get() {
            sets.extend([&*c.pipelines, &*c.water_pipelines]);
        }
        if let Some(r) = self.reflection_pipelines.get() {
            sets.push(&r.lit);
        }
        if let Some(s) = self.ssao_pipelines.get() {
            sets.push(&s.prepass);
        }
        sets
    }
}
