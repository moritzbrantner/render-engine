//! Records a prepared frame's passes into the consumer's encoder.

use super::{
    Renderer,
    bindings::{EncodeWork, TrackedPass},
    gpu_culling,
    gpu_culling::GpuCulling,
    pipelines::{Masked, lit_pipeline_index, shadow_pipeline_index, tonemap_index},
    ssao::prepass_index,
    viewport::{Draw, Phase, SHADOW_VIEW_STRIDE, Targets, Viewport},
    warm_up::LazyPipelines,
};
use crate::{material::AlphaMode, world::World};
use std::ops::Range;

/// Where a frame writes GPU timestamps: a begin and an end query per pass, in pass order from
/// index `first` on ([`Viewport::timestamp_queries`] of them). Summing the passes' spans gives
/// the frame's GPU time the way Bevy's render diagnostics sum their top-level spans, without the
/// gaps between passes where the GPU runs other processes' work.
pub struct FrameTimestamps<'a> {
    pub query_set: &'a wgpu::QuerySet,
    pub first: u32,
}

/// Hands out each pass's pair of timestamp queries.
pub(crate) struct Stamps<'a> {
    query_set: Option<&'a wgpu::QuerySet>,
    next: std::cell::Cell<u32>,
}

impl<'a> Stamps<'a> {
    pub(super) fn pair(&self) -> Option<(&'a wgpu::QuerySet, u32)> {
        self.query_set.map(|q| {
            let i = self.next.get();
            self.next.set(i + 2);
            (q, i)
        })
    }

    pub(super) fn render(&self) -> Option<wgpu::RenderPassTimestampWrites<'a>> {
        self.pair()
            .map(|(query_set, i)| wgpu::RenderPassTimestampWrites {
                query_set,
                beginning_of_pass_write_index: Some(i),
                end_of_pass_write_index: Some(i + 1),
            })
    }

    pub(crate) fn compute(&self) -> Option<wgpu::ComputePassTimestampWrites<'a>> {
        self.pair()
            .map(|(query_set, i)| wgpu::ComputePassTimestampWrites {
                query_set,
                beginning_of_pass_write_index: Some(i),
                end_of_pass_write_index: Some(i + 1),
            })
    }
}

/// What the scene's draws read, borrowed for the frame.
struct SceneDraws<'a> {
    viewport: &'a Viewport,
    world: &'a World,
    frame_group: &'a wgpu::BindGroup,
    indirect: Option<&'a wgpu::Buffer>,
    /// Leave out draws whose pipeline is still compiling in the background
    /// (`Renderer::set_async_pipelines`, #322).
    asynchronous: bool,
}

impl<'a> SceneDraws<'a> {
    /// Whether a draw's shadow caster reads its material and surface streams: masked and
    /// blended cut-outs, and casters moving in the wind (#273). Others take the opaque path.
    fn shadow_reads_material(&self, d: &Draw) -> bool {
        d.phase != Phase::Opaque || self.world.material(d.material).material.wind.is_some()
    }

    /// Whether a draw writes a pixel depth offset (#382): its masked draws skip the masked depth
    /// prepass's depth part and are cut out and shaded at once in its shading part.
    fn depth_offset(&self, d: &Draw) -> bool {
        self.world
            .material(d.material)
            .material
            .writes_depth_offset()
    }

    /// Records `draws` of `phases` with `pipelines[index(d)]`. Each draw sets what its pipeline
    /// reads (#174): an opaque caster's shadow pipeline (`shadow`) takes neither the material
    /// nor the normal and surface streams. A draw of the same material and mesh slab as the
    /// draw before it binds nothing (#197); otherwise the pass leaves out what it has bound
    /// already (#221), such as the position stream and indices of a slab an opaque caster's
    /// shadow bound before a masked one's, or the frame group a pass part had.
    fn draw(
        &self,
        pass: &mut TrackedPass<'_, 'a, '_>,
        pipelines: &'a LazyPipelines,
        draws: Range<usize>,
        phases: Range<Phase>,
        shadow: bool,
        index: impl Fn(&Draw) -> usize,
    ) {
        self.draw_kept(
            pass,
            pipelines,
            draws,
            |_, d| phases.contains(&d.phase),
            shadow,
            index,
            |_| None,
        );
    }

    /// [`Self::draw`] of the draws `keep(i, d)` keeps, `i` being the draw's place in the
    /// viewport's draws; one with a `query(i)` counts its samples in that occlusion query
    /// (#357), an empty one while its pipeline is still compiling.
    #[allow(clippy::too_many_arguments)]
    fn draw_kept(
        &self,
        pass: &mut TrackedPass<'_, 'a, '_>,
        pipelines: &'a LazyPipelines,
        draws: Range<usize>,
        keep: impl Fn(usize, &Draw) -> bool,
        shadow: bool,
        index: impl Fn(&Draw) -> usize,
        query: impl Fn(usize) -> Option<u32>,
    ) {
        let world = self.world;
        pass.bind_group(0, Some(self.frame_group), &[]);
        let (mut pipeline_bound, mut material_bound) = (None, None);
        // The mesh slab whose buffers are bound, and whether all its streams are.
        let mut slab_bound = None;
        // The last variant found still compiling in the background (#322).
        let mut compiling = None;
        for (i, d) in draws
            .clone()
            .zip(&self.viewport.draws[draws])
            .filter(|(i, d)| keep(*i, d))
        {
            let query = query(i);
            if let Some(q) = query {
                pass.raw().begin_occlusion_query(q);
            }
            let pipeline = index(d);
            if pipeline_bound != Some(pipeline) {
                // Still compiling in the background (#322): drawn from the frame it is ready.
                let ready = if compiling == Some(pipeline) {
                    None
                } else {
                    pipelines.ready(pipeline, self.asynchronous)
                };
                let Some(ready) = ready else {
                    compiling = Some(pipeline);
                    pass.left_out();
                    if query.is_some() {
                        pass.raw().end_occlusion_query();
                    }
                    continue;
                };
                pass.pipeline(ready);
                pipeline_bound = Some(pipeline);
            }
            let surface = !shadow || self.shadow_reads_material(d);
            if surface && material_bound != Some(d.material) {
                pass.bind_group(2, Some(&world.material(d.material).group), &[]);
                material_bound = Some(d.material);
            }
            let at = world.mesh(d.mesh).at;
            bind_slab(pass, world, at.slab, surface, &mut slab_bound);
            match (d.cut, &self.viewport.gpu_cut, d.gpu, self.indirect) {
                // A GPU-selected cut: the draws its compute pass counted.
                (Some(cut), Some(gpu), ..) => pass.multi_draw_indexed_indirect_count(
                    gpu.args_buffer(),
                    u64::from(cut.args) * gpu_culling::INDIRECT_STRIDE,
                    gpu.counts_buffer(),
                    u64::from(cut.count) * 4,
                    cut.max,
                ),
                (_, _, Some(slot), Some(buffer)) => pass
                    .draw_indexed_indirect(buffer, u64::from(slot) * gpu_culling::INDIRECT_STRIDE),
                _ => {
                    let indices = d.indices(world);
                    pass.draw_indexed(
                        at.first_index + indices.start..at.first_index + indices.end,
                        at.base_vertex as i32,
                        d.instances.clone(),
                    );
                }
            }
            if query.is_some() {
                pass.raw().end_occlusion_query();
            }
        }
    }

    /// Records the main pass's opaque and alpha-masked draws with `pipelines[index(d, part)]`
    /// (#327): the masked ones cut out into the depth alone, then the opaque ones as they are,
    /// then the masked ones cut out again and shaded where the depth kept is theirs. Each sample
    /// of a cut-out is shaded once whichever cards were drawn first, and opaque fragments behind
    /// cut-outs are not shaded at all. With `statistics`, the depth prepass counts into its query
    /// 2; query 0 is left open for the rest of the part.
    fn draw_opaque(
        &self,
        pass: &mut TrackedPass<'_, 'a, '_>,
        pipelines: &'a LazyPipelines,
        index: impl Fn(&Draw, Masked) -> usize,
        statistics: Option<&wgpu::QuerySet>,
    ) {
        // A masked draw records both parts or, while either pipeline is still compiling in the
        // background (#322), neither: its depth alone would hide what is behind it. Decided once
        // for both parts, since natively a pipeline worker can finish one in between (#335).
        let draws = self.viewport.main_draws.clone();
        let compiling: Vec<bool> = if self.asynchronous {
            self.viewport.draws[draws.clone()]
                .iter()
                .map(|d| {
                    d.phase == Phase::Mask
                        && ![Masked::Depth, Masked::Shade]
                            .into_iter()
                            .all(|part| pipelines.ready(index(d, part), true).is_some())
                })
                .collect()
        } else {
            Vec::new()
        };
        for _ in compiling.iter().filter(|c| **c) {
            pass.left_out();
        }
        let both_ready = |i: usize| !compiling.get(i - draws.start).copied().unwrap_or(false);
        // The grass scatter's lists (#368), masked alike.
        let scatter = self
            .viewport
            .grass
            .as_ref()
            .and_then(|g| g.scatter.as_ref())
            .filter(|s| s.active());
        let scatter_ready: Vec<bool> = scatter.map_or_else(Vec::new, |s| {
            s.draws
                .iter()
                .map(|d| {
                    [Masked::Depth, Masked::Shade]
                        .into_iter()
                        .all(|part| pipelines.ready(index(d, part), self.asynchronous).is_some())
                })
                .collect()
        });
        for _ in scatter_ready.iter().filter(|r| !**r) {
            pass.left_out();
        }
        if let Some(q) = statistics {
            pass.raw().begin_pipeline_statistics_query(q, 2);
        }
        self.draw_kept(
            pass,
            pipelines,
            draws.clone(),
            |i, d| d.phase == Phase::Mask && both_ready(i) && !self.depth_offset(d),
            false,
            |d| index(d, Masked::Depth),
            |_| None,
        );
        if let Some(s) = scatter {
            let depth_part: Vec<bool> = scatter_ready
                .iter()
                .zip(&s.draws)
                .map(|(ready, d)| *ready && !self.depth_offset(d))
                .collect();
            draw_scatter(pass, self.world, s, pipelines, &depth_part, |d| {
                index(d, Masked::Depth)
            });
        }
        if let Some(q) = statistics {
            pass.raw().end_pipeline_statistics_query();
            pass.raw().begin_pipeline_statistics_query(q, 0);
        }
        self.draw_kept(
            pass,
            pipelines,
            draws.clone(),
            |i, d| d.phase < Phase::Water && both_ready(i),
            false,
            |d| index(d, Masked::Shade),
            |_| None,
        );
        if let Some(s) = scatter {
            draw_scatter(pass, self.world, s, pipelines, &scatter_ready, |d| {
                index(d, Masked::Shade)
            });
        }
    }
}

/// Binds the vertex streams and indices of mesh slab `slab` unless they are bound (`bound`: the
/// slab and whether all its streams are): positions, and with `surface` the normal, surface and
/// second UV streams (#337) a shadow caster does not read; a skin's joints.
fn bind_slab<'a>(
    pass: &mut TrackedPass<'_, 'a, '_>,
    world: &'a World,
    slab: u32,
    surface: bool,
    bound: &mut Option<(u32, bool)>,
) {
    if *bound == Some((slab, true)) || *bound == Some((slab, surface)) {
        return;
    }
    let s = world.mesh_pool.slab(slab);
    pass.vertex_buffer(0, s.positions.slice(..));
    if surface {
        pass.vertex_buffer(1, s.normals.slice(..));
        pass.vertex_buffer(2, s.surface.slice(..));
    }
    if let Some(skin) = &s.skin {
        pass.vertex_buffer(3, skin.slice(..));
    }
    // The second UV set (#337); opaque casters' shadows do not read it.
    if let Some(uv1) = s.uv1.as_ref().filter(|_| surface) {
        pass.vertex_buffer(4, uv1.slice(..));
    }
    // The second surface mask (#549); shadows do not read it.
    if let Some(mask1) = s.mask1.as_ref().filter(|_| surface) {
        pass.vertex_buffer(5, mask1.slice(..));
    }
    pass.index_buffer(s.indices.slice(..), s.index_format);
    *bound = Some((slab, surface));
}

/// The grass scatter's lists (#368) whose pipelines are `ready`, each with `pipelines[index(d)]`
/// and the frame group of its own (the scatter's rows, the list's indices), drawn indirectly.
fn draw_scatter<'a>(
    pass: &mut TrackedPass<'_, 'a, '_>,
    world: &'a World,
    scatter: &'a super::scatter::ScatterFrame,
    pipelines: &'a LazyPipelines,
    ready: &[bool],
    index: impl Fn(&Draw) -> usize,
) {
    let (mut material_bound, mut slab_bound) = (None, None);
    for (k, d) in scatter.draws.iter().enumerate() {
        let Some(pipeline) = ready[k].then(|| pipelines.ready(index(d), true)).flatten() else {
            continue;
        };
        pass.pipeline(pipeline);
        pass.bind_group(0, Some(&scatter.draw_groups[k]), &[]);
        if material_bound != Some(d.material) {
            pass.bind_group(2, Some(&world.material(d.material).group), &[]);
            material_bound = Some(d.material);
        }
        bind_slab(
            pass,
            world,
            world.mesh(d.mesh).at.slab,
            true,
            &mut slab_bound,
        );
        let (buffer, offset) = scatter.args(k as u32);
        pass.draw_indexed_indirect(buffer, offset);
    }
}

impl Renderer {
    /// Records the frame last prepared into `viewport`, ending in `target`: a view of the colour
    /// format the renderer was created with, `viewport`-sized, fully overwritten, overlay
    /// quads included. Draw other UI into `target` afterwards (`LoadOp::Load`).
    ///
    /// Returns what it recorded into the render passes: their draws and state calls, and the
    /// state calls it left out because the pass had that state bound already.
    pub fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        viewport: &Viewport,
        world: &World,
        target: &wgpu::TextureView,
        timestamps: Option<FrameTimestamps<'_>>,
    ) -> EncodeWork {
        let mut work = EncodeWork::default();
        let scene = SceneDraws {
            viewport,
            world,
            frame_group: viewport
                .frame_group
                .as_ref()
                .expect("Renderer::prepare before encode"),
            indirect: viewport
                .gpu_culling
                .as_ref()
                .map(GpuCulling::indirect_buffer),
            asynchronous: self.async_pipelines(),
        };
        let stamps = Stamps {
            query_set: timestamps.as_ref().map(|t| t.query_set),
            next: timestamps.as_ref().map_or(0, |t| t.first).into(),
        };
        if let Some(sky) = &viewport.sky {
            sky.encode_luts(encoder, self.sky(), &stamps);
        }
        if let Some(gpu) = &viewport.gpu_culling {
            gpu.encode(encoder, &stamps);
        }
        if let Some(gpu) = &viewport.gpu_cut {
            gpu.encode(encoder, &stamps);
        }
        // The grass placement (#298): this frame's blades into the near and far lists.
        // And the scatter's plants (#368).
        if let Some(g) = viewport.grass.as_ref().filter(|g| g.places()) {
            g.encode_place(encoder, self, &stamps);
        }
        let grass = viewport.grass.as_ref().filter(|g| g.active());

        for shadow in &viewport.shadow_passes {
            let maps = if shadow.point {
                &viewport.point_shadows
            } else {
                &viewport.directional_shadows
            };
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &maps.layer_views[shadow.layer as usize],
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: stamps.render(),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            let mut pass = TrackedPass::new(pass, &mut work);
            pass.bind_group(
                1,
                viewport.shadow_view_group.as_ref(),
                &[shadow.view * SHADOW_VIEW_STRIDE as u32],
            );
            scene.draw(
                &mut pass,
                &self.shadow_pipelines,
                shadow.draws.clone(),
                Phase::Opaque..Phase::End,
                true,
                |d: &Draw| {
                    shadow_pipeline_index(
                        d.vertex,
                        shadow.local,
                        d.face,
                        scene.shadow_reads_material(d),
                    )
                },
            );
        }
        viewport
            .frame_encoded
            .store(true, std::sync::atomic::Ordering::Relaxed);

        // Screen-space ambient occlusion (#232): the camera's opaque and alpha-masked draws into
        // a single-sampled depth and normal prepass, or the main pass's depth the previous frame
        // stored (#301), then the compute passes that turn it into the AO texture the main pass
        // reads.
        if let Some(ssao) = viewport.ssao.as_ref().filter(|s| s.runs()) {
            if let Some(pass) = ssao.begin_prepass(encoder, &stamps) {
                let p = self.ssao_pipelines();
                let mut pass = TrackedPass::new(pass, &mut work);
                pass.bind_group(1, Some(&p.empty_group), &[]);
                scene.draw(
                    &mut pass,
                    &p.prepass,
                    viewport.main_draws.clone(),
                    Phase::Opaque..Phase::Water,
                    false,
                    |d: &Draw| {
                        prepass_index(
                            d.vertex,
                            d.face,
                            d.phase == Phase::Mask,
                            scene.depth_offset(d),
                        )
                    },
                );
            }
            ssao.encode_compute(encoder, self, &stamps);
        }

        // The mist grid (#301): the height fog's mist volumes once per tile, before any pass
        // that fogs.
        if let Some(grid) = &viewport.mist_grid {
            grid.encode(encoder, self, &stamps);
        }

        // Water reflections (#228): the opaque and alpha-masked draws of each plane's mirrored
        // view into its layer, with the lit pass's lighting through the per-fragment loop; the
        // mirror flips the winding, so each draw takes its other face variant.
        if let Some(r) = &viewport.reflections {
            let p = self.reflection_pipelines();
            for (k, plane) in r.planes.iter().enumerate() {
                let pass = r.begin_pass(encoder, k, stamps.render());
                let mut pass = TrackedPass::new(pass, &mut work);
                let mirrored = SceneDraws {
                    frame_group: r.frame_groups[k].as_ref().expect("prepared"),
                    indirect: None,
                    ..scene
                };
                bind_lighting(&mut pass, viewport.lighting_group.as_ref(), None);
                mirrored.draw(
                    &mut pass,
                    &p.lit,
                    plane.draws.clone(),
                    Phase::Opaque..Phase::Water,
                    false,
                    // Single-sampled: alpha-to-coverage materials cut out like masked ones.
                    |d: &Draw| {
                        lit_pipeline_index(
                            d.vertex,
                            d.face ^ 1,
                            d.phase,
                            false,
                            Masked::Whole,
                            scene.depth_offset(d),
                        )
                    },
                );
                drop(pass);
                // With a sky, its aerial perspective over the mirrored scene (#272), as the sky
                // pass puts it over the opaque scene the camera sees.
                if viewport.sky.is_some() {
                    let pass = r.begin_haze_pass(encoder, k, stamps.render());
                    let group = r.haze_group.as_ref().expect("prepared with the sky");
                    crate::sky::SkyTargets::draw_reflection_haze(
                        &mut TrackedPass::new(pass, &mut work),
                        self.sky(),
                        group,
                    );
                }
            }
        }

        // The main pass. With a sky it is split like Bevy's: opaque and alpha-masked draws, the
        // sky over them (reading their depth), then the blended draws. Visible water (#200) adds
        // a part before the blended draws that reads the opaque scene's depth and, resolved once
        // the opaque draws and the sky are done, its colour.
        let targets = &viewport.targets;
        // The light shafts (#279) read the scene depth after the main pass, the ambient
        // occlusion from the main pass's depth (#301) at the start of the next frame.
        let keep_depth = viewport.shafts.is_some()
            // The temporal anti-aliasing resolve reads it after the main pass (#356).
            || viewport.taa.is_some()
            || viewport
                .ssao
                .as_ref()
                .is_some_and(super::ssao::SsaoTargets::reads_main_depth);
        let part = |label, clear, depth, resolve| MainPass {
            label,
            clear,
            depth,
            resolve,
            read_only_depth: false,
            keep_depth,
            occlusion: None,
            motion: false,
        };
        // Soft emitters read the scene depth, so all particles then move into a pass of their
        // own after the main pass's last part, which no longer resolves.
        let soft = viewport.particles.soft();
        let last = if soft { Resolve::Keep } else { Resolve::Hdr };
        let clear_color = viewport.clear_color;
        let lit_index = |d: &Draw, masked: Masked| {
            let coverage = d.phase == Phase::Mask
                && world.material(d.material).material.alpha_mode == AlphaMode::AlphaToCoverage;
            lit_pipeline_index(
                d.vertex,
                d.face,
                d.phase,
                coverage,
                masked,
                scene.depth_offset(d),
            )
        };
        // Blended draws are never masked.
        let blended_index = |d: &Draw| lit_index(d, Masked::Whole);
        let set = self.main_set(viewport);
        let (lit_pipelines, water_pipelines) = (&set.lit, &set.water);
        let cluster_group = viewport
            .clustered
            .as_ref()
            .map(|c| c.group.as_ref().expect("prepared"));
        let lighting_group = viewport.lighting_group.as_ref();
        let stats = viewport.fragment_statistics.as_ref();
        let water = viewport.water.as_ref();
        let underwater = viewport.underwater.as_ref();
        if !viewport.split_main_pass() {
            let pass = begin_main_pass(
                encoder,
                targets,
                clear_color,
                part("lit", true, true, last),
                stamps.render(),
            );
            let mut pass = TrackedPass::new(pass, &mut work);
            bind_lighting(&mut pass, lighting_group, cluster_group);
            scene.draw_opaque(&mut pass, lit_pipelines, lit_index, stats);
            // The grass blades (#298) between the opaque and masked draws and the blended.
            if let Some(g) = grass {
                draw_grass(
                    &mut pass,
                    g,
                    self,
                    scene.frame_group,
                    cluster_group,
                    viewport.main_targets(),
                );
            }
            if let Some(q) = stats {
                pass.raw().end_pipeline_statistics_query();
                pass.raw().begin_pipeline_statistics_query(q, 1);
            }
            scene.draw(
                &mut pass,
                lit_pipelines,
                viewport.main_draws.clone(),
                Phase::Water..Phase::End,
                false,
                blended_index,
            );
            if !soft {
                viewport.particles.draw(
                    &mut pass,
                    &self.particles,
                    world,
                    scene.frame_group,
                    lighting_group,
                    scene.asynchronous,
                );
            }
            if stats.is_some() {
                pass.raw().end_pipeline_statistics_query();
            }
        } else {
            // The colour behind the water: resolved after the opaque draws, the sky or the
            // underwater part, whichever is last.
            // Under temporal anti-aliasing the opaque scene also feeds its reactive mask (#356),
            // and the water reads it from there.
            let taa_snapshot = viewport
                .taa
                .as_ref()
                .filter(|t| t.snapshot)
                .and(targets.taa.as_ref());
            let snapshot = match (taa_snapshot, water) {
                (Some(t), _) => Resolve::Snapshot(&t.opaque_view, &t.opaque_texture),
                (None, Some(w)) => Resolve::Snapshot(&w.scene_color, &w.scene_color_texture),
                (None, None) => Resolve::Keep,
            };
            // The water draws counted for the reflections' planes (#301, #357).
            let counts = viewport
                .reflections
                .as_ref()
                .and_then(|r| r.occlusion.as_ref());
            let opaque_resolve = if viewport.sky.is_some() || underwater.is_some() {
                Resolve::Keep
            } else {
                snapshot
            };
            let pass = begin_main_pass(
                encoder,
                targets,
                clear_color,
                MainPass {
                    // Under temporal anti-aliasing its draws write their motion vectors (#356).
                    motion: viewport.taa.is_some(),
                    ..part("lit opaque", true, true, opaque_resolve)
                },
                stamps.render(),
            );
            let mut pass = TrackedPass::new(pass, &mut work);
            bind_lighting(&mut pass, lighting_group, cluster_group);
            scene.draw_opaque(&mut pass, lit_pipelines, lit_index, stats);
            if let Some(g) = grass {
                draw_grass(
                    &mut pass,
                    g,
                    self,
                    scene.frame_group,
                    cluster_group,
                    viewport.main_targets(),
                );
            }
            if stats.is_some() {
                pass.raw().end_pipeline_statistics_query();
            }
            drop(pass);
            copy_snapshot(encoder, targets, opaque_resolve);
            if let Some(sky) = &viewport.sky {
                let sky_resolve = if underwater.is_some() {
                    Resolve::Keep
                } else {
                    snapshot
                };
                let pass = begin_main_pass(
                    encoder,
                    targets,
                    clear_color,
                    part("render sky", false, false, sky_resolve),
                    stamps.render(),
                );
                sky.draw(
                    &mut TrackedPass::new(pass, &mut work),
                    self.sky(),
                    targets.samples,
                );
                copy_snapshot(encoder, targets, sky_resolve);
            }
            if let Some(u) = underwater {
                // The camera looks from inside the water volume (#230): the opaque scene and the
                // sky seen through the water per sample, plus its in-scattered light; the depth
                // attached read-only, as for the water part.
                let p = self.underwater_pipelines(targets.samples);
                let pass = begin_main_pass(
                    encoder,
                    targets,
                    clear_color,
                    MainPass {
                        label: "underwater",
                        clear: false,
                        depth: true,
                        resolve: snapshot,
                        read_only_depth: true,
                        keep_depth: false,
                        occlusion: None,
                        motion: false,
                    },
                    stamps.render(),
                );
                let mut pass = TrackedPass::new(pass, &mut work);
                pass.bind_group(0, Some(scene.frame_group), &[]);
                pass.bind_group(1, u.lighting_group.as_ref(), &[]);
                for pipeline in &p.draws {
                    pass.pipeline(pipeline);
                    pass.draw(0..3, 0..1);
                }
                drop(pass);
                copy_snapshot(encoder, targets, snapshot);
            }
            if let Some(w) = water {
                // Depth attached read-only, so the water also reads it as a texture.
                let pass = begin_main_pass(
                    encoder,
                    targets,
                    clear_color,
                    MainPass {
                        label: "water",
                        clear: false,
                        depth: true,
                        resolve: Resolve::Keep,
                        read_only_depth: true,
                        keep_depth: false,
                        // Each counted water draw's samples (#357).
                        occlusion: counts.and_then(|o| o.query_set()),
                        motion: false,
                    },
                    stamps.render(),
                );
                let mut pass = TrackedPass::new(pass, &mut work);
                bind_lighting(&mut pass, w.lighting_group.as_ref(), cluster_group);
                scene.draw_kept(
                    &mut pass,
                    water_pipelines,
                    viewport.main_draws.clone(),
                    |_, d| d.phase == Phase::Water,
                    false,
                    |d: &Draw| d.face,
                    |i| counts.and_then(|o| o.query(i)),
                );
            }
            if let Some(o) = counts {
                o.resolve(encoder);
            }
            let pass = begin_main_pass(
                encoder,
                targets,
                clear_color,
                part("lit transparent", false, true, last),
                stamps.render(),
            );
            let mut pass = TrackedPass::new(pass, &mut work);
            bind_lighting(&mut pass, lighting_group, cluster_group);
            if let Some(q) = stats {
                pass.raw().begin_pipeline_statistics_query(q, 1);
            }
            scene.draw(
                &mut pass,
                lit_pipelines,
                viewport.main_draws.clone(),
                Phase::Blend..Phase::End,
                false,
                blended_index,
            );
            if !soft {
                viewport.particles.draw(
                    &mut pass,
                    &self.particles,
                    world,
                    scene.frame_group,
                    lighting_group,
                    scene.asynchronous,
                );
            }
            if stats.is_some() {
                pass.raw().end_pipeline_statistics_query();
            }
        }

        if soft {
            let pass = begin_main_pass(
                encoder,
                targets,
                clear_color,
                MainPass {
                    label: "particles",
                    clear: false,
                    depth: true,
                    resolve: Resolve::Hdr,
                    read_only_depth: true,
                    keep_depth: false,
                    occlusion: None,
                    motion: false,
                },
                stamps.render(),
            );
            viewport.particles.draw(
                &mut TrackedPass::new(pass, &mut work),
                &self.particles,
                world,
                scene.frame_group,
                lighting_group,
                scene.asynchronous,
            );
        }
        // Light shafts (#279) into the resolved frame, before temporal anti-aliasing and bloom.
        if let Some(s) = &viewport.shafts {
            s.encode(
                encoder,
                self,
                scene.frame_group,
                targets.scene_view(),
                &stamps,
                &mut work,
            );
        }
        // Temporal anti-aliasing (#356): the resolved frame blended into its history, into the
        // HDR frame bloom and tone mapping read.
        if let Some(t) = &viewport.taa {
            t.encode(encoder, self, targets, &stamps, &mut work);
        }
        // HDR bloom (#233) into the resolved frame, before tone mapping and the overlay.
        if let Some(bloom) = &viewport.bloom {
            bloom.encode(encoder, self, &targets.hdr_view, &stamps, &mut work);
        }
        let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("tonemap"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &targets.post_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: stamps.render(),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        let mut pass = TrackedPass::new(pass, &mut work);
        pass.pipeline(
            self.tonemap_pipelines
                .get(tonemap_index(viewport.tonemapping, targets.scaled)),
        );
        pass.bind_group(0, viewport.tonemap.as_ref().map(|(_, g)| g), &[]);
        pass.draw(0..3, 0..1);
        // The screen-space overlay over the tone-mapped frame, before the blit, like Bevy UI
        // over its main texture: blended in Rgba16Float, unexposed and not tone mapped.
        if !viewport.overlay_batches.is_empty() {
            pass.pipeline(&self.overlay_pipeline);
            pass.vertex_buffer(0, viewport.overlay_buffer.buffer.slice(..));
            // One draw per run of quads with the same image, in list order.
            for batch in &viewport.overlay_batches {
                pass.bind_group(0, Some(world.particle_texture(batch.texture)), &[]);
                pass.draw(0..4, batch.instances.clone());
            }
        }
        drop(pass);

        let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("blit"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: stamps.render(),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        let mut pass = TrackedPass::new(pass, &mut work);
        pass.pipeline(&self.blit_pipeline);
        pass.bind_group(0, Some(&targets.blit_group), &[]);
        pass.draw(0..3, 0..1);
        drop(pass);
        work
    }
}

/// The grass blades (#298) in the main pass's opaque part, after its opaque and masked draws:
/// the lighting stays bound, the frame group is bound again in case no draw came before, and the
/// grass binds its own group 2 (the next draw's material rebinds it) and its trample map's group
/// 3 (#590), after which the clustered light assignment's `clusters` are bound again for the
/// draws after it.
fn draw_grass<'r>(
    pass: &mut TrackedPass<'_, 'r, '_>,
    grass: &'r super::grass::GrassFrame,
    renderer: &'r Renderer,
    frame_group: &'r wgpu::BindGroup,
    clusters: Option<&'r wgpu::BindGroup>,
    targets: super::MainTargets,
) {
    pass.bind_group(0, Some(frame_group), &[]);
    grass.draw(pass, renderer, targets);
    if clusters.is_some() {
        pass.bind_group(3, clusters, &[]);
    }
}

/// Binds the main pass's lighting group, and with clustered light assignment its clusters.
fn bind_lighting<'r>(
    pass: &mut TrackedPass<'_, 'r, '_>,
    lighting: Option<&'r wgpu::BindGroup>,
    clusters: Option<&'r wgpu::BindGroup>,
) {
    pass.bind_group(1, lighting, &[]);
    if clusters.is_some() {
        pass.bind_group(3, clusters, &[]);
    }
}

/// Where a main-pass part resolves its MSAA colour.
#[derive(Clone, Copy)]
enum Resolve<'a> {
    /// Nowhere: the MSAA targets are stored for the next part.
    Keep,
    /// Into the HDR frame, discarding the MSAA targets (the main pass's last part).
    Hdr,
    /// Into this view of this texture, storing the MSAA targets too: the scene colour behind the
    /// water. A single-sampled main pass, which draws into the HDR frame itself, copies it there
    /// once the part ends (`copy_snapshot`).
    Snapshot(&'a wgpu::TextureView, &'a wgpu::Texture),
}

/// After a main-pass part that ended in `resolve`: a single-sampled main pass copies the HDR frame
/// into a snapshot, which a multisampled one resolved into already.
fn copy_snapshot(encoder: &mut wgpu::CommandEncoder, targets: &Targets, resolve: Resolve<'_>) {
    if let (None, Resolve::Snapshot(_, texture)) = (&targets.msaa_view, resolve) {
        let scene = targets.scene_texture();
        encoder.copy_texture_to_texture(
            scene.as_image_copy(),
            texture.as_image_copy(),
            scene.size(),
        );
    }
}

/// How one part of the main pass treats the MSAA colour and depth targets.
struct MainPass<'a> {
    label: &'static str,
    /// Clear colour and depth (else load them).
    clear: bool,
    /// Attach the depth target.
    depth: bool,
    resolve: Resolve<'a>,
    /// Attach the depth target read-only, so the pass can also read it as a texture (the
    /// particle pass of soft emitters, the water part).
    read_only_depth: bool,
    /// Store the depth even when resolving into the HDR frame (the light shafts read it, and
    /// the next frame's ambient occlusion from the main pass's depth, #301).
    keep_depth: bool,
    /// The occlusion queries the water reflections' planes are counted into (#301).
    occlusion: Option<&'a wgpu::QuerySet>,
    /// Attach temporal anti-aliasing's motion vectors (the opaque part, #356): cleared with the
    /// colour, stored.
    motion: bool,
}

fn begin_main_pass<'a>(
    encoder: &'a mut wgpu::CommandEncoder,
    targets: &'a Targets,
    clear_color: wgpu::Color,
    p: MainPass<'a>,
    timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'a>>,
) -> wgpu::RenderPass<'a> {
    let store = if matches!(p.resolve, Resolve::Hdr) {
        wgpu::StoreOp::Discard
    } else {
        wgpu::StoreOp::Store
    };
    // Single-sampled (#356), the parts draw into the HDR frame (temporal anti-aliasing's scene
    // texture under it) and resolve nothing.
    let (view, resolve_target, color_store) = match &targets.msaa_view {
        Some(msaa) => (
            msaa,
            match p.resolve {
                Resolve::Keep => None,
                Resolve::Hdr => Some(targets.scene_view()),
                Resolve::Snapshot(view, _) => Some(view),
            },
            store,
        ),
        None => (targets.scene_view(), None, wgpu::StoreOp::Store),
    };
    let motion =
        targets
            .taa
            .as_ref()
            .filter(|_| p.motion)
            .map(|t| wgpu::RenderPassColorAttachment {
                view: &t.motion_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: if p.clear {
                        wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)
                    } else {
                        wgpu::LoadOp::Load
                    },
                    store: wgpu::StoreOp::Store,
                },
            });
    let has_motion = motion.is_some();
    let attachments = [
        Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target,
            ops: wgpu::Operations {
                load: if p.clear {
                    wgpu::LoadOp::Clear(clear_color)
                } else {
                    wgpu::LoadOp::Load
                },
                store: color_store,
            },
        }),
        motion,
    ];
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(p.label),
        // A colour attachment, and the motion vectors only where they are attached.
        color_attachments: &attachments[..1 + usize::from(has_motion)],
        depth_stencil_attachment: p.depth.then_some(wgpu::RenderPassDepthStencilAttachment {
            view: &targets.depth_view,
            depth_ops: (!p.read_only_depth).then_some(wgpu::Operations {
                load: if p.clear {
                    wgpu::LoadOp::Clear(0.0)
                } else {
                    wgpu::LoadOp::Load
                },
                store: if p.keep_depth {
                    wgpu::StoreOp::Store
                } else {
                    store
                },
            }),
            stencil_ops: None,
        }),
        timestamp_writes,
        occlusion_query_set: p.occlusion,
        multiview_mask: None,
    })
}

#[cfg(test)]
mod tests {
    use super::super::bindings::SKIP;
    use crate::{
        headless::Headless,
        material::{AlphaMode, StandardMaterial},
        mesh::{MeshData, Shape},
        particles::*,
        renderer::{EncodeWork, Viewport},
        scene::*,
        world::{Instance, World},
    };
    use glam::{Mat4, Vec2, Vec3, Vec4};

    /// Encodes the frame last prepared into `viewport` once more, for what it recorded.
    fn encode(gpu: &Headless, viewport: &Viewport, world: &World) -> EncodeWork {
        let (width, height) = viewport.size();
        let view = gpu
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: crate::headless::COLOR_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let work = gpu
            .renderer()
            .encode(&mut encoder, viewport, world, &view, None);
        gpu.queue.submit([encoder.finish()]);
        work
    }

    /// Every draw path in one frame: opaque, alpha-masked and blended casters of shared mesh
    /// slabs, unskinned and skinned (two meshes of each), a sun's cascades and a point light's
    /// cube faces, and a lit particle emitter in the main pass. Leaving out the state calls a
    /// pass has bound already (#221) changes no pixel and no draw.
    #[test]
    fn leaving_out_bound_state_changes_no_draw_and_no_pixel() {
        let gpu = Headless::new().expect("a wgpu adapter");
        let mut world = World::new(gpu.renderer());
        let cube = MeshData::shape(Shape::Cuboid(Vec3::splat(0.8)));
        let mut skinned = MeshData::shape(Shape::Sphere {
            radius: 0.5,
            sectors: 12,
            stacks: 8,
        });
        skinned.joints = vec![[1, 0, 0, 0]; skinned.positions.len()];
        skinned.weights = vec![Vec4::X; skinned.positions.len()];
        let meshes = [
            world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(12.0)))),
            world.add_mesh(&cube),
            world.add_mesh(&skinned),
            world.add_mesh(&skinned),
        ];
        let material = |alpha_mode, alpha: f32| StandardMaterial {
            base_color: Vec4::new(0.8, 0.6, 0.4, alpha),
            alpha_mode,
            ..StandardMaterial::default()
        };
        let materials = [
            world.add_material(&material(AlphaMode::Opaque, 1.0)),
            world.add_material(&material(AlphaMode::Mask(0.5), 0.8)),
            world.add_material(&material(AlphaMode::Blend, 0.5)),
            world.add_material(&material(AlphaMode::Mask(0.4), 0.8)),
        ];
        let skin = world.add_skin(&[Mat4::IDENTITY, Mat4::from_translation(Vec3::Y * 0.3)]);
        let mut instances = vec![Instance {
            mesh: meshes[0],
            material: materials[0],
            world_from_local: Mat4::IDENTITY,
            skin: None,
            shadow: Default::default(),
            appearance: Default::default(),
            previous_world_from_local: None,
        }];
        // (mesh, material): within a phase, draws go by material, then mesh. Each shadow pass
        // ends its opaque casters with a skinned mesh's and starts its masked ones with another
        // of the same slab; the main pass changes slab and kind back and forth.
        let pairs = [(1, 0), (1, 2), (2, 0), (3, 1), (2, 2), (3, 0), (1, 3)];
        for (i, (mesh, material)) in pairs.into_iter().enumerate() {
            let (mesh, x) = (meshes[mesh], i as f32 - 3.0);
            instances.push(Instance {
                mesh,
                material: materials[material],
                world_from_local: Mat4::from_translation(Vec3::new(x, 0.6, (i % 2) as f32)),
                skin: (mesh != meshes[1]).then_some(skin),
                shadow: Default::default(),
                appearance: Default::default(),
                previous_world_from_local: None,
            });
        }
        world.add_emitter(&Emitter {
            capacity: 32,
            spawner: Spawner::once(32.0),
            seed: 5,
            init: vec![
                InitModifier::PositionSphere {
                    center: Vec3::new(0.0, 1.5, 0.0),
                    radius: 0.6,
                    dimension: ShapeDimension::Volume,
                },
                InitModifier::Lifetime(Value::Const(10.0)),
                InitModifier::Size(Value::Const(0.15)),
                InitModifier::Color(Value::Const(Vec4::new(1.0, 1.0, 1.0, 0.7))),
            ],
            accel: Vec3::ZERO,
            size_over_life: None,
            color_over_life: None,
            orient: Orient::CameraPlane,
            texture: None,
            roundness: 0.0,
            depth_fade: 0.0,
            blend: ParticleBlend::Alpha,
            lighting: Some(ParticleLighting {
                perceptual_roughness: 0.8,
                metallic: 0.0,
                reflectance: 0.5,
            }),
            fog: false,
            active: true,
            cosmetic: false,
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        world.step_particles(&mut encoder, 1.0 / 64.0, None);
        gpu.queue.submit([encoder.finish()]);
        let scene = Scene {
            camera: Camera {
                eye: Vec3::new(0.0, 4.0, 7.0),
                target: Vec3::ZERO,
                fov_y: 45f32.to_radians(),
                near: 0.1,
                ev100: 10.0,
                shadow_filter: ShadowFilter::Gaussian,
                tonemapping: Tonemapping::default(),
            },
            clear_color: Vec3::new(0.1, 0.2, 0.4),
            sun: Some(Sun {
                direction: Vec3::new(0.3, -1.0, -0.4),
                color: Vec3::ONE,
                illuminance: 10_000.0,
                shadows: Some(SunShadows::default()),
            }),
            moon: None,
            sky: None,
            ambient: Ambient {
                color: Vec3::ONE,
                brightness: 200.0,
            },
            point_lights: vec![PointLight {
                position: Vec3::new(1.0, 3.0, 1.0),
                range: 15.0,
                shadows: Some(LightShadows::POINT),
                ..PointLight::default()
            }],
            spot_lights: Vec::new(),
            shadow_maps: ShadowMapSizes::default(),
            environment: None,
            fog: None,
            overlay: Vec::new(),
            time: 0.0,
        };
        let mut viewport = Viewport::new(gpu.renderer(), 96, 64);
        let mut run = |skip: bool| {
            SKIP.set(skip);
            let frame = gpu
                .render(&mut viewport, &world, &scene, &instances)
                .expect("a frame");
            let work = encode(&gpu, &viewport, &world);
            SKIP.set(true);
            (frame.rgba, work)
        };
        let (all, every_call) = run(false);
        let (left_out, fewer_calls) = run(true);
        let colours: std::collections::HashSet<_> = all.chunks(4).collect();
        assert!(
            colours.len() > 100,
            "a lit scene: {} colours",
            colours.len()
        );
        assert!(all == left_out, "the same image");
        assert_eq!(every_call.skipped.total(), 0);
        assert_eq!(fewer_calls.draws, every_call.draws);
        assert_eq!(fewer_calls.passes, every_call.passes);
        assert_eq!(
            fewer_calls.set.total() + fewer_calls.skipped.total(),
            every_call.set.total()
        );
        // A masked caster after an opaque one of the same slab keeps its positions, skin and
        // indices bound; the particles keep the main pass's frame and lighting groups.
        assert!(fewer_calls.skipped.vertex_buffers > 0, "{fewer_calls:?}");
        assert!(fewer_calls.skipped.index_buffers > 0, "{fewer_calls:?}");
        assert!(fewer_calls.skipped.bind_groups >= 2, "{fewer_calls:?}");
    }
}
