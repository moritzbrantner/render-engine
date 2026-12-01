//! Records a prepared frame's passes into the consumer's encoder.

use super::{
    Renderer, gpu_culling,
    gpu_culling::GpuCulling,
    pipelines::{lit_pipeline_index, shadow_pipeline_index, tonemap_index},
    viewport::{Draw, Phase, SHADOW_VIEW_STRIDE, Targets, Viewport},
};
use crate::world::World;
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
    fn pair(&self) -> Option<(&'a wgpu::QuerySet, u32)> {
        self.query_set.map(|q| {
            let i = self.next.get();
            self.next.set(i + 2);
            (q, i)
        })
    }

    fn render(&self) -> Option<wgpu::RenderPassTimestampWrites<'a>> {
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

impl Renderer {
    /// Records the frame last prepared into `viewport`, ending in `target`: a view of the colour
    /// format the renderer was created with, `viewport`-sized, fully overwritten, overlay
    /// quads included. Draw other UI into `target` afterwards (`LoadOp::Load`).
    pub fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        viewport: &Viewport,
        world: &World,
        target: &wgpu::TextureView,
        timestamps: Option<FrameTimestamps<'_>>,
    ) {
        let frame_group = viewport
            .frame_group
            .as_ref()
            .expect("Renderer::prepare before encode");
        let indirect = viewport
            .gpu_culling
            .as_ref()
            .map(GpuCulling::indirect_buffer);
        // Each draw sets only what changed since the last one and what its pipeline reads (#174):
        // an opaque caster's shadow pipeline (`shadow`) takes neither the material nor the normal
        // and surface streams.
        let draw = |pass: &mut wgpu::RenderPass<'_>,
                    pipelines: &[wgpu::RenderPipeline],
                    draws: Range<usize>,
                    phases: Range<Phase>,
                    shadow: bool,
                    index: &dyn Fn(&Draw) -> usize| {
            pass.set_bind_group(0, frame_group, &[]);
            let (mut pipeline_bound, mut material_bound) = (None, None);
            // The mesh slab whose buffers are bound, and whether all its streams are: meshes
            // sharing a slab draw one after another without binding anything (#197).
            let mut slab_bound = None;
            for d in viewport.draws[draws]
                .iter()
                .filter(|d| phases.contains(&d.phase))
            {
                let pipeline = index(d);
                if pipeline_bound != Some(pipeline) {
                    pass.set_pipeline(&pipelines[pipeline]);
                    pipeline_bound = Some(pipeline);
                }
                let surface = !shadow || d.phase != Phase::Opaque;
                if surface && material_bound != Some(d.material) {
                    pass.set_bind_group(2, &world.material(d.material).group, &[]);
                    material_bound = Some(d.material);
                }
                let at = world.mesh(d.mesh).at;
                if slab_bound != Some((at.slab, true)) && slab_bound != Some((at.slab, surface)) {
                    let slab = world.mesh_pool.slab(at.slab);
                    pass.set_vertex_buffer(0, slab.positions.slice(..));
                    if surface {
                        pass.set_vertex_buffer(1, slab.normals.slice(..));
                        pass.set_vertex_buffer(2, slab.surface.slice(..));
                    }
                    if let Some(skin) = &slab.skin {
                        pass.set_vertex_buffer(3, skin.slice(..));
                    }
                    pass.set_index_buffer(slab.indices.slice(..), wgpu::IndexFormat::Uint32);
                    slab_bound = Some((at.slab, surface));
                }
                match (d.cut, &viewport.gpu_cut, d.gpu, indirect) {
                    // A GPU-selected cut: the draws its compute pass counted.
                    (Some(cut), Some(gpu), ..) => pass.multi_draw_indexed_indirect_count(
                        gpu.args_buffer(),
                        u64::from(cut.args) * gpu_culling::INDIRECT_STRIDE,
                        gpu.counts_buffer(),
                        u64::from(cut.count) * 4,
                        cut.max,
                    ),
                    (_, _, Some(slot), Some(buffer)) => pass.draw_indexed_indirect(
                        buffer,
                        u64::from(slot) * gpu_culling::INDIRECT_STRIDE,
                    ),
                    _ => {
                        let indices = d.indices(world);
                        pass.draw_indexed(
                            at.first_index + indices.start..at.first_index + indices.end,
                            at.base_vertex as i32,
                            d.instances.clone(),
                        );
                    }
                }
            }
        };
        let stamps = Stamps {
            query_set: timestamps.as_ref().map(|t| t.query_set),
            next: timestamps.as_ref().map_or(0, |t| t.first).into(),
        };
        if let Some(sky) = &viewport.sky {
            sky.encode_luts(encoder, &self.sky, &stamps);
        }
        if let Some(gpu) = &viewport.gpu_culling {
            gpu.encode(encoder, &stamps);
        }
        if let Some(gpu) = &viewport.gpu_cut {
            gpu.encode(encoder, &stamps);
        }

        for shadow in &viewport.shadow_passes {
            let maps = if shadow.point {
                &viewport.point_shadows
            } else {
                &viewport.directional_shadows
            };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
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
            pass.set_bind_group(
                1,
                viewport.shadow_view_group.as_ref(),
                &[shadow.view * SHADOW_VIEW_STRIDE as u32],
            );
            draw(
                &mut pass,
                &self.shadow_pipelines,
                shadow.draws.clone(),
                Phase::Opaque..Phase::End,
                true,
                &|d: &Draw| {
                    shadow_pipeline_index(d.skinned, shadow.local, d.face, d.phase != Phase::Opaque)
                },
            );
        }

        // The main pass. With a sky it is split like Bevy's: opaque and alpha-masked draws, the
        // sky over them (reading their depth), then the blended draws. Visible water (#200) adds
        // a part before the blended draws that reads the opaque scene's depth and, resolved once
        // the opaque draws and the sky are done, its colour.
        let targets = &viewport.targets;
        let part = |label, clear, depth, resolve| MainPass {
            label,
            clear,
            depth,
            resolve,
            read_only_depth: false,
        };
        // Soft emitters read the scene depth, so all particles then move into a pass of their
        // own after the main pass's last part, which no longer resolves.
        let soft = viewport.particles.soft();
        let last = if soft { Resolve::Keep } else { Resolve::Hdr };
        let clear_color = viewport.clear_color;
        let lit_index = |d: &Draw| lit_pipeline_index(d.skinned, d.face, d.phase);
        let (lit_pipelines, water_pipelines, cluster_group) = match &viewport.clustered {
            Some(c) => (
                c.pipelines.as_slice(),
                c.water_pipelines.as_slice(),
                Some(c.group.as_ref().expect("prepared")),
            ),
            None => (
                self.lit_pipelines.as_slice(),
                self.water_pipelines.as_slice(),
                None,
            ),
        };
        let bind_lighting = |pass: &mut wgpu::RenderPass<'_>, group: Option<&wgpu::BindGroup>| {
            pass.set_bind_group(1, group, &[]);
            if let Some(group) = cluster_group {
                pass.set_bind_group(3, group, &[]);
            }
        };
        let lighting_group = viewport.lighting_group.as_ref();
        let stats = viewport.fragment_statistics.as_ref();
        let water = viewport.water.as_ref();
        if viewport.sky.is_none() && water.is_none() {
            let mut pass = begin_main_pass(
                encoder,
                targets,
                clear_color,
                part("lit", true, true, last),
                stamps.render(),
            );
            bind_lighting(&mut pass, lighting_group);
            if let Some(q) = stats {
                pass.begin_pipeline_statistics_query(q, 0);
            }
            draw(
                &mut pass,
                lit_pipelines,
                viewport.main_draws.clone(),
                Phase::Opaque..Phase::End,
                false,
                &lit_index,
            );
            if !soft {
                viewport.particles.draw(
                    &mut pass,
                    &self.particles,
                    world,
                    frame_group,
                    viewport.lighting_group.as_ref(),
                );
            }
            if stats.is_some() {
                pass.end_pipeline_statistics_query();
            }
        } else {
            // The colour behind the water: resolved after the opaque draws, or after the sky.
            let snapshot = water.map_or(Resolve::Keep, |w| Resolve::Snapshot(&w.scene_color));
            let mut pass = begin_main_pass(
                encoder,
                targets,
                clear_color,
                part(
                    "lit opaque",
                    true,
                    true,
                    if viewport.sky.is_some() {
                        Resolve::Keep
                    } else {
                        snapshot
                    },
                ),
                stamps.render(),
            );
            bind_lighting(&mut pass, lighting_group);
            if let Some(q) = stats {
                pass.begin_pipeline_statistics_query(q, 0);
            }
            draw(
                &mut pass,
                lit_pipelines,
                viewport.main_draws.clone(),
                Phase::Opaque..Phase::Water,
                false,
                &lit_index,
            );
            if stats.is_some() {
                pass.end_pipeline_statistics_query();
            }
            drop(pass);
            if let Some(sky) = &viewport.sky {
                let mut pass = begin_main_pass(
                    encoder,
                    targets,
                    clear_color,
                    part("render sky", false, false, snapshot),
                    stamps.render(),
                );
                sky.draw(&mut pass, &self.sky);
            }
            if let Some(w) = water {
                // Depth attached read-only, so the water also reads it as a texture.
                let mut pass = begin_main_pass(
                    encoder,
                    targets,
                    clear_color,
                    MainPass {
                        label: "water",
                        clear: false,
                        depth: true,
                        resolve: Resolve::Keep,
                        read_only_depth: true,
                    },
                    stamps.render(),
                );
                bind_lighting(&mut pass, w.lighting_group.as_ref());
                draw(
                    &mut pass,
                    water_pipelines,
                    viewport.main_draws.clone(),
                    Phase::Water..Phase::Blend,
                    false,
                    &|d: &Draw| d.face,
                );
            }
            let mut pass = begin_main_pass(
                encoder,
                targets,
                clear_color,
                part("lit transparent", false, true, last),
                stamps.render(),
            );
            bind_lighting(&mut pass, lighting_group);
            if let Some(q) = stats {
                pass.begin_pipeline_statistics_query(q, 1);
            }
            draw(
                &mut pass,
                lit_pipelines,
                viewport.main_draws.clone(),
                Phase::Blend..Phase::End,
                false,
                &lit_index,
            );
            if !soft {
                viewport.particles.draw(
                    &mut pass,
                    &self.particles,
                    world,
                    frame_group,
                    viewport.lighting_group.as_ref(),
                );
            }
            if stats.is_some() {
                pass.end_pipeline_statistics_query();
            }
        }

        if soft {
            let mut pass = begin_main_pass(
                encoder,
                targets,
                clear_color,
                MainPass {
                    label: "particles",
                    clear: false,
                    depth: true,
                    resolve: Resolve::Hdr,
                    read_only_depth: true,
                },
                stamps.render(),
            );
            viewport.particles.draw(
                &mut pass,
                &self.particles,
                world,
                frame_group,
                viewport.lighting_group.as_ref(),
            );
        }
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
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
        pass.set_pipeline(
            &self.tonemap_pipelines[tonemap_index(viewport.tonemapping, targets.scaled)],
        );
        pass.set_bind_group(0, viewport.tonemap.as_ref().map(|(_, g)| g), &[]);
        pass.draw(0..3, 0..1);
        // The screen-space overlay over the tone-mapped frame, before the blit, like Bevy UI
        // over its main texture: blended in Rgba16Float, unexposed and not tone mapped.
        if viewport.overlay_vertices > 0 {
            pass.set_pipeline(&self.overlay_pipeline);
            pass.set_vertex_buffer(0, viewport.overlay_buffer.buffer.slice(..));
            // One draw per run of quads with the same image, in list order.
            for batch in &viewport.overlay_batches {
                pass.set_bind_group(0, world.particle_texture(batch.texture), &[]);
                pass.draw(batch.vertices.clone(), 0..1);
            }
        }
        drop(pass);

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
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
        pass.set_pipeline(&self.blit_pipeline);
        pass.set_bind_group(0, &targets.blit_group, &[]);
        pass.draw(0..3, 0..1);
    }
}

/// Where a main-pass part resolves its MSAA colour.
#[derive(Clone, Copy)]
enum Resolve<'a> {
    /// Nowhere: the MSAA targets are stored for the next part.
    Keep,
    /// Into the HDR frame, discarding the MSAA targets (the main pass's last part).
    Hdr,
    /// Into this view, storing the MSAA targets too: the scene colour behind the water.
    Snapshot(&'a wgpu::TextureView),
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
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(p.label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: &targets.msaa_view,
            depth_slice: None,
            resolve_target: match p.resolve {
                Resolve::Keep => None,
                Resolve::Hdr => Some(&targets.hdr_view),
                Resolve::Snapshot(view) => Some(view),
            },
            ops: wgpu::Operations {
                load: if p.clear {
                    wgpu::LoadOp::Clear(clear_color)
                } else {
                    wgpu::LoadOp::Load
                },
                store,
            },
        })],
        depth_stencil_attachment: p.depth.then_some(wgpu::RenderPassDepthStencilAttachment {
            view: &targets.depth_view,
            depth_ops: (!p.read_only_depth).then_some(wgpu::Operations {
                load: if p.clear {
                    wgpu::LoadOp::Clear(0.0)
                } else {
                    wgpu::LoadOp::Load
                },
                store,
            }),
            stencil_ops: None,
        }),
        timestamp_writes,
        occlusion_query_set: None,
        multiview_mask: None,
    })
}
