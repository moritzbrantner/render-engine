//! Writes one frame's camera, lights and instances into a viewport.

use super::{
    Growable, HDR_FORMAT, Renderer,
    gpu::{FrameUniform, InstanceData},
    gpu_culling::{GpuCulling, GroupRow},
    gpu_cut::{self, CutBatch, CutCulled, CutFrame, GpuCut},
    grid::{Member, Side, ViewKind},
    lights::LocalLights,
    pipelines::{MaterialVariant, face_variant},
    projection::{look_at, looking_to, perspective_infinite_reverse},
    retained::{NO_PROXIES, Proxies, RetainedDraw, RetainedInstances},
    stagger::FrameCascade,
    textures::UploadedEnvironment,
    viewport::{
        CutDraw, Draw, DrawKey, OverlayBatch, OverlayInstance, Phase, PrepareWork,
        SHADOW_VIEW_STRIDE, ShadowArray, ShadowPass, Viewport, WaterTargets,
    },
};
use crate::{
    cull::{Frustum, Obb},
    mesh_pool::VertexKind,
    scene::{FogFalloff, MAX_CASCADES, OverlayQuad, Scene, ShadowFilter, Tonemapping},
    sky::SkyTargets,
    virtual_geometry::{CutView, VirtualGeometry},
    world::{Instance, MaterialId, MeshId, ShadowCasting, SkinId, World},
};
use bytemuck::Zeroable;
use glam::{Mat3, Mat4, UVec4, Vec2, Vec3, Vec4};
use std::{collections::HashMap, ops::Range};

impl Renderer {
    /// Writes one frame's camera, lights and instances into `viewport`. The frame draws the
    /// world's retained instances ([`World::add_instance`]) and `instances`, listed for this
    /// frame alone. Changed retained rows and each frame's listed rows upload in contiguous runs. Only buffers whose
    /// contents changed size are reallocated; meshes, textures and materials stay in `world`.
    pub fn prepare(
        &self,
        viewport: &mut Viewport,
        world: &World,
        scene: &Scene,
        instances: &[Instance],
    ) {
        let (device, queue) = (&self.device, &self.queue);
        viewport.work = PrepareWork::default();
        let aspect = viewport.width as f32 / viewport.height as f32;
        let cam = &scene.camera;
        let view_from_world = look_at(cam.eye, cam.target, cam.up);
        let unjittered_clip_from_view = perspective_infinite_reverse(cam.fov_y, aspect, cam.near);
        // Temporal anti-aliasing (#356) moves the projection by a sub-pixel offset each frame;
        // everything the camera draws sees it jittered, motion vectors measure without it.
        let clip_from_view = match &viewport.taa {
            Some(t) => super::taa::jitter_projection(
                unjittered_clip_from_view,
                t.jitter(viewport.render_scale),
                (viewport.render_width, viewport.render_height),
            ),
            None => unjittered_clip_from_view,
        };

        let shadows = scene.sun.and_then(|s| s.shadows.map(|cfg| (s, cfg)));
        let world_from_view = view_from_world.inverse();
        let cascade_count = shadows.map_or(0, |(_, cfg)| cfg.num_cascades);
        let lights = LocalLights::new(scene, cascade_count);
        // Like Bevy, spot maps share the sun's array (and its size), after the cascades.
        let directional_layers = (cascade_count + lights.spot_views.len()) as u32;
        let directional = if directional_layers > 0 {
            (scene.shadow_maps.directional, directional_layers)
        } else {
            (1, 1)
        };
        let replace_directional = (
            viewport.directional_shadows.size,
            viewport.directional_shadows.layers,
        ) != directional;
        // Bevy's fit for every cascade, each drawn every frame, unless the scene staggers them
        // (`SunShadows::cascade_update_intervals`); new maps hold nothing to keep.
        if replace_directional {
            viewport.staggered.reset();
        }
        // A frame prepared but never encoded drew no map: its fits describe none.
        let last_frame_encoded = viewport
            .frame_encoded
            .swap(false, std::sync::atomic::Ordering::Relaxed);
        if !last_frame_encoded {
            viewport.staggered.not_drawn();
        }
        let frame_cascades = match shadows {
            Some((sun, cfg)) => viewport.staggered.update(
                &cfg,
                scene.shadow_maps.directional,
                sun.direction,
                cam.fov_y,
                aspect,
                world_from_view,
                world.id(),
            ),
            None => {
                viewport.staggered.reset();
                Default::default()
            }
        };
        let min_caster_texels = shadows.map_or(0.0, |(_, cfg)| cfg.min_caster_texels);

        assert!(
            !(scene.environment.is_some()
                && scene.sky.is_some_and(|s| s.environment_intensity.is_some())),
            "a sky with environment light replaces Scene::environment; set one of them"
        );
        let (sky_lights, moon_first) = crate::sky::directional_lights(scene);
        let mut frame = frame_uniform(
            scene,
            clip_from_view * view_from_world,
            view_from_world,
            &frame_cascades,
            &lights,
            moon_first,
            viewport.water_effects,
        );
        if let Some(t) = &mut viewport.taa {
            t.begin_frame(
                &mut frame,
                world.id(),
                unjittered_clip_from_view * view_from_world,
                cam.eye,
                scene.time,
                viewport.render_scale,
            );
        }
        (frame.wind, frame.wind_gust) = crate::wind::frame_fields(viewport.wind);
        let fog = crate::height_fog::frame_fields(viewport.height_fog.as_ref());
        frame.height_fog_color = fog.color;
        frame.height_fog = fog.params;
        frame.height_fog_glow = fog.glow;
        frame.mist_count = UVec4::new(fog.count, 0, 0, 0);
        frame.mist = fog.volumes;
        // Cloud shadows (#374) on the scene's clock.
        let clouds =
            crate::cloud_shadows::frame_fields(viewport.cloud_shadows.as_ref(), scene.time);
        frame.clouds = clouds.params;
        frame.cloud_cover = clouds.cover;
        frame.cloud_drift = clouds.drift;
        // Irradiance volumes (#669).
        let (volumes, count) = world.irradiance().nearest(cam.eye);
        frame.irradiance_volumes = volumes;
        frame.environment.w = count as f32;
        // The mist grid (#301): the volumes once per tile, for every fogged fragment.
        if let Some(grid) = self.prepare_mist_grid(viewport, cam.eye) {
            frame.mist_count.y = 1;
            frame.mist_grid = grid;
        }
        // The light shafts (#279) march the height fog's sun glow through the sun's shadows.
        let shafts = viewport.light_shafts;
        let shafts_on = shafts != crate::height_fog::LightShafts::Off
            && scene.sun.is_some()
            && viewport
                .height_fog
                .as_ref()
                .is_some_and(|f| f.directional_light_color.w > 0.0 && f.shaft_distance > 0.0);
        if let (true, Some(f)) = (shafts_on, &viewport.height_fog) {
            frame.shafts = Vec4::new(
                shafts.steps() as f32,
                f.shaft_distance,
                shafts.scale() as f32,
                1.0,
            );
        }
        // The water volume (#230): the frame gains an underwater part while the near plane, a
        // rectangle within `reach` of the eye, may have a corner inside it.
        frame.camera_forward = (cam.target - cam.eye).normalize_or_zero().extend(0.0);
        let underwater = viewport.water_volume.is_some_and(|v| {
            let half_height = (cam.fov_y * 0.5).tan();
            let reach =
                cam.near * (1.0 + half_height * half_height * (1.0 + aspect * aspect)).sqrt();
            cam.eye.cmpge(v.min - reach).all() && cam.eye.cmple(v.max + reach).all()
        });
        if let Some(v) = viewport.water_volume {
            frame.water_min = v.min.extend(1.0);
            frame.water_max = v.max.extend(cam.near);
            frame.water_absorption = v.absorption.extend(f32::from(u8::from(underwater)));
            frame.water_scattering = v.scattering.extend(0.0);
        }
        if !underwater {
            viewport.underwater = None;
        } else if viewport.underwater.is_none() {
            viewport.underwater = Some(super::viewport::UnderwaterPart {
                lighting_group: None,
            });
        }
        // Screen-space ambient occlusion (#232): the lit pass reads its texture, from the main
        // pass's depth of the previous frame reprojected (#301).
        if let Some(ssao) = &mut viewport.ssao {
            ssao.prepare(self, clip_from_view, view_from_world, last_frame_encoded);
            if let Some(ao_clip_from_world) = ssao.ao_clip_from_world {
                frame.light_counts.z = if ssao.reads_main_depth() { 2 } else { 1 };
                frame.ao_clip_from_world = ao_clip_from_world;
                viewport.work.upload_bytes += ssao.upload_bytes();
            }
        }
        // Water reflections (#228): this frame's planes, each mirrored view's frame uniform, and
        // what the water reads. Not with the GPU culling or cut experiments, whose compute
        // passes know only the camera's and the shadow views.
        let gpu_views = viewport.gpu_culling.is_some() || viewport.gpu_cut.is_some();
        if let Some(r) = &mut viewport.reflections {
            if gpu_views {
                r.planes.clear();
                r.read.clear();
            } else {
                // The retained water too (#271): the copy is synced here, before its rows.
                viewport.retained.sync(world, &mut viewport.work);
                let clip_from_world = clip_from_view * view_from_world;
                // Hidden water and slivers of it draw no plane (#301, #357): the counts read
                // back so far, then this frame's planes to count.
                r.read_counts(device);
                r.choose_planes(
                    world,
                    &viewport.retained,
                    instances,
                    cam.eye,
                    viewport.water_volume.as_ref(),
                    clip_from_world,
                );
                let samples = u64::from(viewport.render_width)
                    * u64::from(viewport.render_height)
                    * u64::from(viewport.targets.samples);
                r.write_counts(queue, samples);
            }
            (frame.water_reflection, frame.water_reflection_heights) = r.water_fields();
            viewport.work.upload_bytes += r.write_frames(queue, &frame);
        }
        queue.write_buffer(&viewport.frame_buffer, 0, bytemuck::bytes_of(&frame));
        viewport.work.upload_bytes += std::mem::size_of::<FrameUniform>() as u64;

        // Virtual geometry (#165): the camera's view of the cluster meshes' errors.
        let cut = match viewport.virtual_geometry {
            VirtualGeometry::Off => None,
            VirtualGeometry::Cut { pixels } => Some(CutView {
                eye: cam.eye,
                pixels_per_unit: viewport.render_height as f32 / (2.0 * (cam.fov_y * 0.5).tan()),
                near: cam.near,
                budget: pixels.max(0.0),
            }),
        };
        // The compute pass culls for up to `MAX_VIEWS` views; a frame with more selects on the CPU.
        let views = 1
            + frame_cascades.iter().filter(|c| c.redraw).count()
            + lights.spot_views.len()
            + lights.point_views.len();
        let cut = CutFrame {
            view: cut,
            on_gpu: viewport.gpu_cut.is_some() && views <= gpu_cut::MAX_VIEWS as usize,
            ..CutFrame::default()
        };
        let mut grouped = write_instances(
            viewport,
            device,
            queue,
            world,
            view_from_world,
            instances,
            cut,
        );

        let mut lighting_dirty = viewport.lighting_group.is_none();
        let irradiance = world.irradiance().buffer().unwrap_or(&self.no_irradiance);
        if viewport.irradiance_buffer != *irradiance {
            viewport.irradiance_buffer = irradiance.clone();
            lighting_dirty = true;
        }
        lighting_dirty |= write_growable(
            &mut viewport.light_buffer,
            &mut viewport.work,
            device,
            queue,
            bytemuck::cast_slice(&lights.gpu),
        );

        let shadow_arrays = &mut viewport.directional_shadows;
        if replace_directional {
            *shadow_arrays = ShadowArray::new(
                device,
                "directional shadow maps",
                directional.0,
                directional.1,
                false,
            );
            viewport.work.allocations += 1;
            lighting_dirty = true;
        }
        let cube_count = (lights.point_views.len() / 6) as u32;
        let point = if cube_count > 0 {
            (scene.shadow_maps.point, 6 * cube_count)
        } else {
            (1, 6)
        };
        let point_arrays = &mut viewport.point_shadows;
        if (point_arrays.size, point_arrays.layers) != point {
            *point_arrays = ShadowArray::new(device, "point shadow maps", point.0, point.1, true);
            viewport.work.allocations += 1;
            lighting_dirty = true;
        }

        write_shadow_views(
            viewport,
            device,
            queue,
            &frame_cascades,
            min_caster_texels,
            &lights,
        );
        cull_views(
            viewport,
            device,
            queue,
            clip_from_view * view_from_world,
            &grouped,
            world,
        );
        // Release this frame's cluster tables and their per-instance selection data.
        grouped.virtual_instances.clear();
        grouped.cut = CutFrame::default();
        viewport.grouped = grouped;
        // A replaced instance or visible buffer clears `frame_group`; the GPU pass binds both.
        if viewport.frame_group.is_none()
            && let Some(gpu) = &mut viewport.gpu_culling
        {
            gpu.invalidate_bind_group();
        }

        // Intensity is in the frame uniform; only changed views need new lighting bindings.
        let cached = match (&scene.environment, &viewport.environment) {
            (Some(e), Some(u)) => u.matches(e),
            (None, None) => true,
            _ => false,
        };
        if !cached {
            viewport.environment = scene.environment.as_ref().map(|e| {
                UploadedEnvironment::new(
                    device,
                    queue,
                    e,
                    viewport.environment.as_ref(),
                    &mut viewport.work,
                )
            });
            lighting_dirty = true;
        }

        match (&scene.sky, viewport.sky.is_some()) {
            (Some(_), false) => {
                viewport.sky = Some(SkyTargets::new(device, queue, self.sky()));
                if let Some(r) = &mut viewport.reflections {
                    r.haze_group = None;
                }
                viewport.work.allocations += 1;
                lighting_dirty = true;
            }
            (None, true) => {
                viewport.sky = None;
                lighting_dirty = true;
            }
            _ => {}
        }
        if let (Some(sky), Some(targets)) = (&scene.sky, &mut viewport.sky) {
            targets.prepare(
                device,
                queue,
                self.sky(),
                sky,
                &sky_lights,
                cam,
                // The camera transform itself, as Bevy's view uniform has it.
                Mat4::from_translation(cam.eye)
                    * Mat4::from_mat3(looking_to(cam.target - cam.eye, cam.up)),
                clip_from_view,
                &viewport.targets.depth_view,
                viewport.targets.samples,
            );
            // The sky's aerial perspective over the water reflections (#272).
            if let Some(r) = &mut viewport.reflections
                && r.haze_group.is_none()
            {
                r.haze_group = Some(targets.reflection_group(device, self.sky(), &r.depth_view));
            }
        }

        if lighting_dirty {
            viewport.lighting_group = Some(self.lighting_group(viewport));
        }
        self.prepare_water(viewport, lighting_dirty);
        self.prepare_shafts(viewport, shafts_on, lighting_dirty);
        if viewport.frame_group.is_none()
            && let Some(r) = &mut viewport.reflections
        {
            r.frame_groups.iter_mut().for_each(|g| *g = None);
        }
        if viewport.frame_group.is_none() {
            viewport.frame_serial += 1;
            viewport.frame_group = Some(
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("frame"),
                    layout: &self.frame_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: viewport.frame_buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: viewport.instance_buffer.buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: viewport.visible_buffer.buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: viewport.joint_buffer.buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::TextureView(
                                viewport
                                    .mist_grid
                                    .as_ref()
                                    .map_or(&self.no_mist_grid, |g| &g.view),
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: wgpu::BindingResource::Sampler(&self.mist_grid_sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: viewport
                                .taa
                                .as_ref()
                                .map_or(&self.no_previous, |t| &t.previous_rows.buffer)
                                .as_entire_binding(),
                        },
                    ],
                }),
            );
        }
        if let Some(r) = &mut viewport.reflections {
            // The mirrored views integrate the mist per fragment and read no grid.
            let rest = [
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: viewport.instance_buffer.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: viewport.visible_buffer.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: viewport.joint_buffer.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&self.no_mist_grid),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Sampler(&self.mist_grid_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: self.no_previous.as_entire_binding(),
                },
            ];
            for k in 0..r.planes.len() {
                r.ensure_frame_group(device, &self.frame_layout, k, &rest);
            }
        }
        if viewport.shadow_view_group.is_none() {
            viewport.shadow_view_group =
                Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("shadow view"),
                    layout: &self.shadow_view_layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &viewport.shadow_view_buffer.buffer,
                            offset: 0,
                            size: wgpu::BufferSize::new(64),
                        }),
                    }],
                }));
        }
        if viewport.grading_stale {
            self.queue.write_buffer(
                &viewport.grading_buffer,
                0,
                bytemuck::bytes_of(&crate::grading::GradingUniform::new(
                    &viewport.color_grading,
                    viewport.deband_dither,
                )),
            );
            viewport.grading_stale = false;
        }
        if viewport.tonemap.as_ref().map(|(t, _)| *t) != Some(cam.tonemapping) {
            viewport.tonemap = Some((
                cam.tonemapping,
                self.tonemap_group(viewport, cam.tonemapping),
            ));
        }
        viewport.tonemapping = cam.tonemapping;
        if viewport.gpu_culling.is_some() {
            GpuCulling::rebuild_bind_group(viewport, device);
        }
        if let Some(clustered) = &mut viewport.clustered {
            clustered.prepare(
                device,
                queue,
                &lights,
                view_from_world,
                (viewport.render_width, viewport.render_height),
                cam.fov_y,
                &mut viewport.work,
            );
        }
        viewport.particles.prepare(
            device,
            queue,
            &self.particles,
            world,
            clip_from_view * view_from_world,
            world_from_view,
            cam.near,
            &viewport.targets.depth_view,
            viewport.targets.samples,
            viewport.water_volume.as_ref(),
        );
        self.prepare_grass(
            viewport,
            world,
            clip_from_view * view_from_world,
            cam.eye,
            scene.time,
            cam.fov_y,
            viewport
                .taa
                .as_ref()
                .map(super::taa::TemporalState::previous_time),
        );
        prepare_overlay(viewport, device, queue, &scene.overlay);
        // Temporal anti-aliasing (#356): the resolve's uniform and groups; the main pass
        // snapshots its opaque scene for the reactive mask where something blends over it.
        if let Some(t) = &mut viewport.taa {
            let blends = viewport.draws[viewport.main_draws.clone()]
                .iter()
                .any(|d| d.phase >= Phase::Water)
                || viewport.particles.drawing()
                || viewport.underwater.is_some();
            t.prepare_resolve(
                self,
                &viewport.targets,
                t.settings.reactive && blends,
                viewport.render_scale,
            );
            t.end_frame();
        }
        let c = scene.clear_color;
        viewport.clear_color = wgpu::Color {
            r: c.x.into(),
            g: c.y.into(),
            b: c.z.into(),
            a: 1.0,
        };
    }

    /// Water (#200): while a water surface is in view, the resolved scene colour it reads and
    /// its lighting group (the lighting group plus the scene depth and colour); dropped when
    /// none is.
    fn prepare_water(&self, viewport: &mut Viewport, lighting_dirty: bool) {
        // The underwater part (#230) reads the scene depth like the water part, but not the scene
        // colour, which it may be resolving into: a 1² placeholder takes its binding.
        if let Some(part) = &viewport.underwater
            && (lighting_dirty || part.lighting_group.is_none())
        {
            let group = self.lighting_group_with(
                viewport,
                self.water_lighting_layout(viewport.targets.samples),
                "underwater lighting",
                &[
                    wgpu::BindGroupEntry {
                        binding: 11,
                        resource: wgpu::BindingResource::TextureView(&viewport.targets.depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 12,
                        resource: wgpu::BindingResource::TextureView(&self.no_transmittance),
                    },
                    wgpu::BindGroupEntry {
                        binding: 14,
                        resource: wgpu::BindingResource::TextureView(&self.no_reflection),
                    },
                    wgpu::BindGroupEntry {
                        binding: 15,
                        resource: wgpu::BindingResource::Sampler(&self.lut_sampler),
                    },
                ],
            );
            viewport
                .underwater
                .as_mut()
                .expect("checked above")
                .lighting_group = Some(group);
        }
        let visible = viewport.draws[viewport.main_draws.clone()]
            .iter()
            .any(|d| d.phase == Phase::Water);
        if !visible {
            viewport.water = None;
            return;
        }
        if viewport.water.is_none()
            && let Some(t) = &viewport.targets.taa
        {
            // Under temporal anti-aliasing the opaque scene behind the water is its snapshot
            // (#356).
            viewport.water = Some(WaterTargets {
                scene_color: t.opaque_view.clone(),
                scene_color_texture: t.opaque_texture.clone(),
                lighting_group: None,
            });
        }
        if viewport.water.is_none() {
            let scene_color_texture = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("scene colour behind water"),
                size: wgpu::Extent3d {
                    width: viewport.render_width,
                    height: viewport.render_height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HDR_FORMAT,
                // Resolved into under MSAA, copied into without (#356).
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            viewport.work.allocations += 1;
            viewport.water = Some(WaterTargets {
                scene_color: scene_color_texture.create_view(&Default::default()),
                scene_color_texture,
                lighting_group: None,
            });
        }
        let water = viewport.water.as_ref().expect("created above");
        if lighting_dirty || water.lighting_group.is_none() {
            let group = self.lighting_group_with(
                viewport,
                self.water_lighting_layout(viewport.targets.samples),
                "water lighting",
                &[
                    wgpu::BindGroupEntry {
                        binding: 11,
                        resource: wgpu::BindingResource::TextureView(&viewport.targets.depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 12,
                        resource: wgpu::BindingResource::TextureView(&water.scene_color),
                    },
                    wgpu::BindGroupEntry {
                        binding: 14,
                        resource: wgpu::BindingResource::TextureView(
                            viewport
                                .reflections
                                .as_ref()
                                .map_or(&self.no_reflection, |r| &r.array_view),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 15,
                        resource: wgpu::BindingResource::Sampler(&self.lut_sampler),
                    },
                ],
            );
            viewport
                .water
                .as_mut()
                .expect("created above")
                .lighting_group = Some(group);
        }
    }

    fn lighting_group(&self, viewport: &Viewport) -> wgpu::BindGroup {
        self.lighting_group_with(viewport, &self.lighting_layout, "lighting", &[])
    }

    /// The lighting group's entries plus `extra`, on `layout`.
    pub(super) fn lighting_group_with(
        &self,
        viewport: &Viewport,
        layout: &wgpu::BindGroupLayout,
        label: &str,
        extra: &[wgpu::BindGroupEntry<'_>],
    ) -> wgpu::BindGroup {
        let (diffuse_view, specular_view) = match (&viewport.environment, &viewport.sky) {
            (Some(e), _) => e.views(),
            (None, Some(sky)) => (&sky.diffuse_view, &sky.specular_view),
            (None, None) => (&self.no_environment, &self.no_environment),
        };
        let transmittance = viewport
            .sky
            .as_ref()
            .map_or(&self.no_transmittance, |s| &s.transmittance_view);
        let entries = [
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(diffuse_view),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(specular_view),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::Sampler(&self.environment_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&viewport.directional_shadows.view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(&self.shadow_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: viewport.light_buffer.buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::TextureView(&viewport.point_shadows.view),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: wgpu::BindingResource::Sampler(&self.shadow_linear_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 9,
                resource: wgpu::BindingResource::TextureView(transmittance),
            },
            wgpu::BindGroupEntry {
                binding: 10,
                resource: wgpu::BindingResource::Sampler(&self.atmosphere_lut_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 13,
                resource: wgpu::BindingResource::TextureView(
                    viewport
                        .ssao
                        .as_ref()
                        .map_or(&self.no_ambient_occlusion, |s| &s.ao_view),
                ),
            },
            wgpu::BindGroupEntry {
                binding: 16,
                resource: viewport.irradiance_buffer.as_entire_binding(),
            },
        ];
        let mut entries = entries.to_vec();
        entries.extend_from_slice(extra);
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout,
            entries: &entries,
        })
    }

    fn tonemap_group(&self, viewport: &Viewport, tonemapping: Tonemapping) -> wgpu::BindGroup {
        // Like Bevy, operators without a LUT still bind one (the small AgX LUT).
        let lut = match tonemapping {
            Tonemapping::TonyMcMapface => &self.tony_mc_mapface_lut,
            Tonemapping::AcesFitted | Tonemapping::AgX => &self.agx_lut,
        };
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tonemap"),
            layout: &self.tonemap_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&viewport.targets.hdr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(lut),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.lut_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: viewport.grading_buffer.as_entire_binding(),
                },
            ],
        })
    }
}

/// The frame's uniform block.
fn frame_uniform(
    scene: &Scene,
    clip_from_world: Mat4,
    view_from_world: Mat4,
    cascades: &[FrameCascade],
    lights: &LocalLights,
    moon_first: bool,
    water_effects: crate::material::WaterEffects,
) -> FrameUniform {
    let cam = &scene.camera;
    let shadows = scene.sun.and_then(|s| s.shadows);
    let sky_environment = scene.sky.and_then(|s| s.environment_intensity);
    let mut cascade_clip_from_world = [Mat4::IDENTITY; MAX_CASCADES];
    let mut cascade_params = [Vec4::ZERO; MAX_CASCADES];
    for (i, c) in cascades.iter().enumerate() {
        cascade_clip_from_world[i] = c.cascade.clip_from_world;
        cascade_params[i] = Vec4::new(c.far, c.cascade.texel_size, 0.0, 0.0);
    }

    let sun = scene.sun;
    FrameUniform {
        clip_from_world,
        view_from_world,
        cascade_clip_from_world,
        cascade_params,
        eye: cam.eye.extend(1.0),
        direction_to_light: sun.map_or(Vec4::ZERO, |s| (-s.direction.normalize()).extend(0.0)),
        sun_color: sun.map_or(Vec4::ZERO, |s| (s.color * s.illuminance).extend(1.0)),
        ambient_color: (scene.ambient.color * scene.ambient.brightness).extend(1.0),
        shadow: shadows.map_or(Vec4::ZERO, |cfg| {
            Vec4::new(
                cfg.depth_bias,
                // Bevy scales the normal bias by √2 for the worst-case diagonal texel offset.
                cfg.normal_bias * std::f32::consts::SQRT_2,
                cfg.overlap_proportion,
                cascades.len() as f32,
            )
        }),
        flags: Vec4::new(
            cam.exposure(),
            f32::from(u8::from(shadows.is_some())),
            f32::from(u8::from(sun.is_some())),
            f32::from(u8::from(cam.shadow_filter == ShadowFilter::Gaussian)),
        ),
        environment: match (&scene.environment, sky_environment) {
            (Some(e), _) => Vec4::new(e.intensity, (e.specular.levels.len() - 1) as f32, 1.0, 0.0),
            (None, Some(intensity)) => {
                Vec4::new(intensity, (crate::sky::SPECULAR_MIPS - 1) as f32, 1.0, 0.0)
            }
            (None, None) => Vec4::ZERO,
        },
        fog_color: scene.fog.map_or(Vec4::ZERO, |f| f.color),
        fog_directional_light_color: scene.fog.map_or(Vec4::ZERO, |f| f.directional_light_color),
        fog_be: scene.fog.map_or(Vec4::ZERO, |f| {
            let be = match f.falloff {
                FogFalloff::Linear { start, end } => Vec3::new(start, end, 0.0),
                FogFalloff::Exponential { density }
                | FogFalloff::ExponentialSquared { density } => Vec3::new(density, 0.0, 0.0),
                FogFalloff::Atmospheric { extinction, .. } => extinction,
            };
            be.extend(f.directional_light_exponent)
        }),
        fog_bi: scene.fog.map_or(Vec4::ZERO, |f| match f.falloff {
            FogFalloff::Linear { .. } => Vec4::new(0.0, 0.0, 0.0, 1.0),
            FogFalloff::Exponential { .. } => Vec4::new(0.0, 0.0, 0.0, 2.0),
            FogFalloff::ExponentialSquared { .. } => Vec4::new(0.0, 0.0, 0.0, 3.0),
            FogFalloff::Atmospheric { inscattering, .. } => inscattering.extend(4.0),
        }),
        light_counts: UVec4::new(lights.point_count, lights.spot_count, 0, 0),
        moon_direction_to_light: scene
            .moon
            .map_or(Vec4::ZERO, |m| (-m.direction.normalize()).extend(1.0)),
        moon_color: scene
            .moon
            .map_or(Vec4::ZERO, |m| (m.color * m.illuminance).extend(1.0)),
        world_to_atmosphere: crate::sky::world_to_atmosphere(),
        atmosphere: Vec4::new(
            crate::sky::INNER_RADIUS,
            crate::sky::OUTER_RADIUS,
            f32::from(u8::from(scene.sky.is_some())),
            f32::from(u8::from(moon_first)),
        ),
        disks: {
            let (sun, moon) = scene.sky.map_or((0.0, 0.0), |s| {
                (s.sun_disk.angular_size, s.moon_disk.angular_size)
            });
            Vec4::new(sun, moon, scene.time, water_effects.bits() as f32)
        },
        water_min: Vec4::ZERO,
        water_max: Vec4::ZERO,
        water_absorption: Vec4::ZERO,
        water_scattering: Vec4::ZERO,
        camera_forward: Vec4::ZERO,
        water_reflection: Vec4::ZERO,
        water_reflection_heights: Vec4::ZERO,
        wind: Vec4::ZERO,
        wind_gust: Vec4::ZERO,
        height_fog_color: Vec4::ZERO,
        height_fog: Vec4::ZERO,
        height_fog_glow: Vec4::ZERO,
        mist_count: UVec4::ZERO,
        mist: [Vec4::ZERO; 3 * crate::height_fog::MAX_MIST_VOLUMES],
        mist_grid: Vec4::ZERO,
        world_from_clip: clip_from_world.inverse(),
        shafts: Vec4::ZERO,
        ao_clip_from_world: Mat4::ZERO,
        // Without temporal anti-aliasing, as if the camera and every instance stood still.
        unjittered_clip_from_world: clip_from_world,
        previous_clip_from_world: clip_from_world,
        temporal: Vec4::new(scene.time, 0.0, 0.0, 0.0),
        previous_eye: scene.camera.eye.extend(1.0),
        clouds: Vec4::ZERO,
        cloud_cover: Vec4::ZERO,
        cloud_drift: [Vec4::ZERO; 2],
        irradiance_volumes: Zeroable::zeroed(),
    }
}

/// The frame's draws in draw order, grouped for culling.
#[derive(Default)]
pub(super) struct Grouped {
    /// Per pipeline, material and mesh, in draw order: `instances` is its range of `rows`,
    /// the instances it culls one by one (listed, blended, skinned or large ones).
    groups: Vec<Draw>,
    /// Per retained draw (`RetainedInstances::draws`), whose instances are culled by grid cell:
    /// its group in each view.
    draw_groups: Vec<ViewGroups>,
    /// The rows of the instances culled one by one, group after group.
    rows: Vec<u32>,
    /// The listed instances' boxes, by their index in the frame's list (the retained ones are
    /// the retained copy's, by slot).
    listed_obbs: Vec<Obb>,
    /// How the listed instances cast shadows, by their index in the frame's list.
    listed_shadows: Vec<ShadowCasting>,
    /// The instances in no grid cell with a shadow proxy, in no group's `instances`.
    proxied: Vec<Proxied>,
    /// The first listed instance's row: rows below it are retained slots.
    first_listed: u32,
    /// The cluster mesh instances drawn at a cut, which each view walks.
    virtual_instances: Vec<VirtualInstance>,
    /// With `CutSelection::Gpu`, the cluster mesh instances whose cut the compute pass selects.
    cut: CutFrame,
    /// With `Culling::GpuIndirect`, the groups the compute pass culls; each group's `gpu` is
    /// its row here.
    gpu_rows: Vec<GroupRow>,
}

impl Grouped {
    pub(super) fn memory(&self) -> u64 {
        (self.groups.capacity() * size_of::<Draw>()
            + self.draw_groups.capacity() * size_of::<ViewGroups>()
            + self.rows.capacity() * size_of::<u32>()
            + self.listed_obbs.capacity() * size_of::<Obb>()
            + self.listed_shadows.capacity() * size_of::<ShadowCasting>()
            + self.proxied.capacity() * size_of::<Proxied>()
            + self.virtual_instances.capacity() * size_of::<VirtualInstance>()
            + self.gpu_rows.capacity() * size_of::<GroupRow>()) as u64
    }
}

/// An instance's key (`index` set, `view_z` not), box and GPU row (`flags.w` zero). A skinned
/// instance is posed with its skin at `joint_offset` in the joint buffer; without one its box
/// and row are left empty (the retained copy poses skinned instances each frame).
pub(super) fn derive_instance(
    world: &World,
    instance: &Instance,
    index: u32,
    joint_offset: Option<u32>,
) -> (DrawKey, Obb, InstanceData) {
    let gpu_material = world.material(instance.material);
    let material = &gpu_material.material;
    let mesh = world.mesh(instance.mesh);
    let m = instance.world_from_local;
    let skinned = mesh.skinned;
    assert!(
        !(gpu_material.water && mesh.compact.is_some()),
        "a water material on a compact mesh: water needs full vertices"
    );
    match (skinned, instance.skin) {
        (true, None) => panic!("an instance of a skinned mesh needs a skin"),
        (false, Some(_)) => panic!("a skin on an instance of an unskinned mesh"),
        _ => {}
    }
    let key = DrawKey {
        phase: MaterialVariant::of_world(gpu_material)
            .draw_phase(gpu_material.water, instance.appearance.fades()),
        face: face_variant(
            Mat3::from_mat4(m).determinant() < 0.0,
            material.double_sided,
        ),
        material: instance.material,
        mesh: instance.mesh,
        view_z: 0.0,
        vertex: mesh.vertex_kind(),
        virtual_mesh: mesh.clusters.is_some(),
        index,
    };
    let local_aabb = match (instance.skin, joint_offset) {
        (None, _) => mesh.aabb,
        (Some(skin), Some(_)) => {
            let palette = world.skin(skin);
            mesh.joint_bounds
                .iter()
                .filter_map(|(j, b)| Some(b.transformed(*palette.get(*j as usize)?)))
                .reduce(|a, b| a.union(&b))
                .unwrap_or(mesh.aabb)
        }
        (Some(_), None) => return (key, Obb::default(), InstanceData::zeroed()),
    };
    let normal = Mat3::from_mat4(m).inverse().transpose();
    let data = InstanceData {
        // A compact mesh's vertices are quantized: its row undoes that (`crate::compact`). The
        // quantum is uniform, so the normal matrix stays `m`'s.
        world_from_local: mesh.compact.map_or(m, |q| m * q),
        // The columns' fourth components carry the tint (#277).
        normal_from_local: [
            normal.x_axis.extend(instance.appearance.tint.x),
            normal.y_axis.extend(instance.appearance.tint.y),
            normal.z_axis.extend(instance.appearance.tint.z),
        ],
        flags: UVec4::new(
            u32::from(mesh.has_tangents),
            (key.face & 1) as u32 | u32::from(instance.appearance.fade_bits()) << 16,
            joint_offset.unwrap_or(0),
            0,
        ),
    };
    (key, Obb::new(local_aabb, m), data)
}

/// Writes the instance and joint buffers and groups the instances into draws: the world's
/// retained instances (rows `0..R`, written where they changed) and the frame's listed ones
/// (rows `R..`, written every frame).
fn write_instances(
    viewport: &mut Viewport,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    world: &World,
    view_from_world: Mat4,
    instances: &[Instance],
    mut cut_frame: CutFrame,
) -> Grouped {
    let mut grouped = std::mem::take(&mut viewport.grouped);
    let cut = cut_frame.view;
    let retained = &mut viewport.retained;
    retained.sync(world, &mut viewport.work);
    let first_listed = retained.rows();

    // Each skin's palette once, in order of first use (Bevy `prepare_skins`): retained
    // instances by slot, then the listed ones.
    let mut joints: Vec<Mat4> = Vec::new();
    let mut skin_offsets: HashMap<SkinId, u32> = HashMap::new();
    let mut joint_offset = |skin: Option<SkinId>| {
        skin.map(|skin| {
            *skin_offsets.entry(skin).or_insert_with(|| {
                let palette = world.skin(skin);
                joints.extend_from_slice(palette);
                (joints.len() - palette.len()) as u32
            })
        })
    };
    for &slot in &retained.skinned {
        let instance = world.instance_at(slot).expect("a skinned slot is live");
        let (_, obb, data) = derive_instance(world, instance, slot, joint_offset(instance.skin));
        retained.obbs[slot as usize] = obb;
        // The size its shadow is culled by: a posed figure has none until now.
        retained.radii[slot as usize] = obb.radius();
        retained.data[slot as usize] = data;
        retained.dirty.push(slot);
    }

    // Draw order: opaque, then alpha-masked (each by pipeline, material and mesh), then
    // blended from back to front by origin (Bevy's transparent sort). The retained static
    // instances are kept by grid cell and their draws (`retained.draws`) sorted; the other
    // retained opaque and masked keys (`retained.loose`) are kept sorted too. This frame's keys
    // (the listed instances and the retained blended ones) are sorted and merged into the
    // loose ones, and those groups into the retained draws, so a frame's grouping costs the
    // draws and the keys culled one by one, not every retained instance.
    let frame_keys = &mut viewport.frame_keys;
    frame_keys.clear();
    for &slot in &retained.blended {
        let mut key = retained.key(slot);
        // The instance's origin, a compact mesh's quantization undone (`crate::compact`).
        let row = retained.data[slot as usize].world_from_local;
        let origin = world
            .mesh(key.mesh)
            .compact
            .map_or(row.w_axis, |q| (row * q.inverse()).w_axis);
        key.view_z = (view_from_world * origin).z;
        frame_keys.push(key);
    }
    let listed_data = &mut viewport.instance_data;
    listed_data.clear();
    let listed_obbs = &mut grouped.listed_obbs;
    listed_obbs.clear();
    let listed_shadows = &mut grouped.listed_shadows;
    listed_shadows.clear();
    for (i, instance) in instances.iter().enumerate() {
        let (mut key, obb, data) = derive_instance(
            world,
            instance,
            first_listed + i as u32,
            joint_offset(instance.skin),
        );
        key.view_z = (view_from_world * instance.world_from_local.w_axis).z;
        frame_keys.push(key);
        listed_obbs.push(obb);
        listed_shadows.push(super::retained::casting(&key, instance.shadow));
        listed_data.push(data);
    }
    frame_keys.sort_unstable_by(DrawKey::draw_order);
    let keys = &mut viewport.draw_keys;
    merge_sorted(&retained.loose, frame_keys, keys);
    let shadow_of = |retained: &RetainedInstances, index: u32| {
        shadow_at(&retained.shadows, listed_shadows, first_listed, index)
    };

    // Rows of the compute pass's group table (empty on the CPU path); the instance data
    // carries `row + 1`, zero for instances the pass skips.
    let gpu_on = viewport.gpu_culling.is_some();
    let gpu_rows = &mut grouped.gpu_rows;
    gpu_rows.clear();
    let groups = &mut grouped.groups;
    groups.clear();
    let draw_groups = &mut grouped.draw_groups;
    draw_groups.clear();
    draw_groups.resize(retained.draws.len(), ViewGroups::default());
    let rows = &mut grouped.rows;
    rows.clear();
    // Instances in no cell with a shadow proxy, culled on their own: (own group, row, own key).
    let mut proxied_keys: Vec<(u32, u32, DrawKey)> = Vec::new();
    // Instances of cluster meshes drawn at a cut.
    let mut virtual_keys: Vec<DrawKey> = Vec::new();
    let mut new_group = |groups: &mut Vec<Draw>, key: &DrawKey, at: u32| {
        let gpu = (gpu_on && !key.phase.sorted() && !key.vertex.skinned()).then(|| {
            let mesh = world.mesh(key.mesh);
            gpu_rows.push(GroupRow::new(mesh.row_aabb(), mesh.index_count, mesh.at));
            gpu_rows.len() as u32 - 1
        });
        groups.push(Draw {
            face: key.face,
            phase: key.phase,
            vertex: key.vertex,
            mesh: key.mesh,
            material: key.material,
            instances: at..at,
            gpu,
            indices: None,
            cut: None,
        });
    };
    // The retained draws in draw order, without those left empty.
    let mut draws = retained
        .draw_order
        .iter()
        .map(|&id| (id, &retained.draws[id as usize]))
        .filter(|(_, draw)| draw.count > 0)
        .peekable();
    let mut k = 0;
    while draws.peek().is_some() || k < keys.len() {
        // A retained draw goes first among keys of its group (they then join it); retained
        // draws are never blended, so a blended key comes after all of them.
        let draw_first = match (draws.peek(), keys.get(k)) {
            (Some((_, draw)), Some(key)) => group_order(&draw.key, key).is_le(),
            (draw, _) => draw.is_some(),
        };
        if draw_first {
            let (id, draw) = draws.next().expect("peeked");
            // Draws that differ in their proxies alone are one group on the camera.
            if !groups.last().is_some_and(|g| g.draws(&draw.key)) {
                new_group(groups, &draw.key, rows.len() as u32);
            }
            draw_groups[id as usize] = ViewGroups::one(groups.len() as u32 - 1);
            continue;
        }
        let key = keys[k];
        k += 1;
        // A cluster mesh under virtual geometry draws its cut, in groups of their own (below).
        if cut.is_some()
            && key.virtual_mesh
            && !key.phase.sorted()
            && !shadow_of(retained, key.index).has_proxy()
        {
            virtual_keys.push(key);
            continue;
        }
        let at = rows.len() as u32;
        match groups.last_mut() {
            Some(g) if g.draws(&key) => {}
            _ => new_group(groups, &key, at),
        }
        if shadow_of(retained, key.index).has_proxy() {
            proxied_keys.push((groups.len() as u32 - 1, key.index, key));
            continue;
        }
        groups.last_mut().expect("a group").instances.end = at + 1;
        rows.push(key.index);
    }
    // Each cluster mesh instance's cut: its selected clusters, grouped by cluster across the
    // instances (an instanced draw per cluster), after the other groups. Each view draws the
    // camera's cut, walking its tree of groups (`Culler::cull`).
    let mut virtual_work = (0u32, 0u64, 0u64, 0u32);
    let virtual_instances = &mut grouped.virtual_instances;
    let ordinary = groups.len();
    if let Some(cut) = &cut {
        let mut entries: Vec<(DrawKey, u32, u32)> = Vec::new();
        let mut chosen: Vec<u32> = Vec::new();
        let mut batch: Option<DrawKey> = None;
        for key in &virtual_keys {
            let table = world
                .mesh(key.mesh)
                .clusters
                .as_ref()
                .expect("a cluster mesh");
            let row = if key.index < first_listed {
                retained.data[key.index as usize].world_from_local
            } else {
                listed_data[(key.index - first_listed) as usize].world_from_local
            };
            // The cut's bounds are in the mesh's own coordinates: undo a compact mesh's
            // quantization, which its row carries (`crate::compact`).
            let world_from_local = world
                .mesh(key.mesh)
                .compact
                .map_or(row, |local_from_quantized| {
                    row * local_from_quantized.inverse()
                });
            virtual_work.2 += table.source_triangles;
            // With `CutSelection::Gpu`, the compute pass selects and culls instead: an instance
            // is a row of its table, and the instances of one mesh, material and face one group,
            // drawn by one counted multi-draw per view. Beyond what one dispatch covers, an
            // instance's cut is selected here.
            if cut_frame.on_gpu {
                let new_batch = !batch.is_some_and(|b| group_order(&b, key).is_eq());
                let at = world.mesh(key.mesh).at;
                if cut_frame.push(table, at, key.index, world_from_local, new_batch) {
                    if new_batch {
                        let at = rows.len() as u32;
                        groups.push(Draw {
                            face: key.face,
                            phase: key.phase,
                            vertex: key.vertex,
                            mesh: key.mesh,
                            material: key.material,
                            instances: at..at,
                            gpu: None,
                            indices: None,
                            cut: Some(CutDraw {
                                args: cut_frame.batches.len() as u32 - 1,
                                count: 0,
                                max: 0,
                            }),
                        });
                        batch = Some(*key);
                    }
                    continue;
                }
            }
            chosen.clear();
            let mut selected = Vec::new();
            virtual_work.3 += cut.select(table, world_from_local, &mut chosen, &mut selected);
            for &cluster in &chosen {
                let c = &table.clusters[cluster as usize];
                virtual_work.0 += 1;
                virtual_work.1 += u64::from((c.indices.end - c.indices.start) / 3);
                entries.push((*key, cluster, virtual_instances.len() as u32));
            }
            virtual_instances.push(VirtualInstance {
                table: table.clone(),
                row: key.index,
                world_from_local,
                selected,
                positions: HashMap::with_capacity(chosen.len()),
            });
        }
        entries.sort_unstable_by(|(a, ca, ia), (b, cb, ib)| {
            group_order(a, b).then(ca.cmp(cb)).then(ia.cmp(ib))
        });
        for (key, cluster, instance) in entries {
            let at = rows.len() as u32;
            let instance = &mut virtual_instances[instance as usize];
            let indices = instance.table.clusters[cluster as usize].indices.clone();
            match groups.last_mut() {
                Some(g)
                    if g.indices.as_ref() == Some(&indices)
                        && g.phase == key.phase
                        && (g.face, g.material, g.mesh) == key.group() => {}
                _ => groups.push(Draw {
                    face: key.face,
                    phase: key.phase,
                    vertex: key.vertex,
                    mesh: key.mesh,
                    material: key.material,
                    instances: at..at,
                    gpu: None,
                    indices: Some(indices),
                    cut: None,
                }),
            }
            groups.last_mut().expect("a group").instances.end = at + 1;
            rows.push(instance.row);
            instance.positions.insert(cluster, at);
        }
    }
    // The cuts' groups draw with the opaque and masked ones, before the first group sorted by
    // depth (water, blended), which would otherwise blend with what is behind the cut.
    let split = groups[..ordinary]
        .iter()
        .position(|g| g.phase.sorted())
        .unwrap_or(ordinary);
    let cuts = groups.len() - ordinary;
    groups[split..].rotate_right(cuts);
    for (own, ..) in &mut proxied_keys {
        if *own >= split as u32 {
            *own += cuts as u32;
        }
    }
    // A proxy draws in the group of its mesh under the instance's material and face, made for
    // the shadow views when no instance draws that way.
    let proxied = &mut grouped.proxied;
    proxied.clear();
    let casts_apart = |(_, d): &(usize, &RetainedDraw)| d.count > 0 && d.proxies != NO_PROXIES;
    if !proxied_keys.is_empty() || retained.draws.iter().enumerate().any(|d| casts_apart(&d)) {
        let mut by_draw: HashMap<(Phase, usize, MaterialId, MeshId), u32> = groups
            .iter()
            .enumerate()
            .map(|(g, d)| ((d.phase, d.face, d.material, d.mesh), g as u32))
            .collect();
        let mut view_groups = |own: u32, key: &DrawKey, proxies: Proxies| ViewGroups {
            own,
            cascades: proxies.map(|proxy| {
                let Some(mesh) = proxy else { return own };
                assert_eq!(
                    world.mesh(mesh).skinned,
                    key.vertex.skinned(),
                    "a shadow proxy is skinned exactly when its instance is"
                );
                assert!(
                    key.vertex != VertexKind::Compact && world.mesh(mesh).compact.is_none(),
                    "compact meshes take and are no shadow proxies"
                );
                #[cfg(test)]
                proxy_work::GROUP_LOOKUPS.set(proxy_work::GROUP_LOOKUPS.get() + 1);
                *by_draw
                    .entry((key.phase, key.face, key.material, mesh))
                    .or_insert_with(|| {
                        groups.push(Draw {
                            face: key.face,
                            phase: key.phase,
                            // The proxy's own streams: it may lack the second UV set.
                            vertex: world.mesh(mesh).vertex_kind(),
                            mesh,
                            material: key.material,
                            instances: rows.len() as u32..rows.len() as u32,
                            gpu: None,
                            indices: None,
                            cut: None,
                        });
                        groups.len() as u32 - 1
                    })
            }),
        };
        for (id, draw) in retained.draws.iter().enumerate().filter(casts_apart) {
            draw_groups[id] = view_groups(draw_groups[id].own, &draw.key, draw.proxies);
        }
        // The keys come sorted by group, and a group's instances mostly name the same proxies.
        let mut last: Option<(Proxies, ViewGroups)> = None;
        for &(own, row, key) in &proxied_keys {
            let proxies = shadow_of(retained, row).proxies;
            let groups = match last {
                Some((before, groups)) if (before, groups.own) == (proxies, own) => groups,
                _ => view_groups(own, &key, proxies),
            };
            last = Some((proxies, groups));
            proxied.push(Proxied { row, groups });
        }
    }
    // Each group's GPU rows count its instances in cells and culled one by one; the instance
    // data carries the group's row. An instance that casts other than by default stays on the
    // CPU (row 0): the compute pass knows nothing of `ShadowCasting`.
    if gpu_on {
        let gpu_row = |group: u32, shadow: ShadowCasting| match groups[group as usize].gpu {
            Some(row) if shadow == ShadowCasting::ALL => Some(row),
            _ => None,
        };
        let members: Vec<Member> = retained.grid.all_members().copied().collect();
        for member in members {
            let row = gpu_row(
                draw_groups[member.draw as usize].own,
                retained.shadows[member.slot as usize],
            );
            if let Some(row) = row {
                gpu_rows[row as usize].count += 1;
            }
            retained.set_gpu_row(member.slot, row.map_or(0, |row| row + 1));
        }
        let loose = groups.iter().enumerate().flat_map(|(g, group)| {
            rows[group.instances.start as usize..group.instances.end as usize]
                .iter()
                .map(move |&index| (g as u32, index))
        });
        let proxies = proxied.iter().map(|p| (p.groups.own, p.row));
        for (group, index) in loose.chain(proxies).collect::<Vec<_>>() {
            let row = gpu_row(group, shadow_of(retained, index));
            if let Some(row) = row {
                gpu_rows[row as usize].count += 1;
            }
            let row_plus_one = row.map_or(0, |row| row + 1);
            if index < first_listed {
                retained.set_gpu_row(index, row_plus_one);
            } else {
                listed_data[(index - first_listed) as usize].flags.w = row_plus_one;
            }
        }
    }

    // The instance buffer: the retained rows that changed, then every listed row (one zeroed
    // row when there is no instance at all).
    let stride = size_of::<InstanceData>() as u64;
    if first_listed == 0 && listed_data.is_empty() {
        listed_data.push(InstanceData::zeroed());
    }
    let total = u64::from(first_listed) + listed_data.len() as u64;
    let replaced = viewport.instance_buffer.reserve(device, total * stride);
    let work = &mut viewport.work;
    let retained_written = retained.upload(
        &viewport.instance_buffer,
        replaced,
        listed_data,
        device,
        queue,
        work,
    );
    work.allocations += u32::from(replaced);
    work.instances = retained.count() + instances.len() as u32;
    work.instance_writes = retained_written + instances.len() as u32;
    work.regrouped = retained.take_regrouped();
    (
        work.virtual_clusters,
        work.virtual_triangles,
        work.virtual_source_triangles,
        work.virtual_groups_tested,
    ) = virtual_work;
    viewport.instance_rows = total as u32;
    if replaced {
        viewport.frame_group = None;
    }

    if joints.is_empty() {
        joints.push(Mat4::IDENTITY);
    }
    // Temporal anti-aliasing (#356): where the instances and skins were the frame before, the
    // skins' palettes then after this frame's in the joint buffer.
    if let Some(t) = &mut viewport.taa {
        let moved = viewport.retained.take_moves();
        let listed = instances.iter().map(|i| {
            i.previous_world_from_local
                .map(|m| world.mesh(i.mesh).compact.map_or(m, |q| m * q))
        });
        let previous_joints = joints.len() as u32;
        if t.write_previous(
            device,
            queue,
            viewport.instance_rows,
            &moved,
            first_listed,
            listed,
            &skin_offsets,
            &mut joints,
            |skin| world.skin(skin),
        ) {
            viewport.frame_group = None;
        }
        // The frame uniform, written before the joints were known, learns where they start.
        queue.write_buffer(
            &viewport.frame_buffer,
            (std::mem::offset_of!(FrameUniform, previous_eye) + 12) as u64,
            &previous_joints.to_le_bytes(),
        );
    }
    if write_growable(
        &mut viewport.joint_buffer,
        &mut viewport.work,
        device,
        queue,
        bytemuck::cast_slice(&joints),
    ) {
        viewport.frame_group = None;
    }
    grouped.first_listed = first_listed;
    grouped.cut = cut_frame;
    grouped
}

/// How the instance at `index` (an instance row) casts shadows.
fn shadow_at(
    retained: &[ShadowCasting],
    listed: &[ShadowCasting],
    first_listed: u32,
    index: u32,
) -> ShadowCasting {
    if index < first_listed {
        retained[index as usize]
    } else {
        listed[(index - first_listed) as usize]
    }
}

/// A cluster mesh instance drawn at a cut (#165).
struct VirtualInstance {
    table: std::sync::Arc<crate::virtual_geometry::ClusterTable>,
    row: u32,
    world_from_local: Mat4,
    /// Per group, whether the cut draws it.
    selected: Vec<bool>,
    /// Per selected cluster, its entry's position in `Grouped::rows`.
    positions: HashMap<u32, u32>,
}

/// An instance in no grid cell with a shadow proxy (`ShadowCasting::proxies`).
#[derive(Clone, Copy, Debug)]
struct Proxied {
    row: u32,
    groups: ViewGroups,
}

/// The group an instance or a retained draw draws in, view by view: with a shadow proxy, the
/// proxy's in the views it stands in for.
#[derive(Clone, Copy, Debug, Default)]
struct ViewGroups {
    /// The camera's.
    own: u32,
    /// Each sun cascade's; spot and point views take the first.
    cascades: [u32; MAX_CASCADES],
}

impl ViewGroups {
    fn one(group: u32) -> Self {
        Self {
            own: group,
            cascades: [group; MAX_CASCADES],
        }
    }

    fn of(&self, view: ViewKind) -> u32 {
        match view {
            ViewKind::Camera => self.own,
            ViewKind::Cascade(cascade) => self.cascades[cascade as usize],
            ViewKind::Local => self.cascades[0],
        }
    }
}

/// The order of groups: by phase, then (except blended ones, ordered by depth) by face
/// variant, material and mesh.
pub(super) fn group_order(a: &DrawKey, b: &DrawKey) -> std::cmp::Ordering {
    a.phase.cmp(&b.phase).then_with(|| {
        if a.phase.sorted() {
            std::cmp::Ordering::Equal
        } else {
            a.group().cmp(&b.group())
        }
    })
}

/// Merges two key lists, each in draw order, into `out` (taking `b`'s allocation when `a` is
/// empty).
fn merge_sorted(a: &[DrawKey], b: &mut Vec<DrawKey>, out: &mut Vec<DrawKey>) {
    if a.is_empty() {
        std::mem::swap(b, out);
        return;
    }
    out.clear();
    out.reserve(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        if a[i].draw_order(&b[j]).is_le() {
            out.push(a[i]);
            i += 1;
        } else {
            out.push(b[j]);
            j += 1;
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
}

/// Writes the shadow-view buffer and the list of shadow passes.
fn write_shadow_views(
    viewport: &mut Viewport,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    cascades: &[FrameCascade],
    min_caster_texels: f32,
    lights: &LocalLights,
) {
    // Shadow views: the sun cascades this frame draws (a kept one has its map and no pass),
    // then spot maps, then point-light faces.
    viewport.shadow_passes.clear();
    let mut view_matrices = Vec::new();
    for (i, c) in cascades.iter().enumerate() {
        if !c.redraw {
            viewport.work.cascades_kept += 1;
            continue;
        }
        viewport.shadow_passes.push(ShadowPass {
            local: false,
            layer: i as u32,
            point: false,
            view: view_matrices.len() as u32,
            frustum: Frustum::cascade(c.cascade.clip_from_world),
            sphere: None,
            min_radius: min_caster_texels.max(0.0) * c.cascade.texel_size,
            draws: 0..0,
        });
        view_matrices.push(c.cascade.clip_from_world);
    }
    let local_views = lights
        .spot_views
        .iter()
        .enumerate()
        .map(|(i, v)| ((cascades.len() + i) as u32, false, v))
        .chain(
            lights
                .point_views
                .iter()
                .enumerate()
                .map(|(i, v)| (i as u32, true, v)),
        );
    for (layer, point, v) in local_views {
        viewport.shadow_passes.push(ShadowPass {
            local: true,
            layer,
            point,
            view: view_matrices.len() as u32,
            frustum: v.frustum,
            sphere: Some(v.sphere),
            min_radius: 0.0,
            draws: 0..0,
        });
        view_matrices.push(v.clip_from_world);
    }
    let mut view_bytes = vec![0u8; SHADOW_VIEW_STRIDE as usize * view_matrices.len().max(1)];
    for (i, m) in view_matrices.iter().enumerate() {
        let at = i * SHADOW_VIEW_STRIDE as usize;
        view_bytes[at..at + 64].copy_from_slice(bytemuck::bytes_of(m));
    }
    if write_growable(
        &mut viewport.shadow_view_buffer,
        &mut viewport.work,
        device,
        queue,
        &view_bytes,
    ) {
        viewport.shadow_view_group = None;
    }
}

/// Update the changed span of HUD instances. Image bindings are separate from
/// the vertex bytes, so rebuild the runs even when every instance is unchanged.
fn prepare_overlay(
    viewport: &mut Viewport,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    quads: &[OverlayQuad],
) {
    let size = Vec2::new(viewport.width as f32, viewport.height as f32);
    let clip = |p: Vec2| {
        let ndc = p / size * 2.0 - 1.0;
        [ndc.x, -ndc.y]
    };
    let data = &mut viewport.overlay_data;
    let mut first = quads.len();
    let mut end = 0;
    viewport.overlay_batches.clear();
    for (index, q) in quads.iter().enumerate() {
        let start = index as u32;
        let texture = q.image.map(|image| image.texture);
        match viewport.overlay_batches.last_mut() {
            Some(batch) if batch.texture == texture => batch.instances.end += 1,
            _ => viewport.overlay_batches.push(OverlayBatch {
                texture,
                instances: start..start + 1,
            }),
        }
        let (min, max) = (clip(q.position), clip(q.position + q.size));
        let half = q.size / 2.0;
        let radius = q.corner_radius.clamp(0.0, half.x.min(half.y));
        let (uv_min, uv_max) = q
            .image
            .map_or((Vec2::ZERO, Vec2::ZERO), |i| (i.uv_min, i.uv_max));
        let instance = OverlayInstance {
            clip: [min[0], min[1], max[0], max[1]],
            color: q.color.to_array(),
            shape: [half.x, half.y, radius],
            uv: [uv_min.x, uv_min.y, uv_max.x, uv_max.y],
        };
        if let Some(previous) = data.get_mut(index) {
            if bytemuck::bytes_of(previous) == bytemuck::bytes_of(&instance) {
                continue;
            }
            *previous = instance;
        } else {
            data.push(instance);
        }
        first = first.min(index);
        end = index + 1;
    }

    if end == 0 {
        return;
    }
    let stride = size_of::<OverlayInstance>();
    let buffer = &mut viewport.overlay_buffer;
    if buffer.reserve(device, (quads.len() * stride) as u64) {
        // A new buffer has no unchanged prefix.
        viewport.work.allocations += 1;
        first = 0;
        end = quads.len();
    }
    let bytes = bytemuck::cast_slice(&data[first..end]);
    queue.write_buffer(&buffer.buffer, (first * stride) as u64, bytes);
    viewport.work.upload_bytes += bytes.len() as u64;
}

/// Writes a per-frame buffer, counting the bytes and a replacement. Returns whether the buffer
/// was replaced.
fn write_growable(
    buffer: &mut Growable,
    work: &mut PrepareWork,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    bytes: &[u8],
) -> bool {
    work.upload_bytes += bytes.len() as u64;
    let grown = buffer.write(device, queue, bytes);
    work.allocations += u32::from(grown);
    grown
}

/// Frustum culling per view (Bevy `check_visibility` and the shadow views' culling): each view
/// keeps its own draws over a run of visible instance indices. Writes the visible-index buffer.
///
/// With `Culling::GpuIndirect`, a group with a GPU row is not tested here: each view gets one
/// indirect draw per row, over a run the compute pass fills. The runs take the start of the
/// visible-index buffer; the indices of the groups still culled here follow them.
fn cull_views(
    viewport: &mut Viewport,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    clip_from_world: Mat4,
    grouped: &Grouped,
    world: &World,
) {
    let reflection_views = viewport.reflections.as_ref().map_or(0, |r| r.planes.len()) as u32;
    let views = 1 + viewport.shadow_passes.len() as u32 + reflection_views;
    let gpu_instances: u32 = grouped.gpu_rows.iter().map(|r| r.count).sum();
    let gpu_region = views * gpu_instances;
    viewport.draws.clear();
    let mut scratch = std::mem::take(&mut viewport.cull_scratch);
    scratch.visible.clear();
    scratch.reached.clear();
    scratch.cut_views.clear();
    scratch
        .cut_views
        .resize(grouped.cut.instances.len(), [0; 4]);
    let mut culler = Culler {
        grouped,
        retained: &viewport.retained,
        gpu_region,
        scratch: &mut scratch,
        sphere: None,
        tests: 0,
        sphere_tests: 0,
        cell_tests: 0,
        small: 0,
        merged: 0,
        stamp: 0,
    };
    let camera = Frustum::camera(clip_from_world);
    viewport.main_draws = culler.cull(&mut viewport.draws, 0, ViewKind::Camera, &camera, None, 0.0);
    // The camera's water draws the main pass counts the reflection planes' water by (#357).
    if let Some(o) = viewport
        .reflections
        .as_mut()
        .and_then(|r| r.occlusion.as_mut())
    {
        let retained = &viewport.retained;
        o.count_draws(
            &viewport.draws[viewport.main_draws.clone()],
            viewport.main_draws.start,
            &culler.scratch.visible,
            gpu_region,
            |row| {
                if row < grouped.first_listed {
                    retained.obbs[row as usize]
                } else {
                    grouped.listed_obbs[(row - grouped.first_listed) as usize]
                }
            },
        );
    }
    for (i, pass) in viewport.shadow_passes.iter_mut().enumerate() {
        let kind = if pass.local {
            ViewKind::Local
        } else {
            ViewKind::Cascade(pass.layer)
        };
        pass.draws = culler.cull(
            &mut viewport.draws,
            1 + i as u32,
            kind,
            &pass.frustum,
            pass.sphere,
            pass.min_radius,
        );
    }
    // The water reflections' mirrored views (#228), after the shadow views.
    if let Some(r) = &mut viewport.reflections {
        let first = 1 + viewport.shadow_passes.len() as u32;
        let levels = r.settings().lod_bias;
        for (k, plane) in r.planes.iter_mut().enumerate() {
            let draws = culler.cull(
                &mut viewport.draws,
                first + k as u32,
                ViewKind::Camera,
                &plane.frustum,
                None,
                0.0,
            );
            // Coarser than the camera's levels (#294).
            let end =
                super::reflection::coarser_draws(&mut viewport.draws, draws.start, levels, world);
            plane.draws = draws.start..end;
        }
    }
    let Culler {
        tests,
        sphere_tests,
        cell_tests,
        small,
        merged,
        ..
    } = culler;
    let visible = &mut scratch.visible;
    let gpu_rows = &grouped.gpu_rows;
    // The camera's kept indices come first among those culled here.
    let main_visible: u32 = viewport.draws[viewport.main_draws.clone()]
        .iter()
        .filter(|d| d.gpu.is_none())
        .map(|d| d.instances.end - d.instances.start)
        .sum();
    let work = &mut viewport.work;
    work.views = views;
    work.bounds_tests = tests + sphere_tests;
    work.gpu_bounds_tests = u64::from(gpu_region);
    work.visible = main_visible;
    work.shadow_visible = visible.len() as u32 - main_visible;
    // The rows of the instances whose cut the compute pass draws, after every view's.
    let cut_base = gpu_region + visible.len() as u32;
    visible.extend(grouped.cut.instances.iter().map(|i| i.row));
    work.shadow_size_culled = small;
    work.cell_tests = cell_tests;
    work.virtual_draws_merged = merged;
    work.draws = viewport.main_draws.len() as u32;
    work.shadow_draws = (viewport.draws.len() - viewport.main_draws.len()) as u32;
    let triangles = |draws: &[Draw]| {
        draws
            .iter()
            .filter(|d| d.gpu.is_none())
            .map(|d| {
                u64::from(d.indices(world).len() as u32 / 3)
                    * u64::from(d.instances.end - d.instances.start)
            })
            .sum()
    };
    work.cpu_triangles = triangles(&viewport.draws[viewport.main_draws.clone()]);
    work.cpu_shadow_triangles = triangles(&viewport.draws[viewport.main_draws.end..]);
    if visible.is_empty() && gpu_region == 0 {
        visible.push(0);
    }
    let bytes: &[u8] = bytemuck::cast_slice(visible);
    work.upload_bytes += bytes.len() as u64;
    let offset = u64::from(gpu_region) * 4;
    let size = offset + bytes.len() as u64;
    let grown = viewport
        .visible_buffer
        .write_at(device, queue, offset, bytes, size);
    work.allocations += u32::from(grown);
    if grown {
        viewport.frame_group = None;
    }
    if viewport.gpu_culling.is_some() {
        GpuCulling::write_tables(viewport, device, queue, gpu_rows, clip_from_world);
    }
    if viewport.gpu_cut.is_some() {
        GpuCut::write(
            viewport,
            device,
            queue,
            world,
            &grouped.cut,
            CutCulled {
                views: &scratch.cut_views,
                visible_base: cut_base,
            },
            clip_from_world,
        );
    }
    viewport.cull_scratch = scratch;
}

/// One frame's culling state across its views (`cull_views`).
struct Culler<'a> {
    grouped: &'a Grouped,
    retained: &'a RetainedInstances,
    gpu_region: u32,
    scratch: &'a mut CullScratch,
    sphere: Option<(Vec3, f32)>,
    tests: u64,
    sphere_tests: u64,
    cell_tests: u64,
    small: u32,
    merged: u32,
    stamp: u32,
}

/// Per-view temporary storage reused by the next frame on the same viewport.
#[derive(Default)]
pub(super) struct CullScratch {
    /// The rows each view keeps, view after view.
    visible: Vec<u32>,
    /// The view being culled: what it keeps of the instances in cells, as (group, row).
    kept: Vec<(u32, u32)>,
    /// The view being culled: per group, where its kept rows in cells start in `in_cells` (a
    /// counting sort of `kept`; one more entry, the end).
    per_group: Vec<u32>,
    in_cells: Vec<u32>,
    /// Scratch for the counting sort.
    next: Vec<u32>,
    sphere_sides: Vec<Side>,
    /// Per instance row: 0 untested against `sphere`, 1 in range, 2 out.
    near: Vec<u8>,
    /// Per row position, the view whose walk of a cut last reached that cluster (`stamp`).
    reached: Vec<u32>,
    /// Per instance of a GPU-selected cut, a bit per view it draws into.
    cut_views: Vec<[u32; 4]>,
    /// The view being culled: per batch of a GPU-selected cut, whether an instance draws.
    cut_batches: Vec<bool>,
}

impl CullScratch {
    pub(super) fn memory(&self) -> u64 {
        ((self.visible.capacity()
            + self.per_group.capacity()
            + self.in_cells.capacity()
            + self.next.capacity()
            + self.reached.capacity())
            * size_of::<u32>()
            + self.kept.capacity() * size_of::<(u32, u32)>()
            + self.sphere_sides.capacity() * size_of::<Side>()
            + self.near.capacity()
            + self.cut_views.capacity() * size_of::<[u32; 4]>()
            + self.cut_batches.capacity() * size_of::<bool>()) as u64
    }
}

/// What one instance must pass in a view, besides what its cell already settled.
#[derive(Clone, Copy)]
struct Checks<'a> {
    /// The shadow view whose `ShadowCasting` to check.
    casting: Option<ViewKind>,
    frustum: Option<&'a Frustum>,
    sphere: Option<(Vec3, f32)>,
    min_radius: f32,
}

impl Culler<'_> {
    fn obb(&self, row: u32) -> &Obb {
        let first_listed = self.grouped.first_listed;
        if row < first_listed {
            &self.retained.obbs[row as usize]
        } else {
            &self.grouped.listed_obbs[(row - first_listed) as usize]
        }
    }

    fn shadow(&self, row: u32) -> ShadowCasting {
        shadow_at(
            &self.retained.shadows,
            &self.grouped.listed_shadows,
            self.grouped.first_listed,
            row,
        )
    }

    /// Whether the instance at `row` passes `checks`, counting the tests.
    fn passes(&mut self, row: u32, checks: Checks) -> bool {
        if let Some(view) = checks.casting {
            let shadow = self.shadow(row);
            let casts = match view {
                ViewKind::Camera => true,
                ViewKind::Cascade(cascade) => shadow.casts_into_cascade(cascade),
                ViewKind::Local => shadow.casts,
            };
            if !casts {
                return false;
            }
        }
        if let Some((centre, radius)) = checks.sphere {
            if self.scratch.near[row as usize] == 0 {
                self.sphere_tests += 1;
                let near = self.obb(row).intersects_sphere(centre, radius);
                self.scratch.near[row as usize] = if near { 1 } else { 2 };
            }
            if self.scratch.near[row as usize] == 2 {
                return false;
            }
        }
        if let Some(frustum) = checks.frustum {
            self.tests += 1;
            if !frustum.intersects(self.obb(row)) {
                return false;
            }
        }
        if checks.min_radius > 0.0 {
            let radius = if row < self.grouped.first_listed {
                self.retained.radii[row as usize]
            } else {
                self.obb(row).radius()
            };
            if radius < checks.min_radius {
                self.small += 1;
                return false;
            }
        }
        true
    }

    /// Culls every group for view `view` (0 the camera, of kind `kind`): what casts into it
    /// (`ShadowCasting`), lies in `frustum` and, for a
    /// local light's view, in its range `sphere`, and is at least `min_radius` large. The
    /// instances in grid cells are culled cell by cell, so a cell the view drops costs one test
    /// and its instances nothing. Returns the view's range of `draws`.
    fn cull(
        &mut self,
        draws: &mut Vec<Draw>,
        view: u32,
        kind: ViewKind,
        frustum: &Frustum,
        sphere: Option<(Vec3, f32)>,
        min_radius: f32,
    ) -> Range<usize> {
        let grouped = self.grouped;
        let retained = self.retained;
        let cells = &retained.grid.cells;
        if let Some((centre, radius)) = sphere
            && self.sphere != sphere
        {
            self.scratch.sphere_sides.clear();
            self.scratch
                .sphere_sides
                .extend(cells.iter().map(|c| c.sphere_side(centre, radius)));
            self.cell_tests += cells.len() as u64;
            self.scratch.near.clear();
            self.scratch
                .near
                .resize(grouped.first_listed as usize + grouped.listed_obbs.len(), 0);
            self.sphere = sphere;
        }

        // The instances in cells, cell by cell.
        self.scratch.kept.clear();
        self.cell_tests += cells.len() as u64;
        for (c, cell) in cells.iter().enumerate() {
            let in_frustum = cell.frustum_side(frustum);
            let in_range = sphere.map_or(Side::In, |_| self.scratch.sphere_sides[c]);
            let large_enough = cell.size_side(min_radius);
            let casting = cell.casting_side(kind);
            if in_frustum == Side::Out || in_range == Side::Out || casting == Side::Out {
                continue;
            }
            let checks = Checks {
                casting: (casting != Side::In).then_some(kind),
                frustum: (in_frustum != Side::In).then_some(frustum),
                sphere: sphere.filter(|_| in_range != Side::In),
                min_radius: if large_enough == Side::In {
                    0.0
                } else {
                    min_radius
                },
            };
            let whole =
                checks.casting.is_none() && checks.frustum.is_none() && checks.sphere.is_none();
            for member in retained.grid.members(c) {
                let of = &grouped.draw_groups[member.draw as usize];
                let group = of.of(kind);
                if grouped.groups[of.own as usize].gpu.is_some()
                    && retained.shadows[member.slot as usize] == ShadowCasting::ALL
                {
                    continue;
                }
                if whole && large_enough == Side::Out {
                    self.small += 1;
                } else if whole && large_enough == Side::In || self.passes(member.slot, checks) {
                    self.scratch.kept.push((group, member.slot));
                }
            }
        }
        // The instances in no cell with a shadow proxy.
        let checks = Checks {
            casting: Some(kind),
            frustum: Some(frustum),
            sphere,
            min_radius,
        };
        for p in &grouped.proxied {
            if self.passes(p.row, checks) {
                self.scratch.kept.push((p.groups.of(kind), p.row));
            }
        }

        // Sorted into their groups (a counting sort: stable, so cell order within a group):
        // group `g`'s kept rows in cells are `in_cells[per_group[g]..per_group[g + 1]]`.
        self.scratch.per_group.clear();
        self.scratch.per_group.resize(grouped.groups.len() + 1, 0);
        for &(group, _) in &self.scratch.kept {
            self.scratch.per_group[group as usize + 1] += 1;
        }
        for g in 0..grouped.groups.len() {
            self.scratch.per_group[g + 1] += self.scratch.per_group[g];
        }
        self.scratch.in_cells.clear();
        self.scratch.in_cells.resize(self.scratch.kept.len(), 0);
        self.scratch.next.clear();
        self.scratch.next.extend_from_slice(&self.scratch.per_group);
        for &(group, row) in &self.scratch.kept {
            let at = &mut self.scratch.next[group as usize];
            self.scratch.in_cells[*at as usize] = row;
            *at += 1;
        }

        // The cuts: each instance checked once for this view (`ShadowCasting`, size), then its
        // tree of groups walked with the view's bounds, marking the clusters it reaches.
        self.stamp += 1;
        if self.scratch.reached.len() < grouped.rows.len() {
            self.scratch.reached.resize(grouped.rows.len(), 0);
        }
        let own = Checks {
            frustum: None,
            sphere: None,
            ..checks
        };
        // A cut the compute pass selects: the instance's own checks alone, as a bit for the
        // view; the pass then tests its groups against the view.
        self.scratch.cut_batches.clear();
        self.scratch
            .cut_batches
            .resize(grouped.cut.batches.len(), false);
        for (i, instance) in grouped.cut.instances.iter().enumerate() {
            if self.passes(instance.row, own) {
                self.scratch.cut_views[i][view as usize / 32] |= 1 << (view % 32);
                self.scratch.cut_batches[instance.batch as usize] = true;
            }
        }
        for instance in &grouped.virtual_instances {
            if !self.passes(instance.row, own) {
                continue;
            }
            let m = instance.world_from_local;
            let scale = crate::virtual_geometry::largest_scale(&m);
            let (reached, stamp) = (&mut self.scratch.reached, self.stamp);
            self.tests += u64::from(instance.table.visible(
                &instance.selected,
                |bounds| {
                    // The box around the group's sphere, under the instance's transform.
                    let around = Obb::new(
                        crate::cull::Aabb {
                            center: bounds.center,
                            half_extents: Vec3::splat(bounds.radius),
                        },
                        m,
                    );
                    let centre = m.transform_point3(bounds.center);
                    let radius = bounds.radius * scale;
                    let (mut out, mut inside) = frustum.obb_side(&around);
                    if let Some((light, range)) = sphere {
                        let d = centre.distance(light);
                        out |= d > range + radius;
                        inside &= d + radius < range;
                    }
                    (out, inside && !out)
                },
                |cluster| reached[instance.positions[&cluster] as usize] = stamp,
            ));
        }

        // Each group's draw: its kept rows in cells (and proxies), then its instances culled
        // one by one. A group the GPU culls gets its indirect draw, and a CPU draw for those of
        // its instances that cast other than by default.
        let start = draws.len();
        let gpu_row_count = grouped.gpu_rows.len() as u32;
        for (g, group) in grouped.groups.iter().enumerate() {
            // A GPU-selected cut's batch: the draws the compute pass counts for this view.
            if let Some(CutDraw { args: batch, .. }) = group.cut {
                let CutBatch { first, max } = grouped.cut.batches[batch as usize];
                if self.scratch.cut_batches[batch as usize] {
                    draws.push(Draw {
                        cut: Some(CutDraw {
                            args: view * grouped.cut.args_per_view() + first,
                            count: view * grouped.cut.batches.len() as u32 + batch,
                            max,
                        }),
                        ..group.clone()
                    });
                }
                continue;
            }
            if let Some(row) = group.gpu {
                draws.push(Draw {
                    instances: 0..0,
                    gpu: Some(view * gpu_row_count + row),
                    ..group.clone()
                });
            }
            let first = self.scratch.visible.len() as u32;
            let cells = self.scratch.per_group[g] as usize..self.scratch.per_group[g + 1] as usize;
            self.scratch
                .visible
                .extend_from_slice(&self.scratch.in_cells[cells]);
            for position in group.instances.clone() {
                let row = grouped.rows[position as usize];
                // A cut's cluster: whether this view's walk of the cut reached it.
                let passes = if group.indices.is_some() {
                    self.scratch.reached[position as usize] == self.stamp
                } else {
                    let on_cpu = group.gpu.is_none() || self.shadow(row) != ShadowCasting::ALL;
                    on_cpu && self.passes(row, checks)
                };
                if passes {
                    self.scratch.visible.push(row);
                }
            }
            let end = self.scratch.visible.len() as u32;
            if end > first {
                // A cluster of the same instance and draw right after the previous one's indices
                // extends that draw.
                if let (Some(indices), Some(last)) = (&group.indices, draws[start..].last_mut())
                    && end - first == 1
                    && last.instances.len() == 1
                    && last.gpu.is_none()
                    && last
                        .indices
                        .as_ref()
                        .is_some_and(|r| r.end == indices.start)
                    && (last.phase, last.face, last.material, last.mesh)
                        == (group.phase, group.face, group.material, group.mesh)
                    && self.scratch.visible[(last.instances.start - self.gpu_region) as usize]
                        == self.scratch.visible[first as usize]
                {
                    last.indices.as_mut().expect("checked").end = indices.end;
                    self.scratch.visible.pop();
                    self.merged += 1;
                } else {
                    draws.push(Draw {
                        instances: first + self.gpu_region..end + self.gpu_region,
                        gpu: None,
                        ..group.clone()
                    });
                }
            }
        }
        start..draws.len()
    }
}

#[cfg(test)]
mod proxy_work;
