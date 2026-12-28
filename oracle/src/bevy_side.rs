//! The Bevy side of a scenario: a headless Bevy app renders the scene into an image, saves a
//! screenshot after warm-up, then records per-frame GPU time from `RenderDiagnosticsPlugin`
//! timestamp spans.
//!
//! Each Bevy app runs in its own process (`oracle --bevy-side <scenario>`), because a Bevy
//! renderer cannot be created twice in one process.

use crate::content::Geometry;
use crate::particles::{self, Emitter, ParticleScenario, Spawn, Velocity as ParticleVelocity};
use crate::scenarios::Scenario;
use bevy::time::TimeUpdateStrategy;
use bevy::{
    app::{AppExit, ScheduleRunnerPlugin},
    camera::{Exposure, Hdr, RenderTarget},
    core_pipeline::prepass::DepthPrepass,
    diagnostic::DiagnosticsStore,
    light::{
        Atmosphere, AtmosphereEnvironmentMapLight, CascadeShadowConfigBuilder,
        DirectionalLightShadowMap, EnvironmentMapLight, GlobalAmbientLight, IrradianceVolume,
        LightProbe, PointLightShadowMap, ShadowFilteringMethod, SunDisk,
        atmosphere::ScatteringMedium,
    },
    pbr::{AtmosphereSettings, ExtendedMaterial, MaterialExtension},
    prelude::*,
    render::{
        RenderApp, RenderPlugin, RenderStartup,
        batching::gpu_preprocessing::GpuPreprocessingSupport,
        diagnostic::RenderDiagnosticsPlugin,
        occlusion_culling::OcclusionCulling,
        render_resource::{
            AsBindGroup, Extent3d, TextureDataOrder, TextureDimension, TextureFormat,
            TextureViewDescriptor, TextureViewDimension,
        },
        renderer::{RenderContext, RenderGraph, RenderGraphSystems, RenderQueue},
        settings::{RenderCreation, WgpuFeatures, WgpuSettings},
        view::{
            DebandDither, Msaa, Tonemapping,
            screenshot::{Screenshot, ScreenshotCaptured},
        },
    },
    shader::ShaderRef,
    ui_render::UiAntiAlias,
    window::ExitCondition,
};
use bevy::{
    asset::RenderAssetUsages,
    camera::visibility::NoFrustumCulling,
    image::{ImageSampler, ImageSamplerDescriptor},
    mesh::{
        Indices, PrimitiveTopology, UvChannel, VertexAttributeValues,
        skinning::{SkinnedMesh, SkinnedMeshInverseBindposes},
    },
    render::render_resource::Face,
};
use bevy_hanabi as hanabi;
use render_engine::particles::{Orient, ParticleBlend, TextureMapping};
use render_engine::{
    material::{
        AlphaMode as EngineAlphaMode, BackFaceNormals, ParallaxMappingMethod as EngineParallax,
        TextureData,
    },
    mesh::{MeshData, Shape},
    scene::{
        Cubemap, FogFalloff as EngineFogFalloff, LightShadows, ShadowFilter,
        Tonemapping as EngineTonemapping,
    },
};
use std::{
    path::PathBuf,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

/// Frames rendered before the screenshot so pipelines and shadow maps are settled.
const WARMUP_FRAMES: u32 = 30;

/// What the Bevy run produced.
#[derive(Default)]
pub struct BevyRun {
    pub rgba: Option<(u32, u32, Vec<u8>)>,
    /// GPU milliseconds per timed frame (sum of the top-level render diagnostic spans).
    pub gpu_ms: Vec<f64>,
    /// Top-level span paths that made up the sum (for the report).
    pub spans: Vec<String>,
    /// Captures from the experimental timeline; absent in normal oracle runs.
    pub captures: Vec<(u32, Vec<u8>)>,
    /// Main-thread frame intervals (not isolated render submission time).
    pub cpu_frame_ms: Vec<f64>,
    /// Per-pass GPU samples, with the same timestamp interpretation as gpu_ms.
    pub pass_gpu_ms: std::collections::BTreeMap<String, Vec<f64>>,
    /// Render-thread CPU diagnostic spans, if emitted by Bevy.
    pub cpu_render_span_ms: Vec<f64>,
    /// GPU pipeline statistics (actual shader/clipper work), when supported.
    pub pipeline_counts: std::collections::BTreeMap<String, Vec<f64>>,
    /// Whether this adapter can run Bevy's GPU occlusion path at all.
    pub occlusion_supported: Option<bool>,
}

/// Three *equivalent* Bevy configurations; the production renderer is not affected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OcclusionMode {
    Baseline,
    Depth,
    Hiz,
}

impl OcclusionMode {
    pub const ALL: [Self; 3] = [Self::Baseline, Self::Depth, Self::Hiz];

    pub fn id(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::Depth => "depth",
            Self::Hiz => "hiz",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OcclusionView {
    Stationary,
    Moving,
    Cut,
}

impl OcclusionView {
    pub const ALL: [Self; 3] = [Self::Stationary, Self::Moving, Self::Cut];

    pub fn id(self) -> &'static str {
        match self {
            Self::Stationary => "stationary",
            Self::Moving => "moving",
            Self::Cut => "cut",
        }
    }
}

const BENCH_CAPTURE_FRAMES: [u32; 7] = [30, 31, 32, 33, 34, 36, 44];

#[derive(Resource)]
struct OcclusionBench {
    view: OcclusionView,
    eye: Vec3,
    target: Vec3,
}

/// Pure, deterministic camera schedule, shared by every Bevy mode. Capturing
/// immediately after frame 30 exposes previous-frame visibility lag on cuts.
fn bench_camera_pose(view: OcclusionView, frame: u32, eye: Vec3, target: Vec3) -> (Vec3, Vec3) {
    match view {
        OcclusionView::Stationary => (eye, target),
        OcclusionView::Moving => {
            let dx = 7.0 * ((frame.saturating_sub(30) as f32) * 0.035).sin();
            (eye + Vec3::X * dx, target + Vec3::X * (dx * 0.3))
        }
        OcclusionView::Cut if frame > 30 => (
            eye + Vec3::new(-14.0, -1.0, -28.0),
            target + Vec3::new(4.0, 0.0, -20.0),
        ),
        OcclusionView::Cut => (eye, target),
    }
}

fn update_bench_camera(
    plan: Res<Plan>,
    bench: Res<OcclusionBench>,
    mut cameras: Query<&mut Transform, With<Camera3d>>,
) {
    let (eye, target) = bench_camera_pose(bench.view, plan.frame + 1, bench.eye, bench.target);
    for mut transform in &mut cameras {
        *transform = Transform::from_translation(eye).looking_at(target, Vec3::Y);
    }
}

fn record_occlusion_support(support: Res<GpuPreprocessingSupport>, shared: Res<Shared>) {
    shared.0.lock().unwrap().occlusion_supported = Some(support.is_culling_supported());
}

#[derive(Resource, Clone)]
struct Shared(Arc<Mutex<BevyRun>>);

#[derive(Resource)]
struct Plan {
    frame: u32,
    timed_frames: u32,
}

fn v3(v: render_engine::glam::Vec3) -> Vec3 {
    Vec3::from_array(v.to_array())
}

fn linear(v: render_engine::glam::Vec3) -> Color {
    Color::linear_rgb(v.x, v.y, v.z)
}

/// The same texels as render-engine uploads, as a cube `Image` with Bevy's default sampler (what
/// Bevy's KTX2 loader produces from the file).
fn cube_image(cube: &Cubemap) -> Image {
    let mut image = Image {
        data: Some(cube.levels.concat()),
        data_order: TextureDataOrder::MipMajor,
        texture_view_descriptor: Some(TextureViewDescriptor {
            dimension: Some(TextureViewDimension::Cube),
            ..default()
        }),
        ..default()
    };
    let desc = &mut image.texture_descriptor;
    desc.size = Extent3d {
        width: cube.size,
        height: cube.size,
        depth_or_array_layers: 6,
    };
    desc.mip_level_count = cube.levels.len() as u32;
    desc.format = cube.format;
    image
}

/// An irradiance volume's voxels as Bevy's 3D texture, (x, 2 y, 3 z) texels.
fn voxel_image(voxels: &render_engine::irradiance_volume::IrradianceVoxels) -> Image {
    let n = voxels.resolution();
    Image::new(
        Extent3d {
            width: n.x,
            height: 2 * n.y,
            depth_or_array_layers: 3 * n.z,
        },
        TextureDimension::D3,
        voxels
            .texels()
            .iter()
            .flat_map(|t| t.to_le_bytes())
            .collect(),
        TextureFormat::Rgb9e5Ufloat,
        RenderAssetUsages::RENDER_WORLD,
    )
}

/// The same vertex attributes and indices render-engine uploads, as a Bevy `Mesh`.
fn mesh(m: &MeshData) -> Mesh {
    let arrays3 =
        |v: &[render_engine::glam::Vec3]| v.iter().map(|v| v.to_array()).collect::<Vec<_>>();
    let arrays4 =
        |v: &[render_engine::glam::Vec4]| v.iter().map(|v| v.to_array()).collect::<Vec<_>>();
    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, arrays3(&m.positions))
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, arrays3(&m.normals))
    .with_inserted_indices(Indices::U32(m.indices.clone()));
    if !m.uvs.is_empty() {
        let uvs: Vec<[f32; 2]> = m.uvs.iter().map(|v| v.to_array()).collect();
        mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    }
    // The second UV set (#337).
    if !m.uvs_1.is_empty() {
        let uvs: Vec<[f32; 2]> = m.uvs_1.iter().map(|v| v.to_array()).collect();
        mesh.insert_attribute(Mesh::ATTRIBUTE_UV_1, uvs);
    }
    if !m.tangents.is_empty() {
        mesh.insert_attribute(Mesh::ATTRIBUTE_TANGENT, arrays4(&m.tangents));
    }
    if !m.colors.is_empty() {
        mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, arrays4(&m.colors));
    }
    if !m.joints.is_empty() {
        mesh.insert_attribute(
            Mesh::ATTRIBUTE_JOINT_INDEX,
            VertexAttributeValues::Uint16x4(m.joints.clone()),
        );
        mesh.insert_attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT, arrays4(&m.weights));
    }
    mesh
}

/// render-engine's UV set as Bevy's (#337).
fn uv_channel(c: render_engine::material::UvChannel) -> UvChannel {
    match c {
        render_engine::material::UvChannel::Uv0 => UvChannel::Uv0,
        render_engine::material::UvChannel::Uv1 => UvChannel::Uv1,
    }
}

fn mat4(m: render_engine::glam::Mat4) -> Mat4 {
    Mat4::from_cols_array(&m.to_cols_array())
}

/// The same texels, mip chain and sampler render-engine uploads, as a Bevy `Image`.
fn texture_image(t: &TextureData) -> Image {
    let s = t.sampler;
    let mut image = Image {
        data: Some(t.levels.concat()),
        data_order: TextureDataOrder::MipMajor,
        sampler: ImageSampler::Descriptor(ImageSamplerDescriptor::from(
            render_engine::wgpu::SamplerDescriptor {
                address_mode_u: s.address_mode_u,
                address_mode_v: s.address_mode_v,
                mag_filter: s.mag_filter,
                min_filter: s.min_filter,
                mipmap_filter: s.mipmap_filter,
                // The oracle uploads at the world's default level, 1.
                anisotropy_clamp: s.anisotropy(1),
                ..default()
            },
        )),
        ..default()
    };
    let desc = &mut image.texture_descriptor;
    desc.size = Extent3d {
        width: t.width,
        height: t.height,
        depth_or_array_layers: 1,
    };
    desc.mip_level_count = t.levels.len() as u32;
    desc.format = t.format;
    image
}

/// A windowless Bevy app that renders as fast as it can, with GPU timestamp spans.
fn headless_app() -> App {
    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .build()
            // bevy_hanabi enables Bevy's `x11` feature, which brings in winit; the oracle has no
            // window, and winit fails without a display (CI).
            .disable::<bevy::winit::WinitPlugin>()
            .set(WindowPlugin {
                primary_window: None,
                exit_condition: ExitCondition::DontExit,
                close_when_requested: false,
                ..default()
            })
            .set(RenderPlugin {
                render_creation: RenderCreation::Automatic(Box::new(WgpuSettings {
                    // Timestamp spans need these; adapters without them record CPU time only.
                    features: WgpuFeatures::TIMESTAMP_QUERY
                        | WgpuFeatures::TIMESTAMP_QUERY_INSIDE_ENCODERS
                        | WgpuFeatures::TIMESTAMP_QUERY_INSIDE_PASSES,
                    ..default()
                })),
                synchronous_pipeline_compilation: true,
                ..default()
            }),
    )
    .add_plugins((
        ScheduleRunnerPlugin::run_loop(Duration::ZERO),
        RenderDiagnosticsPlugin,
    ));
    app
}

/// Sum of the frame's top-level GPU spans (`render/<span>/elapsed_gpu`) and their paths, or
/// `None` before the first spans arrive.
fn frame_diagnostic_samples(
    store: &DiagnosticsStore,
    field: &str,
    top_level_only: bool,
) -> Vec<(String, f64)> {
    let mut spans = Vec::new();
    for d in store.iter() {
        let path = d.path().as_str();
        let parts: Vec<&str> = path.split('/').collect();
        // Timing spans nest; only top-level timings can be summed without
        // double-counting. Pipeline statistics belong to individual passes.
        if parts.len() >= 3
            && parts[0] == "render"
            && parts.last() == Some(&field)
            && (!top_level_only || parts.len() == 3)
            && let Some(latest) = d.measurement()
        {
            // Spans that share a name in one frame (the early and the late
            // `per_view_shadow_pass`) arrive as several measurements stamped with the same
            // sync time; `measurement()` alone would keep only the last of them.
            let ms: f64 = d
                .measurements()
                .filter(|m| m.time == latest.time)
                .map(|m| m.value)
                .sum();
            spans.push((path.to_string(), ms));
        }
    }
    spans
}

fn frame_gpu_samples(store: &DiagnosticsStore) -> Vec<(String, f64)> {
    frame_diagnostic_samples(store, "elapsed_gpu", true)
}

fn frame_gpu_ms(store: &DiagnosticsStore) -> Option<(f64, Vec<String>)> {
    let spans = frame_gpu_samples(store);
    (!spans.is_empty()).then(|| {
        let total = spans.iter().map(|(_, ms)| ms).sum();
        (total, spans.into_iter().map(|(name, _)| name).collect())
    })
}

/// The camera's optional effects a scenario turns on (`scenarios::bloom_settings`,
/// `scenarios::ssao_settings`).
#[derive(Clone, Copy, Default)]
struct Effects {
    bloom: Option<render_engine::renderer::Bloom>,
    ssao: Option<render_engine::renderer::AmbientOcclusion>,
    /// `scenarios::color_grading_settings` (#275): the grading and whether to deband.
    grading: Option<(render_engine::grading::ColorGrading, bool)>,
    /// `scenarios::taa_settings` (#356): Bevy's temporal anti-aliasing, without MSAA.
    taa: bool,
}

/// A temporal anti-aliasing scenario's camera, frame by frame (`scenarios::taa_path`).
#[derive(Resource)]
struct TaaPath(Vec<render_engine::scene::Camera>);

/// Temporal anti-aliasing's scenarios (#356): the camera on its path at the frame `drive` counts
/// (from 1, so the path's frame 0 is the first), the history started over at
/// `scenarios::TAA_RESET_FRAME` as render-engine's side does; held at the path's end after it.
fn follow_taa_path(
    plan: Res<Plan>,
    path: Option<Res<TaaPath>>,
    mut cameras: Query<
        (
            &mut Transform,
            &mut bevy::anti_alias::taa::TemporalAntiAliasing,
        ),
        With<Camera3d>,
    >,
) {
    let Some(path) = path else { return };
    let frame = plan.frame.saturating_sub(1);
    let cam = path.0[(frame as usize).min(path.0.len() - 1)];
    for (mut transform, mut taa) in &mut cameras {
        *transform =
            Transform::from_translation(v3(cam.eye)).looking_at(v3(cam.target), v3(cam.up));
        if frame == crate::scenarios::TAA_RESET_FRAME {
            taa.reset = true;
        }
    }
}

pub fn run(scenario: Scenario, timed_frames: u32) -> BevyRun {
    let shared = Shared(Arc::new(Mutex::new(BevyRun::default())));
    let (width, height) = (scenario.width, scenario.height);
    let bloom = crate::scenarios::bloom_settings(scenario.name);
    let ssao = crate::scenarios::ssao_settings(scenario.name);
    let grading = crate::scenarios::color_grading_settings(scenario.name);
    let taa = crate::scenarios::taa_settings(scenario.name).is_some();
    let path = TaaPath(
        (0..=crate::scenarios::TAA_CAPTURE_FRAME)
            .map(|frame| crate::scenarios::taa_path(&scenario, frame))
            .collect(),
    );
    let Scenario {
        scene,
        objects,
        assets,
        ..
    } = scenario;

    let mut app = headless_app();
    app.insert_resource(shared.clone()).insert_resource(Plan {
        frame: 0,
        timed_frames,
    });
    insert_scene_resources(&mut app, &scene);
    app.add_systems(Startup, move |mut set: SceneSet| {
        set.spawn(
            (width, height),
            &scene,
            &objects,
            &assets,
            None,
            Effects {
                bloom,
                ssao,
                grading,
                taa,
            },
        );
    })
    .add_systems(Update, (drive, follow_taa_path).chain());
    if taa {
        app.insert_resource(path);
    }

    app.run();
    let mut run = shared.0.lock().unwrap();
    std::mem::take(&mut *run)
}

/// An isolated Bevy process per configuration. These runs are diagnostic only:
/// neither their images nor their times enter the regular oracle ratchets.
pub fn run_occlusion_bench(
    scenario: Scenario,
    timed_frames: u32,
    mode: OcclusionMode,
    view: OcclusionView,
) -> BevyRun {
    let shared = Shared(Arc::new(Mutex::new(BevyRun::default())));
    let (width, height) = (scenario.width, scenario.height);
    let Scenario {
        scene,
        objects,
        assets,
        ..
    } = scenario;
    let mut app = headless_app();
    app.sub_app_mut(RenderApp)
        .insert_resource(shared.clone())
        .add_systems(RenderStartup, record_occlusion_support);
    app.insert_resource(shared.clone())
        .insert_resource(Plan {
            frame: 0,
            timed_frames,
        })
        .insert_resource(OcclusionBench {
            view,
            eye: v3(scene.camera.eye),
            target: v3(scene.camera.target),
        });
    insert_scene_resources(&mut app, &scene);
    app.add_systems(Startup, move |mut set: SceneSet| {
        set.spawn(
            (width, height),
            &scene,
            &objects,
            &assets,
            Some(mode),
            Effects::default(),
        );
    })
    .add_systems(Update, (update_bench_camera, drive_bench).chain());
    app.run();
    let mut run = shared.0.lock().unwrap();
    std::mem::take(&mut *run)
}

/// The scene's global lighting resources: ambient light and shadow-map sizes.
fn insert_scene_resources(app: &mut App, scene: &render_engine::scene::Scene) {
    app.insert_resource(GlobalAmbientLight {
        color: linear(scene.ambient.color),
        brightness: scene.ambient.brightness,
        ..default()
    })
    .insert_resource(DirectionalLightShadowMap {
        size: scene.shadow_maps.directional as usize,
    })
    .insert_resource(PointLightShadowMap {
        size: scene.shadow_maps.point as usize,
    });
}

/// What [`SceneSet::spawn`] spawns into.
#[derive(bevy::ecs::system::SystemParam)]
struct SceneSet<'w, 's> {
    commands: Commands<'w, 's>,
    images: ResMut<'w, Assets<Image>>,
    meshes: ResMut<'w, Assets<Mesh>>,
    materials: ResMut<'w, Assets<StandardMaterial>>,
    media: ResMut<'w, Assets<ScatteringMedium>>,
    bindposes: ResMut<'w, Assets<SkinnedMeshInverseBindposes>>,
}

impl SceneSet<'_, '_> {
    /// The render target (as [`TargetImage`]), the camera, lights and objects of a scene, field
    /// by field. Returns the Bevy images of the scene's textures, in [`content::Assets`] order.
    ///
    /// [`content::Assets`]: crate::content::Assets
    fn spawn(
        &mut self,
        (width, height): (u32, u32),
        scene: &render_engine::scene::Scene,
        objects: &[crate::content::MeshInstance],
        assets: &crate::content::Assets,
        mode: Option<OcclusionMode>,
        Effects {
            bloom,
            ssao,
            grading,
            taa,
        }: Effects,
    ) -> Vec<Handle<Image>> {
        let SceneSet {
            commands,
            images,
            meshes,
            materials,
            media,
            bindposes,
        } = self;
        let target = images.add(Image::new_target_texture(
            width,
            height,
            TextureFormat::Rgba8UnormSrgb,
            None,
        ));
        commands.insert_resource(TargetImage(target.clone()));
        let cam = scene.camera;
        let mut camera = commands.spawn((
            Camera3d::default(),
            Camera {
                clear_color: ClearColorConfig::Custom(linear(scene.clear_color)),
                ..default()
            },
            RenderTarget::Image(target.into()),
            Projection::Perspective(PerspectiveProjection {
                fov: cam.fov_y,
                near: cam.near,
                ..default()
            }),
            Exposure { ev100: cam.ev100 },
            Hdr,
            match cam.tonemapping {
                EngineTonemapping::AcesFitted => Tonemapping::AcesFitted,
                EngineTonemapping::TonyMcMapface => Tonemapping::TonyMcMapface,
                EngineTonemapping::AgX => Tonemapping::AgX,
            },
            DebandDither::Disabled,
            Msaa::Sample4,
            match cam.shadow_filter {
                ShadowFilter::Hardware2x2 => ShadowFilteringMethod::Hardware2x2,
                ShadowFilter::Gaussian => ShadowFilteringMethod::Gaussian,
            },
            Transform::from_translation(v3(cam.eye)).looking_at(v3(cam.target), v3(cam.up)),
        ));
        match mode {
            Some(OcclusionMode::Depth) => {
                camera.insert(DepthPrepass);
            }
            Some(OcclusionMode::Hiz) => {
                camera.insert((DepthPrepass, OcclusionCulling));
            }
            _ => {}
        }
        if let Some(b) = bloom {
            use bevy::post_process::bloom::{Bloom, BloomCompositeMode, BloomPrefilter};
            camera.insert(Bloom {
                intensity: b.intensity,
                low_frequency_boost: b.low_frequency_boost,
                low_frequency_boost_curvature: b.low_frequency_boost_curvature,
                high_pass_frequency: b.high_pass_frequency,
                prefilter: BloomPrefilter {
                    threshold: b.threshold,
                    threshold_softness: b.threshold_softness,
                },
                composite_mode: match b.composite {
                    render_engine::renderer::BloomComposite::EnergyConserving => {
                        BloomCompositeMode::EnergyConserving
                    }
                    render_engine::renderer::BloomComposite::Additive => {
                        BloomCompositeMode::Additive
                    }
                },
                max_mip_dimension: b.max_mip_dimension,
                scale: Vec2::ONE,
            });
        }
        if let Some((g, dither)) = grading {
            // Colour grading (#275): Bevy's own, field by field.
            use bevy::render::view::{ColorGrading, ColorGradingGlobal, ColorGradingSection};
            let section = |s: render_engine::grading::ColorGradingSection| ColorGradingSection {
                saturation: s.saturation,
                contrast: s.contrast,
                gamma: s.gamma,
                gain: s.gain,
                lift: s.lift,
            };
            camera.insert(ColorGrading {
                global: ColorGradingGlobal {
                    exposure: g.global.exposure,
                    temperature: g.global.temperature,
                    tint: g.global.tint,
                    hue: g.global.hue,
                    post_saturation: g.global.post_saturation,
                    midtones_range: g.global.midtones_range.x..g.global.midtones_range.y,
                },
                shadows: section(g.shadows),
                midtones: section(g.midtones),
                highlights: section(g.highlights),
            });
            if dither {
                camera.insert(DebandDither::Enabled);
            }
        }
        if let Some(a) = ssao {
            use bevy::pbr::{ScreenSpaceAmbientOcclusion, ScreenSpaceAmbientOcclusionQualityLevel};
            use render_engine::renderer::AmbientOcclusionQuality as Q;
            // Bevy's SSAO runs only without MSAA (it then adds the depth and normal prepasses).
            camera.insert((
                Msaa::Off,
                ScreenSpaceAmbientOcclusion {
                    quality_level: match a.quality {
                        Q::Low => ScreenSpaceAmbientOcclusionQualityLevel::Low,
                        Q::Medium => ScreenSpaceAmbientOcclusionQualityLevel::Medium,
                        Q::High => ScreenSpaceAmbientOcclusionQualityLevel::High,
                        Q::Ultra => ScreenSpaceAmbientOcclusionQualityLevel::Ultra,
                        Q::Custom {
                            slice_count,
                            samples_per_slice_side,
                        } => ScreenSpaceAmbientOcclusionQualityLevel::Custom {
                            slice_count,
                            samples_per_slice_side,
                        },
                    },
                    radius: a.radius,
                    constant_object_thickness: a.thickness,
                },
            ));
        }
        if taa {
            // Bevy's temporal anti-aliasing requires MSAA off (#356).
            camera.insert((
                Msaa::Off,
                bevy::anti_alias::taa::TemporalAntiAliasing::default(),
            ));
        }
        let camera_id = camera.id();
        if !scene.overlay.is_empty() && scene.overlay.iter().all(|q| q.corner_radius <= 0.0) {
            // Square quads hard-edged (render-engine's anti-aliasing leaves whole-pixel edges
            // hard too); rounded ones anti-aliased as render-engine does.
            camera.insert(UiAntiAlias::Off);
        }
        if let Some(env) = &scene.environment {
            camera.insert(EnvironmentMapLight {
                diffuse_map: images.add(cube_image(&env.diffuse)),
                specular_map: images.add(cube_image(&env.specular)),
                intensity: env.intensity,
                ..default()
            });
        }
        if let Some(fog) = scene.fog {
            let rgba = |v: render_engine::glam::Vec4| Color::linear_rgba(v.x, v.y, v.z, v.w);
            camera.insert(DistanceFog {
                color: rgba(fog.color),
                directional_light_color: rgba(fog.directional_light_color),
                directional_light_exponent: fog.directional_light_exponent,
                falloff: match fog.falloff {
                    EngineFogFalloff::Linear { start, end } => FogFalloff::Linear { start, end },
                    EngineFogFalloff::Exponential { density } => {
                        FogFalloff::Exponential { density }
                    }
                    EngineFogFalloff::ExponentialSquared { density } => {
                        FogFalloff::ExponentialSquared { density }
                    }
                    EngineFogFalloff::Atmospheric {
                        extinction,
                        inscattering,
                    } => FogFalloff::Atmospheric {
                        extinction: v3(extinction),
                        inscattering: v3(inscattering),
                    },
                },
            });
        }
        let disk = |d: render_engine::scene::SunDisk| SunDisk {
            angular_size: d.angular_size,
            intensity: d.intensity,
        };
        if let Some(sky) = scene.sky {
            camera.insert(AtmosphereSettings::default());
            if let Some(intensity) = sky.environment_intensity {
                camera.insert(AtmosphereEnvironmentMapLight {
                    intensity,
                    ..default()
                });
            }
            // Bevy's Earth atmosphere, placed by its hook 6 360 km below the origin.
            commands.spawn(Atmosphere {
                ground_albedo: v3(sky.ground_albedo),
                ..Atmosphere::earth(media.add(ScatteringMedium::earth(256, 256)))
            });
        }
        if let Some(sun) = scene.sun {
            let mut light = commands.spawn((
                DirectionalLight {
                    color: linear(sun.color),
                    illuminance: sun.illuminance,
                    shadow_maps_enabled: sun.shadows.is_some(),
                    ..default()
                },
                Transform::default().looking_to(v3(sun.direction), Vec3::Y),
            ));
            if let Some(sky) = scene.sky {
                light.insert(disk(sky.sun_disk));
            }
            if let Some(s) = sun.shadows {
                light.insert((CascadeShadowConfigBuilder {
                    num_cascades: s.num_cascades,
                    minimum_distance: s.min_distance,
                    maximum_distance: s.max_distance,
                    first_cascade_far_bound: s.first_cascade_far_bound,
                    overlap_proportion: s.overlap_proportion,
                }
                .build(),));
                light.entry::<DirectionalLight>().and_modify(move |mut l| {
                    l.shadow_depth_bias = s.depth_bias;
                    l.shadow_normal_bias = s.normal_bias;
                });
            }
        }
        // Spawned after the sun: Bevy orders unshadowed directional lights first, then by
        // entity.
        if let Some(moon) = scene.moon {
            let mut light = commands.spawn((
                DirectionalLight {
                    color: linear(moon.color),
                    illuminance: moon.illuminance,
                    shadow_maps_enabled: false,
                    ..default()
                },
                Transform::default().looking_to(v3(moon.direction), Vec3::Y),
            ));
            if let Some(sky) = scene.sky {
                light.insert(disk(sky.moon_disk));
            }
        }
        // Shadow settings default to Bevy's for lights without shadows.
        let shadows = |s: Option<LightShadows>, default: LightShadows| s.unwrap_or(default);
        for l in &scene.point_lights {
            let s = shadows(l.shadows, LightShadows::POINT);
            commands.spawn((
                PointLight {
                    color: linear(l.color),
                    intensity: l.intensity,
                    range: l.range,
                    radius: l.radius,
                    shadow_maps_enabled: l.shadows.is_some(),
                    shadow_depth_bias: s.depth_bias,
                    shadow_normal_bias: s.normal_bias,
                    shadow_map_near_z: s.near_z,
                    soft_shadows_enabled: s.soft,
                    ..default()
                },
                Transform::from_translation(v3(l.position)),
            ));
        }
        for l in &scene.spot_lights {
            let s = shadows(l.shadows, LightShadows::SPOT);
            commands.spawn((
                SpotLight {
                    color: linear(l.color),
                    intensity: l.intensity,
                    range: l.range,
                    radius: l.radius,
                    inner_angle: l.inner_angle,
                    outer_angle: l.outer_angle,
                    shadow_maps_enabled: l.shadows.is_some(),
                    shadow_depth_bias: s.depth_bias,
                    shadow_normal_bias: s.normal_bias,
                    shadow_map_near_z: s.near_z,
                    soft_shadows_enabled: s.soft,
                    ..default()
                },
                Transform::from_translation(v3(l.position)).with_rotation(Quat::from_rotation_arc(
                    Vec3::NEG_Z,
                    v3(l.direction).normalize(),
                )),
            ));
        }
        for v in &assets.irradiance_volumes {
            commands.spawn((
                LightProbe {
                    falloff: v3(v.falloff),
                },
                IrradianceVolume {
                    voxels: images.add(voxel_image(&v.voxels)),
                    intensity: v.intensity,
                    ..default()
                },
                Transform::from_matrix(Mat4::from_cols_array(&v.world_from_volume.to_cols_array())),
            ));
        }
        let mesh_handles: Vec<Handle<Mesh>> = assets
            .meshes
            .iter()
            .enumerate()
            .map(|(i, m)| {
                let mut reference = mesh(m);
                if assets.generated_tangents.contains(&i) {
                    reference
                        .generate_tangents()
                        .expect("Bevy reference tangents");
                }
                meshes.add(reference)
            })
            .collect();
        let image_handles: Vec<Handle<Image>> = assets
            .textures
            .iter()
            .map(|t| images.add(texture_image(t)))
            .collect();
        // Shapes and materials are shared between objects, as a game shares its handles.
        let mut shapes = std::collections::HashMap::new();
        let mut shared_materials = std::collections::HashMap::new();
        for m in objects {
            let mesh = match m.geometry {
                Geometry::Mesh(i) => mesh_handles[i].clone(),
                Geometry::Shape(shape) => shapes
                    .entry(format!("{shape:?}"))
                    .or_insert_with(|| match shape {
                        Shape::Cuboid(size) => meshes.add(Cuboid::new(size.x, size.y, size.z)),
                        Shape::Plane(size) => {
                            meshes.add(Plane3d::default().mesh().size(size.x, size.y))
                        }
                        Shape::Sphere {
                            radius,
                            sectors,
                            stacks,
                        } => meshes.add(Sphere::new(radius).mesh().uv(sectors, stacks)),
                    })
                    .clone(),
            };
            let mat = m.material;
            let texture = |i: Option<usize>| i.map(|i| image_handles[i].clone());
            let c = mat.base_color;
            let material = shared_materials
                .entry(format!("{mat:?}"))
                .or_insert_with(|| {
                    materials.add(StandardMaterial {
                        base_color: Color::linear_rgba(c.x, c.y, c.z, mat.alpha),
                        base_color_texture: texture(mat.base_color_texture),
                        emissive: LinearRgba::rgb(mat.emissive.x, mat.emissive.y, mat.emissive.z),
                        // render-engine exposes emissive radiance with the frame (cd/m²,
                        // `StandardMaterial::emissive`); Bevy's default weight 0 would not.
                        emissive_exposure_weight: 1.0,
                        emissive_texture: texture(mat.emissive_texture),
                        metallic: mat.metallic,
                        perceptual_roughness: mat.perceptual_roughness,
                        metallic_roughness_texture: texture(mat.metallic_roughness_texture),
                        reflectance: mat.reflectance,
                        normal_map_texture: texture(mat.normal_map_texture),
                        occlusion_texture: texture(mat.occlusion_texture),
                        // Each texture's UV set (#337).
                        base_color_channel: uv_channel(mat.base_color_channel),
                        emissive_channel: uv_channel(mat.emissive_channel),
                        metallic_roughness_channel: uv_channel(mat.metallic_roughness_channel),
                        normal_map_channel: uv_channel(mat.normal_map_channel),
                        occlusion_channel: uv_channel(mat.occlusion_channel),
                        alpha_mode: match mat.alpha_mode {
                            EngineAlphaMode::Opaque => AlphaMode::Opaque,
                            EngineAlphaMode::Mask(cutoff) => AlphaMode::Mask(cutoff),
                            EngineAlphaMode::Blend => AlphaMode::Blend,
                            EngineAlphaMode::AlphaToCoverage => AlphaMode::AlphaToCoverage,
                        },
                        // Decals (#598).
                        depth_bias: {
                            let slope = mat.depth_bias.slope_scale;
                            assert_eq!(slope, 0.0, "Bevy has no slope-scaled depth bias");
                            mat.depth_bias.constant as f32
                        },
                        // Kept back faces (#278): both faces drawn, the normal not flipped.
                        double_sided: mat.double_sided
                            && match mat.back_face_normals {
                                BackFaceNormals::Flip => true,
                                BackFaceNormals::Keep => false,
                                BackFaceNormals::Mirror => {
                                    panic!("Bevy has no mirrored back-face normals")
                                }
                            },
                        // What Bevy's glTF loader sets for `doubleSided`.
                        cull_mode: (!mat.double_sided).then_some(Face::Back),
                        unlit: mat.unlit,
                        // Foliage translucency (#274): Bevy's diffuse transmission lobe.
                        diffuse_transmission: mat.translucency.map_or(0.0, |t| {
                            assert_eq!(t.forward_scatter, 0.0, "Bevy has no forward scatter");
                            t.diffuse_transmission
                        }),
                        thickness: mat.translucency.map_or(0.0, |t| t.thickness),
                        // Parallax mapping (#362).
                        depth_map: texture(mat.depth_map),
                        parallax_depth_scale: mat.parallax_depth_scale,
                        parallax_mapping_method: match mat.parallax_mapping_method {
                            EngineParallax::Occlusion => ParallaxMappingMethod::Occlusion,
                            EngineParallax::Relief { max_steps } => {
                                ParallaxMappingMethod::Relief { max_steps }
                            }
                        },
                        max_parallax_layer_count: mat.max_parallax_layer_count,
                        ..default()
                    })
                })
                .clone();
            let transform = Transform {
                translation: v3(m.translation),
                rotation: Quat::from_array(m.rotation.to_array()),
                scale: v3(m.scale),
            };
            let mut entity = commands.spawn((Mesh3d(mesh), MeshMaterial3d(material), transform));
            if mat.translucency.is_some() {
                // render-engine shadows the transmitted light like this.
                entity.insert(bevy::light::TransmittedShadowReceiver);
            }
            if let Some(skin) = m.skin {
                // Bevy's joints are world-space entities: the figure's transform times each
                // joint's pose, without a hierarchy. The skinned model matrix replaces the
                // mesh entity's; that one only places the bounds, so culling is off.
                let skin = &assets.skins[skin];
                let world_from_local = m.transform();
                let joints = skin
                    .model_from_joint
                    .iter()
                    .map(|j| {
                        entity
                            .commands()
                            .spawn(Transform::from_matrix(mat4(world_from_local * *j)))
                            .id()
                    })
                    .collect();
                let inverse_bindposes = bindposes.add(SkinnedMeshInverseBindposes::from(
                    skin.inverse_bindposes
                        .iter()
                        .map(|m| mat4(*m))
                        .collect::<Vec<_>>(),
                ));
                entity.insert((
                    SkinnedMesh {
                        inverse_bindposes,
                        joints,
                    },
                    NoFrustumCulling,
                ));
            }
        }
        // The overlay as absolutely positioned UI nodes on the camera, in list order (later
        // ones on top), drawn after tone mapping into the main texture.
        // Rounded nodes get Bevy's `BorderRadius`, images an `ImageNode` with a `rect` in texels,
        // tinted by the quad's colour.
        for (i, q) in scene.overlay.iter().enumerate() {
            let r = q.corner_radius;
            let color = Color::linear_rgba(q.color.x, q.color.y, q.color.z, q.color.w);
            let mut node = commands.spawn((
                Node {
                    position_type: PositionType::Absolute,
                    left: Val::Px(q.position.x),
                    top: Val::Px(q.position.y),
                    width: Val::Px(q.size.x),
                    height: Val::Px(q.size.y),
                    border_radius: BorderRadius::px(r, r, r, r),
                    ..default()
                },
                UiTargetCamera(camera_id),
                GlobalZIndex(i as i32),
            ));
            match assets.overlay_images.iter().find(|image| image.quad == i) {
                Some(image) => {
                    let t = &assets.textures[image.texture];
                    let texels = Vec2::new(t.width as f32, t.height as f32);
                    node.insert(ImageNode {
                        color,
                        image: image_handles[image.texture].clone(),
                        rect: Some(Rect::from_corners(
                            Vec2::new(image.uv_min.x, image.uv_min.y) * texels,
                            Vec2::new(image.uv_max.x, image.uv_max.y) * texels,
                        )),
                        image_mode: NodeImageMode::Stretch,
                        ..default()
                    });
                }
                None => {
                    node.insert(BackgroundColor(color));
                }
            }
        }
        image_handles
    }
}

#[derive(Resource)]
struct TargetImage(Handle<Image>);

/// The occlusion experiment's frame driver (#59): captures the transition frames and records
/// steady-state GPU spans, CPU spans and pipeline counters. Kept apart from `drive` so the
/// regular oracle path is unchanged.
fn drive_bench(
    mut commands: Commands,
    mut plan: ResMut<Plan>,
    target: Option<Res<TargetImage>>,
    shared: Res<Shared>,
    store: Res<DiagnosticsStore>,
    mut last_frame: Local<Option<Instant>>,
    mut exit: MessageWriter<AppExit>,
) {
    plan.frame += 1;
    let Some(target) = target else { return };
    let now = Instant::now();
    let elapsed = last_frame.replace(now).map(|then| now.duration_since(then));
    if BENCH_CAPTURE_FRAMES.contains(&plan.frame) {
        let frame = plan.frame;
        let shared = shared.clone();
        commands.spawn(Screenshot::image(target.0.clone())).observe(
            move |captured: On<ScreenshotCaptured>| {
                let rgba = captured
                    .image
                    .clone()
                    .try_into_dynamic()
                    .expect("benchmark screenshot is RGBA")
                    .to_rgba8()
                    .into_raw();
                shared.0.lock().unwrap().captures.push((frame, rgba));
            },
        );
    }
    let mut run = shared.0.lock().unwrap();
    // Exclude screenshots, first-frame pipeline work and camera-cut settling
    // from steady-state timing. Moving views continue moving throughout.
    if plan.frame > WARMUP_FRAMES + 20 {
        if let Some((total, spans)) = frame_gpu_ms(&store) {
            run.gpu_ms.push(total);
            run.spans = spans;
            for (name, ms) in frame_gpu_samples(&store) {
                run.pass_gpu_ms.entry(name).or_default().push(ms);
            }
        }
        let cpu = frame_diagnostic_samples(&store, "elapsed_cpu", true);
        if !cpu.is_empty() {
            run.cpu_render_span_ms
                .push(cpu.iter().map(|(_, ms)| ms).sum());
        }
        for metric in [
            "vertex_shader_invocations",
            "clipper_invocations",
            "clipper_primitives_out",
            "fragment_shader_invocations",
            "compute_shader_invocations",
        ] {
            let samples = frame_diagnostic_samples(&store, metric, false);
            if !samples.is_empty() {
                run.pipeline_counts
                    .entry(metric.to_owned())
                    .or_default()
                    .push(samples.iter().map(|(_, count)| count).sum());
            }
        }
        if let Some(elapsed) = elapsed {
            run.cpu_frame_ms.push(elapsed.as_secs_f64() * 1000.0);
        }
    }
    let done = (run.gpu_ms.len() as u32 >= plan.timed_frames
        || plan.frame > WARMUP_FRAMES + 20 + plan.timed_frames * 2)
        && run.captures.len() == BENCH_CAPTURE_FRAMES.len();
    let timed_out = plan.frame > WARMUP_FRAMES + 80 + plan.timed_frames * 3;
    if done || timed_out {
        exit.write(AppExit::Success);
    }
}

fn drive(
    mut commands: Commands,
    mut plan: ResMut<Plan>,
    target: Option<Res<TargetImage>>,
    shared: Res<Shared>,
    store: Res<DiagnosticsStore>,
    mut exit: MessageWriter<AppExit>,
) {
    plan.frame += 1;
    let Some(target) = target else { return };
    if plan.frame == WARMUP_FRAMES {
        let shared = shared.clone();
        commands.spawn(Screenshot::image(target.0.clone())).observe(
            move |captured: On<ScreenshotCaptured>| {
                let image = &captured.image;
                let size = image.size();
                let rgba = image
                    .clone()
                    .try_into_dynamic()
                    .expect("screenshot converts to an image")
                    .to_rgba8()
                    .into_raw();
                shared.0.lock().unwrap().rgba = Some((size.x, size.y, rgba));
            },
        );
    }
    // Diagnostics lag a few frames behind; record after the screenshot settled.
    if plan.frame > WARMUP_FRAMES + 10 {
        let mut run = shared.0.lock().unwrap();
        if let Some((total, spans)) = frame_gpu_ms(&store) {
            run.gpu_ms.push(total);
            run.spans = spans;
        }
        let done = run.gpu_ms.len() as u32 >= plan.timed_frames
            || plan.frame > WARMUP_FRAMES + 10 + plan.timed_frames * 2;
        if done && run.rgba.is_some() {
            exit.write(AppExit::Success);
        }
    }
}

/// Runs the Bevy side in a child process and reads its PNG and timings back.
pub fn run_in_child(
    name: &str,
    dir: &std::path::Path,
    timed_frames: u32,
) -> Result<(PathBuf, Vec<f64>, Vec<String>), String> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let status = std::process::Command::new(exe)
        .args(["--bevy-side", name, "--out"])
        .arg(dir)
        .args(["--frames", &timed_frames.to_string()])
        .status()
        .map_err(|e| e.to_string())?;
    if !status.success() {
        return Err(format!("bevy side exited with {status}"));
    }
    let json = std::fs::read_to_string(dir.join(format!("{name}.bevy.json")))
        .map_err(|e| e.to_string())?;
    let value: serde_json::Value = serde_json::from_str(&json).map_err(|e| e.to_string())?;
    let gpu_ms = value["gpu_ms"]
        .as_array()
        .map(|a| a.iter().filter_map(|v| v.as_f64()).collect())
        .unwrap_or_default();
    let spans = value["spans"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default();
    Ok((dir.join(format!("{name}.bevy.png")), gpu_ms, spans))
}

/// What a particle scenario's Bevy run produced.
#[derive(Default)]
pub struct ParticleRun {
    /// The view one frame before the first spawn (the empty background).
    pub plate: Option<Vec<u8>>,
    /// `(simulation frame, RGBA8)` per capture.
    pub captures: Vec<(u32, Vec<u8>)>,
    /// Particles spawned per emitter and simulation frame (hanabi's `EffectSpawner::spawn_count`).
    pub spawns: Vec<Vec<u32>>,
    /// GPU milliseconds per timed frame (sum of the top-level render diagnostic spans), over
    /// the frames after the last capture.
    pub gpu_ms: Vec<f64>,
    /// GPU milliseconds of hanabi's compute passes per timed frame ([`HanabiTimer`]).
    pub sim_ms: Vec<f64>,
    pub spans: Vec<String>,
    /// The app update (1 = the first) on which the spawners started. hanabi sets each effect's
    /// seed to its `prng_seed` when it compiles the effect on update 1 and advances the seed
    /// chain once per update after that, so the first spawn uses the chain's
    /// `first_spawn_update - 1`-th successor.
    pub first_spawn_update: u32,
}

#[derive(Resource, Clone)]
struct ParticleShared(Arc<Mutex<ParticleRun>>);

#[derive(Resource)]
struct ParticlePlan {
    /// Updates since the app started.
    updates: u32,
    frame: u32,
    /// Simulation frame (1 = the frame the spawners start); 0 while warming up.
    sim_frame: u32,
    captures: Vec<u32>,
    emitters: usize,
    /// Frames timed after the last capture (0: exit right after it).
    timed_frames: u32,
}

impl ParticlePlan {
    fn last_capture(&self) -> u32 {
        self.captures.iter().copied().max().unwrap_or(0)
    }

    /// Whether this simulation frame's GPU time counts: after the last capture, once the
    /// diagnostics (a few frames behind) show frames from after it.
    fn timed(&self) -> bool {
        let first = self.last_capture() + TIMING_LAG;
        self.timed_frames > 0
            && self.sim_frame > first
            && self.sim_frame <= first + self.timed_frames
    }

    fn done(&self) -> bool {
        let extra = if self.timed_frames > 0 {
            TIMING_LAG + self.timed_frames
        } else {
            0
        };
        self.sim_frame > self.last_capture() + extra
    }
}

/// Frames by which GPU timings trail the frame that records them.
const TIMING_LAG: u32 = 4;

/// Timestamps around hanabi's compute passes, which write none of their own: hanabi records all
/// of them (spawner fill, init, indirect, update, sort) in one system of Bevy's `RenderGraph`
/// schedule (`bevy_hanabi::render::simulate`). [`hanabi_timer_begin`] runs right before it and
/// [`hanabi_timer_end`] right after it, each writing a timestamp into its own command encoder;
/// Bevy submits the encoders in system order, so the span covers exactly hanabi's work. The span
/// is read back after the frame's submission and kept in `spans` while it records.
#[derive(Resource)]
struct HanabiTimer {
    query_set: Mutex<Option<render_engine::wgpu::QuerySet>>,
    spans: Arc<HanabiSpans>,
}

/// hanabi's GPU milliseconds per frame, kept while `record` is set (the timed frames).
#[derive(Default)]
struct HanabiSpans {
    record: std::sync::atomic::AtomicBool,
    ms: Mutex<Vec<f64>>,
}

/// The main world's handle on [`HanabiSpans`], to switch recording on for the timed frames.
#[derive(Resource)]
struct HanabiSpansHandle(Arc<HanabiSpans>);

impl std::ops::Deref for HanabiSpansHandle {
    type Target = HanabiSpans;
    fn deref(&self) -> &HanabiSpans {
        &self.0
    }
}

fn hanabi_timer_begin(mut ctx: RenderContext, timer: Res<HanabiTimer>) {
    let inside_encoders = render_engine::wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
    if !ctx.render_device().features().contains(inside_encoders) {
        return;
    }
    let mut query_set = timer.query_set.lock().unwrap();
    let device = ctx.render_device().wgpu_device().clone();
    let query_set = query_set.get_or_insert_with(|| {
        device.create_query_set(&render_engine::wgpu::QuerySetDescriptor {
            label: Some("hanabi timer"),
            ty: render_engine::wgpu::QueryType::Timestamp,
            count: 2,
        })
    });
    ctx.command_encoder().write_timestamp(query_set, 0);
}

fn hanabi_timer_end(mut ctx: RenderContext, timer: Res<HanabiTimer>, queue: Res<RenderQueue>) {
    use render_engine::wgpu;
    let query_set = timer.query_set.lock().unwrap();
    let Some(query_set) = query_set.as_ref() else {
        return;
    };
    let device = ctx.render_device().wgpu_device().clone();
    let buffer = |usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hanabi timer"),
            size: 16,
            usage,
            mapped_at_creation: false,
        })
    };
    let resolve = buffer(wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC);
    let readback = buffer(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
    let encoder = ctx.command_encoder();
    encoder.write_timestamp(query_set, 1);
    encoder.resolve_query_set(query_set, 0..2, &resolve, 0);
    encoder.copy_buffer_to_buffer(&resolve, 0, &readback, 0, 16);
    let period = f64::from(queue.get_timestamp_period());
    let spans = timer.spans.clone();
    let mapped = readback.clone();
    encoder.map_buffer_on_submit(&readback, wgpu::MapMode::Read, .., move |r| {
        if r.is_ok()
            && spans.record.load(std::sync::atomic::Ordering::Relaxed)
            && let Ok(view) = mapped.slice(..).get_mapped_range()
        {
            let tick = |i: usize| u64::from_le_bytes(view[i * 8..i * 8 + 8].try_into().unwrap());
            spans
                .ms
                .lock()
                .unwrap()
                .push(tick(1).wrapping_sub(tick(0)) as f64 * period / 1e6);
        }
    });
}

/// Brackets hanabi's `simulate` system with [`HanabiTimer`]'s, if the device can write
/// timestamps between passes.
fn add_hanabi_timer(app: &mut App, spans: Arc<HanabiSpans>) {
    let render_app = app.sub_app_mut(bevy::render::RenderApp);
    let simulate = render_app
        .world()
        .resource::<bevy::ecs::schedule::Schedules>()
        .get(RenderGraph)
        .and_then(|s| {
            s.graph().systems.iter().find_map(|(_, system, _)| {
                let name = system.name().to_string();
                (name.contains("hanabi") && name.ends_with("::simulate"))
                    .then(|| system.default_system_sets()[0])
            })
        })
        .expect("bevy_hanabi's simulate system is in the RenderGraph schedule");
    render_app
        .insert_resource(HanabiTimer {
            query_set: Mutex::new(None),
            spans,
        })
        .add_systems(
            RenderGraph,
            (
                hanabi_timer_begin
                    .in_set(RenderGraphSystems::Render)
                    .before(simulate),
                hanabi_timer_end
                    .in_set(RenderGraphSystems::Render)
                    .after(simulate)
                    .before(bevy::core_pipeline::schedule::camera_driver),
            ),
        );
}

/// Variations of a particle scenario for calibrating the statistics gate (`oracle --calibrate`).
#[derive(Clone, Copy, Debug)]
pub struct ParticleVariant {
    /// Replaces the scenario's PRNG seed.
    pub seed: Option<u32>,
    /// Scales every emitter's gravity.
    pub gravity_scale: f32,
}

impl Default for ParticleVariant {
    fn default() -> Self {
        ParticleVariant {
            seed: None,
            gravity_scale: 1.0,
        }
    }
}

/// The emitter as a hanabi effect: the same spawner, init, update and render modifiers, in the
/// order `Emitter::engine` gives render-engine (the init modifiers draw from the particle's
/// random stream in this order: position, then velocity).
fn effect_asset(e: &Emitter, seed: u32, gravity_scale: f32) -> hanabi::EffectAsset {
    use hanabi::{Attribute, SetAttributeModifier};
    let w = hanabi::ExprWriter::new();
    let init_position = hanabi::SetPositionSphereModifier {
        center: w.lit(v3(e.position)).expr(),
        radius: w.lit(e.radius).expr(),
        dimension: hanabi::ShapeDimension::Volume,
    };
    enum InitVelocity {
        Radial(hanabi::SetVelocitySphereModifier),
        Set(SetAttributeModifier),
    }
    let init_velocity = match e.velocity {
        ParticleVelocity::Radial { speed } => {
            InitVelocity::Radial(hanabi::SetVelocitySphereModifier {
                center: w.lit(v3(e.position)).expr(),
                speed: w.lit(speed).expr(),
            })
        }
        ParticleVelocity::Jitter { base, spread } => {
            let r = w.rand(hanabi::VectorType::VEC3F);
            let v = r * w.lit(v3(spread * 2.0)) + w.lit(v3(base - spread));
            InitVelocity::Set(SetAttributeModifier::new(Attribute::VELOCITY, v.expr()))
        }
        // render-engine's `InitModifier::VelocityCone` from hanabi expressions (hanabi has no
        // cone modifier): the cosine, the azimuth and the speed drawn in that order (hanabi
        // evaluates a binary expression's left operand first and caches each `rand`).
        ParticleVelocity::Cone {
            direction,
            spread,
            speed,
        } => {
            let d = direction.normalize();
            let (t1, t2) = d.any_orthonormal_pair();
            let c = w.lit(1.0f32) - w.rand(hanabi::ScalarType::Float) * w.lit(1.0 - spread.cos());
            let phi = w.rand(hanabi::ScalarType::Float) * w.lit(std::f32::consts::TAU);
            let s = (w.lit(1.0f32) - c.clone() * c.clone())
                .max(w.lit(0.0f32))
                .sqrt();
            let speed =
                w.lit(speed.0) + w.rand(hanabi::ScalarType::Float) * w.lit(speed.1 - speed.0);
            let dir = w.lit(v3(t1)) * (s.clone() * phi.clone().cos())
                + w.lit(v3(t2)) * (s * phi.sin())
                + w.lit(v3(d)) * c;
            InitVelocity::Set(SetAttributeModifier::new(
                Attribute::VELOCITY,
                (dir * speed).expr(),
            ))
        }
    };
    let init_age = SetAttributeModifier::new(Attribute::AGE, w.lit(0.0f32).expr());
    let init_lifetime = SetAttributeModifier::new(Attribute::LIFETIME, w.lit(e.lifetime).expr());
    let gravity = hanabi::AccelModifier::new(w.lit(v3(e.gravity * gravity_scale)).expr());
    let round = e.round.then(|| hanabi::RoundModifier {
        roundness: w.lit(1.0f32).expr(),
    });
    // The flipbook's sprite over life, set in the update pass after the age.
    let sprite = e.texture.and_then(|t| t.flipbook).map(|f| {
        let index = (w.attr(Attribute::AGE) / w.attr(Attribute::LIFETIME) * w.lit(f.frames as f32))
            .cast(hanabi::ScalarType::Int);
        (
            SetAttributeModifier::new(Attribute::SPRITE_INDEX, index.expr()),
            hanabi::FlipbookModifier {
                sprite_grid_size: UVec2::new(f.grid.x, f.grid.y),
            },
        )
    });
    let mut color = hanabi::Gradient::new();
    for &(t, c) in &e.color {
        color.add_key(t, Vec4::from_array(c.to_array()));
    }
    let mut size = hanabi::Gradient::new();
    for &(t, s) in &e.size {
        size.add_key(t, Vec3::new(s.x, s.y, 1.0));
    }
    let spawner = match e.spawn {
        Spawn::Burst { count } => hanabi::SpawnerSettings::once((count as f32).into()),
        Spawn::Rate { per_second } => hanabi::SpawnerSettings::rate(per_second.into()),
    };
    let mut module = w.finish();
    if e.texture.is_some() {
        module.add_texture_slot("texture", hanabi::SlotDimension::D2);
    }
    let mut asset = hanabi::EffectAsset::new(e.capacity, spawner, module)
        .with_name(e.name)
        .with_alpha_mode(match e.blend {
            ParticleBlend::Add => hanabi::AlphaMode::Add,
            ParticleBlend::Alpha => hanabi::AlphaMode::Blend,
        })
        .with_simulation_condition(hanabi::SimulationCondition::Always)
        .init(init_position);
    asset = match init_velocity {
        InitVelocity::Radial(m) => asset.init(m),
        InitVelocity::Set(m) => asset.init(m),
    };
    asset.prng_seed = seed;
    asset = asset.init(init_age).init(init_lifetime).update(gravity);
    if let Some((index, _)) = &sprite {
        asset = asset.update(*index);
    }
    asset = asset
        .render(hanabi::OrientModifier::new(match e.orient {
            Orient::CameraPlane => hanabi::OrientMode::ParallelCameraDepthPlane,
            Orient::AlongVelocity => hanabi::OrientMode::AlongVelocity,
        }))
        .render(hanabi::ColorOverLifetimeModifier {
            gradient: color,
            blend: hanabi::ColorBlendMode::Overwrite,
            mask: hanabi::ColorBlendMask::RGBA,
        })
        .render(hanabi::SizeOverLifetimeModifier {
            gradient: size,
            screen_space_size: false,
        });
    if let Some(t) = e.texture {
        asset = asset.render(hanabi::ParticleTextureModifier {
            texture_slot: 0,
            sample_mapping: match t.mapping {
                TextureMapping::Modulate => hanabi::ImageSampleMapping::Modulate,
                TextureMapping::ModulateRgb => hanabi::ImageSampleMapping::ModulateRGB,
                TextureMapping::ModulateOpacityFromR => {
                    hanabi::ImageSampleMapping::ModulateOpacityFromR
                }
            },
        });
    }
    if let Some((_, flipbook)) = sprite {
        asset = asset.render(flipbook);
    }
    if let Some(round) = round {
        asset = asset.render(round);
    }
    asset
}

/// Renders a particle scenario on Bevy + bevy_hanabi at the fixed timestep `particles::DT`.
/// After warm-up (and once every effect's pipelines are ready) it captures the empty plate,
/// starts all spawners on the next frame and captures each `Capture::frame`.
pub fn run_particles(
    scenario: ParticleScenario,
    variant: ParticleVariant,
    timed_frames: u32,
) -> ParticleRun {
    let shared = ParticleShared(Arc::new(Mutex::new(ParticleRun {
        spawns: vec![Vec::new(); scenario.emitters.len()],
        ..default()
    })));
    let (width, height) = (scenario.width, scenario.height);
    let mut app = headless_app();
    app.add_plugins(hanabi::HanabiPlugin)
        // hanabi seeds its CPU sampler from the OS; the scenarios only use constant CPU values,
        // but keep it fixed anyway.
        .insert_resource(hanabi::Random(rand_pcg::Pcg32::new(
            0xcafe_f00d_d15e_a5e5,
            0,
        )))
        .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
            particles::DT as f64,
        )))
        .insert_resource(shared.clone())
        .insert_resource(ParticlePlan {
            frame: 0,
            sim_frame: 0,
            updates: 0,
            captures: scenario.captures.iter().map(|c| c.frame).collect(),
            // hanabi effects that must compile before the spawners start (none for quads).
            emitters: if scenario.reference == particles::Reference::Hanabi {
                scenario.emitters.len()
            } else {
                0
            },
            timed_frames,
        });
    insert_scene_resources(&mut app, &scenario.scene);
    let seed = variant.seed.unwrap_or(scenario.seed);
    let quads = scenario.reference == particles::Reference::StandardQuads;
    let quad_spawns = quads.then(|| particles::quad_spawns(&scenario));
    // Soft quads read the depth prepass.
    let soft = scenario.emitters.iter().any(|e| e.depth_fade > 0.0);
    app.add_plugins(MaterialPlugin::<SoftQuadMaterial>::default());
    app.world_mut()
        .resource_mut::<Assets<Shader>>()
        .insert(
            SOFT_QUAD_SHADER.id(),
            Shader::from_wesl(include_str!("soft_quad.wesl"), "soft_quad.wesl"),
        )
        .expect("the soft quad shader is stored");
    if quads {
        let cam = scenario.scene.camera;
        app.insert_resource(QuadReference {
            emitters: scenario.emitters.clone(),
            gravity_scale: variant.gravity_scale,
            rotation: Transform::from_translation(v3(cam.eye))
                .looking_at(v3(cam.target), v3(cam.up))
                .rotation,
        });
    }
    app.add_systems(
        Startup,
        move |mut set: SceneSet,
              mut effects: ResMut<Assets<hanabi::EffectAsset>>,
              mut soft_materials: ResMut<Assets<SoftQuadMaterial>>| {
            let images = set.spawn(
                (width, height),
                &scenario.scene,
                &scenario.objects,
                &scenario.assets,
                // The depth prepass soft quads read.
                soft.then_some(OcclusionMode::Depth),
                Effects::default(),
            );
            if quads {
                spawn_quads(&mut set, &mut soft_materials, &scenario, &images);
                return;
            }
            for (i, e) in scenario.emitters.iter().enumerate() {
                let asset = effect_asset(e, seed.wrapping_add(i as u32), variant.gravity_scale);
                let spawner = hanabi::EffectSpawner::new(&asset.spawner).with_active(false);
                let mut effect = set.commands.spawn((
                    hanabi::ParticleEffect::new(effects.add(asset)),
                    spawner,
                    EmitterIndex(i),
                    Transform::from_translation(v3(e.translation)),
                ));
                if let Some(t) = e.texture {
                    effect.insert(hanabi::EffectMaterial {
                        images: vec![images[t.texture].clone()],
                    });
                }
            }
        },
    )
    .add_systems(Update, (drive_particles, pose_quads).chain())
    .add_systems(Last, record_frame);
    let hanabi_spans = Arc::new(HanabiSpans::default());
    app.insert_resource(HanabiSpansHandle(hanabi_spans.clone()));
    add_hanabi_timer(&mut app, hanabi_spans.clone());

    app.run();
    let mut run = shared.0.lock().unwrap();
    run.sim_ms = std::mem::take(&mut *hanabi_spans.ms.lock().unwrap());
    if let Some(spawns) = quad_spawns {
        run.spawns = spawns;
    }
    std::mem::take(&mut *run)
}

#[derive(Component)]
struct EmitterIndex(usize);

/// A [`particles::Reference::StandardQuads`] scenario's emitters, whose particle states
/// [`pose_quads`] draws each frame, and the camera's rotation, which the quads take.
#[derive(Resource)]
struct QuadReference {
    emitters: Vec<Emitter>,
    gravity_scale: f32,
    rotation: Quat,
}

/// One particle's quad: its emitter and its index among that emitter's particles.
#[derive(Component)]
struct QuadIndex(usize, usize);

/// Lit and fogged particles (#84) as Bevy draws them: per particle a unit `Rectangle` (normal
/// +z, uvs as hanabi's quad) with its own `StandardMaterial`: the particle's colour times the
/// emitter's texture, lit with the emitter's `ParticleLighting` or unlit, `fog_enabled` per
/// emitter, blended like the emitter; a soft emitter's (#83) extended with [`SoftFade`]. The quads
/// cast no shadows (particles do not); hidden until [`pose_quads`] places them.
fn spawn_quads(
    set: &mut SceneSet,
    soft_materials: &mut Assets<SoftQuadMaterial>,
    s: &ParticleScenario,
    images: &[Handle<Image>],
) {
    let rectangle = set.meshes.add(Rectangle::new(1.0, 1.0));
    for (i, e) in s.emitters.iter().enumerate() {
        let Spawn::Burst { count } = e.spawn else {
            panic!("{}: a quad reference needs a burst", e.name);
        };
        if let Some(t) = e.texture {
            assert!(
                t.mapping == TextureMapping::Modulate && t.flipbook.is_none(),
                "{}: a quad reference modulates by its texture, without a flipbook",
                e.name
            );
        }
        let lighting = e.lighting.unwrap_or_default();
        for k in 0..count.min(e.capacity) as usize {
            let material = StandardMaterial {
                base_color_texture: e.texture.map(|t| images[t.texture].clone()),
                perceptual_roughness: lighting.perceptual_roughness,
                metallic: lighting.metallic,
                reflectance: lighting.reflectance,
                unlit: e.lighting.is_none(),
                fog_enabled: e.fog,
                alpha_mode: match e.blend {
                    ParticleBlend::Add => AlphaMode::Add,
                    ParticleBlend::Alpha => AlphaMode::Blend,
                },
                ..default()
            };
            let mut quad = set.commands.spawn((
                Mesh3d(rectangle.clone()),
                Transform::default(),
                Visibility::Hidden,
                bevy::light::NotShadowCaster,
                QuadIndex(i, k),
            ));
            if e.depth_fade > 0.0 {
                quad.insert(MeshMaterial3d(soft_materials.add(ExtendedMaterial {
                    base: material,
                    extension: SoftFade {
                        depth_fade: e.depth_fade,
                    },
                })));
            } else {
                quad.insert(MeshMaterial3d(set.materials.add(material)));
            }
        }
    }
}

/// The soft quads' fragment stage (`soft_quad.wesl`).
const SOFT_QUAD_SHADER: Handle<Shader> =
    bevy::asset::uuid_handle!("5c0f7a3e-83d1-4b9a-9e52-1d30c6a0b083");

/// Soft particles (#83) on a quad: render-engine's depth fade over `StandardMaterial`'s
/// fragment stage, from the depth prepass (`soft_quad.wesl`). Bevy has no soft particles
/// (technical decisions D9), so this is the engine's formula on Bevy's shading, depth and blending.
#[derive(Asset, AsBindGroup, TypePath, Clone, Debug)]
struct SoftFade {
    #[uniform(100)]
    depth_fade: f32,
}

impl MaterialExtension for SoftFade {
    fn fragment_shader() -> ShaderRef {
        SOFT_QUAD_SHADER.into()
    }

    fn enable_shadows() -> bool {
        false
    }
}

type SoftQuadMaterial = ExtendedMaterial<StandardMaterial, SoftFade>;

/// A quad's material: plain, or soft ([`SoftFade`]).
type QuadMaterial = AnyOf<(
    &'static MeshMaterial3d<StandardMaterial>,
    &'static MeshMaterial3d<SoftQuadMaterial>,
)>;

/// Places every quad at its particle's state after this simulation frame
/// (`particles::quad_states`), facing the camera like hanabi's `ParallelCameraDepthPlane`.
fn pose_quads(
    plan: Res<ParticlePlan>,
    reference: Option<Res<QuadReference>>,
    mut quads: Query<(&QuadIndex, &mut Transform, &mut Visibility, QuadMaterial)>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut soft_materials: ResMut<Assets<SoftQuadMaterial>>,
) {
    let Some(r) = reference else { return };
    if plan.sim_frame == 0 {
        return;
    }
    let states = particles::quad_states(&r.emitters, plan.sim_frame, r.gravity_scale);
    for (q, mut transform, mut visibility, material) in &mut quads {
        let Some(s) = states.iter().filter(|s| s.emitter == q.0).nth(q.1) else {
            *visibility = Visibility::Hidden;
            continue;
        };
        *visibility = Visibility::Visible;
        *transform = Transform {
            translation: v3(s.position),
            rotation: r.rotation,
            scale: Vec3::new(s.size.x, s.size.y, 1.0),
        };
        let color = Color::linear_rgba(s.color.x, s.color.y, s.color.z, s.color.w);
        match material {
            (Some(standard), _) => {
                if let Some(mut m) = materials.get_mut(&standard.0) {
                    m.base_color = color;
                }
            }
            (None, Some(soft)) => {
                if let Some(mut m) = soft_materials.get_mut(&soft.0) {
                    m.base.base_color = color;
                }
            }
            (None, None) => {}
        }
    }
}

fn screenshot(commands: &mut Commands, target: &TargetImage, shared: &ParticleShared, frame: u32) {
    let shared = shared.clone();
    commands.spawn(Screenshot::image(target.0.clone())).observe(
        move |captured: On<ScreenshotCaptured>| {
            let rgba = captured
                .image
                .clone()
                .try_into_dynamic()
                .expect("screenshot converts to an image")
                .to_rgba8()
                .into_raw();
            let mut run = shared.0.lock().unwrap();
            if frame == 0 {
                run.plate = Some(rgba);
            } else {
                run.captures.push((frame, rgba));
            }
        },
    );
}

fn drive_particles(
    mut commands: Commands,
    mut plan: ResMut<ParticlePlan>,
    target: Option<Res<TargetImage>>,
    shared: Res<ParticleShared>,
    compiled: Query<&hanabi::CompiledParticleEffect>,
    mut spawners: Query<&mut hanabi::EffectSpawner>,
    mut exit: MessageWriter<AppExit>,
) {
    plan.frame += 1;
    plan.updates += 1;
    let Some(target) = target else { return };
    if plan.sim_frame == 0 {
        let ready = compiled.iter().filter(|c| c.is_ready()).count() == plan.emitters;
        if plan.frame == WARMUP_FRAMES && !ready {
            // Keep warming up until every effect can spawn.
            plan.frame -= 1;
        } else if plan.frame == WARMUP_FRAMES {
            screenshot(&mut commands, &target, &shared, 0);
        } else if plan.frame > WARMUP_FRAMES {
            spawners.iter_mut().for_each(|mut s| s.active = true);
            plan.sim_frame = 1;
            shared.0.lock().unwrap().first_spawn_update = plan.updates;
        }
    } else {
        plan.sim_frame += 1;
    }
    if plan.sim_frame == 0 {
        return;
    }
    if plan.captures.contains(&plan.sim_frame) {
        screenshot(&mut commands, &target, &shared, plan.sim_frame);
    }
    let run = shared.0.lock().unwrap();
    if plan.done() && run.plate.is_some() && run.captures.len() == plan.captures.len() {
        exit.write(AppExit::Success);
    }
}

/// After hanabi ticked the spawners (`PostUpdate`): this simulation frame's spawn counts, and
/// the latest frame's GPU time.
fn record_frame(
    plan: Res<ParticlePlan>,
    shared: Res<ParticleShared>,
    store: Res<DiagnosticsStore>,
    spawners: Query<(&hanabi::EffectSpawner, &EmitterIndex)>,
    hanabi_spans: Res<HanabiSpansHandle>,
) {
    if plan.sim_frame == 0 {
        return;
    }
    let mut run = shared.0.lock().unwrap();
    hanabi_spans
        .record
        .store(plan.timed(), std::sync::atomic::Ordering::Relaxed);
    if plan.timed()
        && let Some((total, spans)) = frame_gpu_ms(&store)
    {
        run.gpu_ms.push(total);
        run.spans = spans;
    }
    if plan.sim_frame <= plan.last_capture() {
        for (s, i) in &spawners {
            run.spawns[i.0].push(s.spawn_count);
        }
    }
}

/// Runs a particle scenario's Bevy side in a child process (`--bevy-side` with the variant's
/// `--seed`/`--gravity-scale`, timing `timed_frames` frames after the last capture) and reads its
/// output back from `dir`.
pub fn run_particles_in_child(
    scenario: &ParticleScenario,
    dir: &std::path::Path,
    variant: ParticleVariant,
    timed_frames: u32,
) -> Result<ParticleRun, String> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let mut cmd = std::process::Command::new(exe);
    cmd.args(["--bevy-side", scenario.name, "--out"])
        .arg(dir)
        .args(["--frames", &timed_frames.to_string()]);
    if let Some(seed) = variant.seed {
        cmd.args(["--seed", &seed.to_string()]);
    }
    cmd.args(["--gravity-scale", &variant.gravity_scale.to_string()]);
    let status = cmd.status().map_err(|e| e.to_string())?;
    if !status.success() {
        return Err(format!("bevy side exited with {status}"));
    }
    let read = |file: String| -> Result<Vec<u8>, String> {
        Ok(image::open(dir.join(&file))
            .map_err(|e| format!("{file}: {e}"))?
            .to_rgba8()
            .into_raw())
    };
    let json = std::fs::read_to_string(dir.join(format!("{}.bevy.json", scenario.name)))
        .map_err(|e| e.to_string())?;
    let value: serde_json::Value = serde_json::from_str(&json).map_err(|e| e.to_string())?;
    let numbers = |v: &serde_json::Value| -> Vec<f64> {
        v.as_array()
            .map(|a| a.iter().filter_map(|v| v.as_f64()).collect())
            .unwrap_or_default()
    };
    Ok(ParticleRun {
        plate: Some(read(format!("{}.plate.bevy.png", scenario.name))?),
        captures: scenario
            .captures
            .iter()
            .map(|c| {
                Ok((
                    c.frame,
                    read(format!("{}.{}.bevy.png", scenario.name, c.label()))?,
                ))
            })
            .collect::<Result<_, String>>()?,
        spawns: value["spawns"]
            .as_array()
            .map(|a| {
                a.iter()
                    .map(|e| numbers(e).into_iter().map(|n| n as u32).collect())
                    .collect()
            })
            .unwrap_or_default(),
        gpu_ms: numbers(&value["gpu_ms"]),
        sim_ms: numbers(&value["sim_ms"]),
        first_spawn_update: value["first_spawn_update"].as_u64().unwrap_or(0) as u32,
        spans: value["spans"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default(),
    })
}

#[cfg(test)]
mod occlusion_tests {
    use super::*;

    #[test]
    fn camera_cut_is_exactly_after_frame_thirty() {
        let eye = Vec3::new(0.0, 4.0, 14.0);
        let target = Vec3::new(-6.0, 0.5, -20.0);
        assert_eq!(
            bench_camera_pose(OcclusionView::Cut, 30, eye, target),
            (eye, target)
        );
        assert_ne!(
            bench_camera_pose(OcclusionView::Cut, 31, eye, target),
            (eye, target)
        );
        assert_eq!(
            bench_camera_pose(OcclusionView::Moving, 30, eye, target),
            (eye, target)
        );
        assert_eq!(
            bench_camera_pose(OcclusionView::Stationary, 90, eye, target),
            (eye, target)
        );
    }
}
