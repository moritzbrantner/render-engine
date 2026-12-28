//! Parity scenarios. Each one is a `render_engine::scene::Scene` plus its objects; the Bevy side
//! translates both field by field (see `bevy_side.rs`).

use crate::content::{Assets, Geometry, Material, MeshInstance, OverlayImageRef};
use render_engine::glam::{Mat4, Quat, Vec2, Vec3, Vec4};
use render_engine::irradiance_volume::{IrradianceVolume, IrradianceVoxels};
use render_engine::material::{AlphaMode, ParallaxMappingMethod, Sampler, TextureData, UvChannel};
use render_engine::mesh::Shape;
use render_engine::renderer::{AmbientOcclusion, AmbientOcclusionQuality, Bloom};
use render_engine::scene::{
    Ambient, Camera, Cubemap, DayCycle, EnvironmentMap, Fog, FogFalloff, LightShadows, Moon,
    OverlayQuad, PointLight, RAW_SUNLIGHT, Scene, ShadowFilter, ShadowMapSizes, Sky, SpotLight,
    Sun, SunShadows, Tonemapping,
};
use render_engine::wgpu;
use std::sync::Arc;

pub struct Scenario {
    pub name: &'static str,
    /// Capability the scenario covers (an issue/doc label, printed by `--list`).
    pub capability: &'static str,
    /// Feature group (report filter, PR and decision-record links).
    pub feature: Feature,
    pub width: u32,
    pub height: u32,
    pub scene: Scene,
    pub objects: Vec<MeshInstance>,
    /// Mesh and texture data the objects refer to.
    pub assets: Assets,
}

/// Feature groups of the parity scenarios. The report page filters by them and links each one to
/// the PRs that introduced it and to its decision record.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Feature {
    Shadows,
    Tonemap,
    Ibl,
    Fog,
    PointSpot,
    TexturedProps,
    Sky,
    Culling,
    Skinning,
    Overlay,
    Foliage,
}

impl Feature {
    pub const ALL: [Feature; 11] = [
        Feature::Shadows,
        Feature::Tonemap,
        Feature::Ibl,
        Feature::Fog,
        Feature::PointSpot,
        Feature::TexturedProps,
        Feature::Sky,
        Feature::Culling,
        Feature::Skinning,
        Feature::Overlay,
        Feature::Foliage,
    ];

    pub fn id(self) -> &'static str {
        match self {
            Feature::Shadows => "shadows",
            Feature::Tonemap => "tonemap",
            Feature::Ibl => "ibl",
            Feature::Fog => "fog",
            Feature::PointSpot => "point_spot",
            Feature::TexturedProps => "textured_props",
            Feature::Sky => "sky",
            Feature::Culling => "culling",
            Feature::Skinning => "skinning",
            Feature::Overlay => "overlay",
            Feature::Foliage => "foliage",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Feature::Shadows => "Sun shadows",
            Feature::Tonemap => "Tone mapping",
            Feature::Ibl => "IBL",
            Feature::Fog => "Fog",
            Feature::PointSpot => "Point / spot",
            Feature::TexturedProps => "Textured props",
            Feature::Sky => "Sky",
            Feature::Culling => "Culling",
            Feature::Skinning => "Skinning",
            Feature::Overlay => "HUD overlay",
            Feature::Foliage => "Foliage",
        }
    }

    /// render-engine PRs that introduced the feature.
    pub fn prs(self) -> &'static [u32] {
        match self {
            Feature::Shadows => &[18],
            Feature::Tonemap => &[19, 23],
            Feature::Ibl => &[20],
            Feature::Fog => &[21],
            Feature::PointSpot => &[24],
            Feature::TexturedProps => &[25],
            Feature::Sky => &[26],
            Feature::Culling => &[30],
            Feature::Skinning => &[36],
            Feature::Overlay => &[103],
            Feature::Foliage => &[280],
        }
    }

    /// Heading anchor of the decision record in `docs/technical-decisions.md`: D5 pins every
    /// scenario's Bevy configuration, one paragraph per feature.
    pub fn decision(self) -> &'static str {
        "d5--pinned-bevy-configuration-per-scenario"
    }
}

pub fn all() -> Vec<Scenario> {
    let mut all = vec![
        sun_shadows(),
        camera_roll(),
        sun_cascades(),
        many_instances(),
    ];
    all.extend(tonemap_range());
    all.extend(color_grading());
    all.extend(ibl_materials());
    all.extend(fog_modes());
    all.extend(point_spot());
    all.push(many_lights());
    all.push(textured_props());
    all.extend(procedural_materials());
    all.push(anisotropic_ground());
    all.push(baked_maps_uv1());
    all.push(tangent_handedness());
    all.extend(parallax_mapping());
    all.push(skinned_figure());
    all.extend(sky_day_cycle());
    all.push(hud_overlay());
    all.push(hud_overlay_shapes());
    all.extend(bloom());
    all.extend(ssao());
    all.extend(foliage_cards());
    all.push(alpha_to_coverage_grass());
    all.push(foliage_translucency());
    all.push(taa_tufts());
    all.push(decal_road());
    all.push(irradiance_room());
    all
}

/// The rooms, shared with the bake (`bin/bake_irradiance.rs`).
#[path = "irradiance_room.rs"]
mod irradiance_room_layout;

/// `irradiance_room` (#669): a stone hall lit by the sun through one window, and a chamber behind
/// an archway that only light bounced off the hall's walls reaches, their indirect light in two
/// volumes baked by `bin/bake_irradiance.rs` (`assets/irradiance/`). The environment map would light
/// every wall like the outdoors; the volumes take its place, and only its specular reflection is
/// left. Everything in view has a full weight of volumes: where there is less, Bevy still leaves
/// the environment out and render-engine blends it in (`tests/irradiance_volume.rs`).
pub fn irradiance_room() -> Scenario {
    use irradiance_room_layout as room;
    let matt = |base_color| Material {
        base_color,
        perceptual_roughness: 0.9,
        ..Material::default()
    };
    let mut objects: Vec<_> = room::blocks()
        .into_iter()
        .map(|b| {
            let shape = Shape::Cuboid(b.max - b.min);
            MeshInstance::new(shape, (b.min + b.max) * 0.5, matt(b.albedo))
        })
        .collect();
    let (centre, radius, albedo) = room::BALL;
    let ball = Shape::Sphere {
        radius,
        sectors: 48,
        stacks: 24,
    };
    objects.push(MeshInstance::new(ball, centre, matt(albedo)));
    let baked: [&[u8]; 2] = [
        include_bytes!("../../assets/irradiance/room_hall.ktx2"),
        include_bytes!("../../assets/irradiance/room_chamber.ktx2"),
    ];
    let irradiance_volumes = room::volumes()
        .into_iter()
        .zip(baked)
        .map(|(v, bytes)| {
            let voxels = IrradianceVoxels::from_ktx2(bytes).expect("committed volume");
            assert_eq!(voxels.resolution(), v.voxels, "{}: bake it again", v.name);
            IrradianceVolume {
                world_from_volume: Mat4::from_scale_rotation_translation(
                    v.max - v.min,
                    Quat::IDENTITY,
                    (v.min + v.max) * 0.5,
                ),
                voxels: Arc::new(voxels),
                intensity: 1.0,
                falloff: v.falloff,
            }
        })
        .collect();
    let mut assets = Assets::default();
    assets.irradiance_volumes = irradiance_volumes;
    Scenario {
        name: "irradiance_room",
        capability: "irradiance volumes",
        feature: Feature::Ibl,
        width: 1280,
        height: 720,
        objects,
        assets,
        scene: Scene {
            camera: Camera {
                eye: Vec3::new(1.7, 1.8, 4.6),
                target: Vec3::new(-0.6, 1.45, -3.0),
                up: Vec3::Y,
                fov_y: 60f32.to_radians(),
                near: 0.1,
                ev100: 11.0,
                shadow_filter: ShadowFilter::Gaussian,
                tonemapping: Tonemapping::TonyMcMapface,
            },
            clear_color: rgb(0.55, 0.70, 0.90),
            sun: Some(Sun {
                direction: room::SUN_DIRECTION.normalize(),
                color: room::SUN_COLOR,
                illuminance: room::SUN_ILLUMINANCE,
                shadows: Some(SunShadows::single_cascade(20.0)),
            }),
            moon: None,
            sky: None,
            ambient: Ambient {
                color: Vec3::ONE,
                brightness: 0.0,
            },
            point_lights: Vec::new(),
            spot_lights: Vec::new(),
            shadow_maps: ShadowMapSizes::default(),
            environment: Some(tiergarten(IBL_INTENSITY)),
            fog: None,
            overlay: Vec::new(),
            time: 0.0,
        },
    }
}

/// `many_lights` (#94): the Forward+ bench's underground hall (`dungeon_64_shadowed`) under the
/// default clustered light assignment. 64 overlapping point and spot lights (8–14 m ranges, two
/// point and two spot shadow casters) over 121 pillars and 400 props, viewed down the hall, so
/// the cluster lists differ across the screen and through the depth slices and many lights end
/// in plain view.
pub fn many_lights() -> Scenario {
    let mut s = crate::forward_plus_scenes::dungeon("many_lights", 64, 4, 1280, 720);
    s.capability = "64 point + spot lights, clustered assignment (Forward+)";
    s
}

/// `skinned_figure`: Quaternius' CC0 base character (one 7281-vertex primitive on a 65-joint
/// rig, normal-mapped) skinned on the GPU in a pose away from its bind pose: arms lowered and
/// one bent forward, head and torso turned, one knee raised. Two copies share the mesh with
/// different skins, one of them mirrored, over a ground that catches both shadows; sun and
/// IBL as in `textured_props`.
pub fn skinned_figure() -> Scenario {
    let mut assets = Assets::default();
    let path = "figure/Superhero_Male.gltf";
    let prims = assets.load_gltf(path);
    let deg = |d: f32| d.to_radians();
    let x = |d| Quat::from_rotation_x(deg(d));
    let y = |d| Quat::from_rotation_y(deg(d));
    let z = |d| Quat::from_rotation_z(deg(d));
    let poses = [
        assets.load_skin(
            path,
            &[
                ("upperarm_l", z(-60.0)),
                ("upperarm_r", z(55.0) * y(-40.0)),
                ("lowerarm_r", z(-70.0)),
                ("spine_02", x(12.0)),
                ("Head", x(-20.0)),
                ("thigh_l", z(35.0)),
                ("calf_l", z(-60.0)),
            ],
        ),
        assets.load_skin(
            path,
            &[
                ("upperarm_l", z(-70.0)),
                ("upperarm_r", z(70.0)),
                ("spine_01", x(-10.0)),
                ("thigh_r", z(20.0)),
                ("calf_r", z(-30.0)),
            ],
        ),
    ];
    let mut objects = vec![MeshInstance::new(
        Shape::Plane(Vec2::splat(10.0)),
        Vec3::ZERO,
        Material {
            base_color: rgb(0.32, 0.30, 0.26),
            perceptual_roughness: 0.9,
            ..Material::default()
        },
    )];
    for (skin, translation, yaw, scale) in [
        (poses[0], Vec3::new(-0.5, 0.0, 0.0), 20.0f32, Vec3::ONE),
        (
            poses[1],
            Vec3::new(0.6, 0.0, -0.6),
            -25.0,
            Vec3::new(-1.0, 1.0, 1.0),
        ),
    ] {
        for p in &prims {
            objects.push(MeshInstance {
                geometry: Geometry::Mesh(p.mesh),
                translation,
                rotation: Quat::from_rotation_y(yaw.to_radians()),
                scale,
                material: p.material,
                skin: Some(skin),
            });
        }
    }
    let base = textured_props();
    Scenario {
        name: "skinned_figure",
        capability: "GPU skinning (SkinnedMesh)",
        feature: Feature::Skinning,
        scene: Scene {
            camera: Camera {
                eye: Vec3::new(0.6, 1.5, 3.6),
                target: Vec3::new(0.0, 0.95, -0.2),
                ..base.scene.camera
            },
            ..base.scene
        },
        objects,
        assets,
        ..base
    }
}

/// `sky_day_cycle`: the `sun_shadows` ground and boxes on a wide plain under Bevy's atmosphere
/// (Hillaire LUTs, aerial perspective, sun disc) with its environment-map light as the only
/// ambient light, at four times of one `DayCycle` (noon at 60°): noon, golden hour (sun at 15°),
/// dusk (2°, the disc touching the horizon) and night (sun 10° below the horizon, a moon
/// trailing it by two hours at about 16°). The camera looks west into the sunset; the sun's
/// raw illuminance is `RAW_SUNLIGHT` throughout, so the atmosphere alone dims and reddens it.
pub fn sky_day_cycle() -> [Scenario; 4] {
    let cycle = DayCycle {
        noon_elevation: 60f32.to_radians(),
        moon_lag_hours: 2.0,
    };
    let base = sun_shadows();
    let mut objects = base.objects;
    objects[0] = MeshInstance::new(
        Shape::Plane(Vec2::splat(400.0)),
        Vec3::ZERO,
        Material {
            base_color: rgb(0.20, 0.24, 0.14),
            perceptual_roughness: 0.9,
            ..Material::default()
        },
    );
    let views = [
        ("sky_day_cycle_noon", 12.0, false, 14.5),
        (
            "sky_day_cycle_golden",
            cycle.afternoon_hour(15f32.to_radians()),
            false,
            13.5,
        ),
        (
            "sky_day_cycle_dusk",
            cycle.afternoon_hour(2f32.to_radians()),
            false,
            11.0,
        ),
        (
            "sky_day_cycle_night",
            cycle.afternoon_hour(-10f32.to_radians()),
            true,
            3.5,
        ),
    ];
    views.map(|(name, hours, moon, ev100)| Scenario {
        name,
        capability: "time-of-day sky (atmosphere)",
        feature: Feature::Sky,
        width: 1280,
        height: 720,
        objects: objects.clone(),
        assets: Default::default(),
        scene: Scene {
            camera: Camera {
                eye: Vec3::new(6.0, 1.8, -1.0),
                target: Vec3::new(0.0, 1.4, 0.6),
                up: Vec3::Y,
                fov_y: 45f32.to_radians(),
                near: 0.1,
                ev100,
                shadow_filter: ShadowFilter::Gaussian,
                tonemapping: Tonemapping::TonyMcMapface,
            },
            clear_color: Vec3::ZERO,
            sun: Some(Sun {
                direction: -cycle.to_sun(hours),
                color: Vec3::ONE,
                illuminance: RAW_SUNLIGHT,
                shadows: Some(SunShadows::default()),
            }),
            moon: moon.then(|| Moon {
                direction: -cycle.to_moon(hours),
                color: rgb(0.80, 0.85, 1.0),
                illuminance: 0.3,
            }),
            sky: Some(Sky::default()),
            ambient: Ambient {
                color: Vec3::ONE,
                brightness: 0.0,
            },
            point_lights: Vec::new(),
            spot_lights: Vec::new(),
            shadow_maps: ShadowMapSizes::default(),
            environment: None,
            fog: None,
            overlay: Vec::new(),
            time: 0.0,
        },
    })
}

/// CC0 glTF props (Quaternius, `assets/props/`) with base-colour, normal and
/// metallic-roughness textures on a ground plane: an anvil and a cauldron in the shared metal
/// trim sheet, a crate in wood and metal, two alpha-masked, double-sided bushes (one mirrored)
/// and a blended glass ball, under a cascaded sun and the Tiergarten environment map. The crate
/// appears twice from one mesh upload.
pub fn textured_props() -> Scenario {
    let mut assets = Assets::default();
    let mut objects = vec![MeshInstance::new(
        Shape::Plane(Vec2::splat(10.0)),
        Vec3::ZERO,
        Material {
            base_color: rgb(0.32, 0.30, 0.26),
            perceptual_roughness: 0.9,
            ..Material::default()
        },
    )];
    let placements: [(&str, Vec3, f32, Vec3); 6] = [
        ("Anvil.gltf", Vec3::new(-1.1, 0.0, 0.5), 25.0, Vec3::ONE),
        (
            "Cauldron.gltf",
            Vec3::new(1.0, 0.0, 0.2),
            0.0,
            Vec3::splat(0.9),
        ),
        (
            "FarmCrate_Empty.gltf",
            Vec3::new(-0.2, 0.0, -0.6),
            -15.0,
            Vec3::splat(1.4),
        ),
        (
            "FarmCrate_Empty.gltf",
            Vec3::new(-0.15, 0.32, -0.6),
            10.0,
            Vec3::splat(1.4),
        ),
        (
            "Bush_Common.gltf",
            Vec3::new(-2.0, 0.0, -1.6),
            0.0,
            Vec3::splat(0.8),
        ),
        // Mirrored: the renderer flips the winding (and the tangent sign).
        (
            "Bush_Common.gltf",
            Vec3::new(1.9, 0.0, -1.4),
            40.0,
            Vec3::new(-0.7, 0.7, 0.7),
        ),
    ];
    let mut loaded: Vec<(&str, Vec<crate::content::Primitive>)> = Vec::new();
    for (file, translation, yaw, scale) in placements {
        if !loaded.iter().any(|(f, _)| *f == file) {
            let prims = assets.load_gltf(&format!("props/{file}"));
            loaded.push((file, prims));
        }
        let (_, prims) = loaded.iter().find(|(f, _)| *f == file).unwrap();
        for p in prims {
            let local = p.node_transform.to_scale_rotation_translation();
            assert_eq!(local.1, Quat::IDENTITY, "props have untransformed nodes");
            objects.push(MeshInstance {
                geometry: Geometry::Mesh(p.mesh),
                translation,
                rotation: Quat::from_rotation_y(yaw.to_radians()),
                scale,
                material: p.material,
                skin: None,
            });
        }
    }
    objects.push(MeshInstance::new(
        Shape::Sphere {
            radius: 0.3,
            sectors: 48,
            stacks: 24,
        },
        Vec3::new(0.3, 0.3, 1.3),
        Material {
            base_color: rgb(0.55, 0.75, 0.9),
            alpha: 0.35,
            perceptual_roughness: 0.1,
            alpha_mode: AlphaMode::Blend,
            ..Material::default()
        },
    ));
    let scene = Scene {
        camera: Camera {
            eye: Vec3::new(2.4, 1.9, 3.6),
            target: Vec3::new(-0.1, 0.35, -0.2),
            up: Vec3::Y,
            fov_y: 45f32.to_radians(),
            near: 0.1,
            ev100: 11.5,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::TonyMcMapface,
        },
        clear_color: rgb(0.45, 0.50, 0.55),
        sun: Some(Sun {
            direction: Vec3::new(0.5, -1.0, -0.7).normalize(),
            color: rgb(1.0, 0.95, 0.88),
            illuminance: 10_000.0,
            shadows: Some(SunShadows::default()),
        }),
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 0.0,
        },
        point_lights: Vec::new(),
        spot_lights: Vec::new(),
        shadow_maps: ShadowMapSizes::default(),
        environment: Some(tiergarten(IBL_INTENSITY)),
        fog: None,
        overlay: Vec::new(),
        time: 0.0,
        moon: None,
        sky: None,
    };
    Scenario {
        name: "textured_props",
        capability: "consumer meshes + textured StandardMaterial",
        feature: Feature::TexturedProps,
        width: 1280,
        height: 720,
        scene,
        objects,
        assets,
    }
}

/// asset-tooling's procedural PBR materials (#210, its pinned `procedural-materials` kit): rough
/// rock and cobbles, oak bark and planks, linen and wool, each on a 1.4 × 1.0 m slab with a ball
/// resting on it, at the kit's physical scale (`assets/materials/`, written by
/// `examples/material_showcase.rs --export-oracle`: base colour, tangent-space normal and ORM
/// maps at 256 px from the kit's own mip chain), on a wide ground under two fixed lights, the
/// showcase's `studio` and `low_sun` (it draws the same board from the full-resolution kit):
///
/// - `procedural_materials`: a raking 10 000 lx sun from the left at 25° with cascaded shadows
///   and the Tiergarten environment map.
/// - `procedural_materials_low_sun`: the sun 10° above the horizon under Bevy's atmosphere, its
///   environment light the only ambient light: the normal maps' relief.
pub fn procedural_materials() -> [Scenario; 2] {
    // Each scenario owns its assets.
    let content = || {
        let mut assets = Assets::default();
        let mut objects = vec![MeshInstance::new(
            Shape::Plane(Vec2::splat(60.0)),
            Vec3::ZERO,
            Material {
                base_color: rgb(0.32, 0.30, 0.26),
                perceptual_roughness: 0.9,
                ..Material::default()
            },
        )];
        for p in assets.load_gltf("materials/showcase.gltf") {
            let (scale, rotation, translation) = p.node_transform.to_scale_rotation_translation();
            objects.push(MeshInstance {
                geometry: Geometry::Mesh(p.mesh),
                translation,
                rotation,
                scale,
                material: p.material,
                skin: None,
            });
        }
        (assets, objects)
    };
    let studio = Scene {
        camera: Camera {
            eye: Vec3::new(0.0, 2.45, 3.75),
            target: Vec3::new(0.0, 0.1, -0.05),
            up: Vec3::Y,
            fov_y: 45f32.to_radians(),
            near: 0.1,
            ev100: 12.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::TonyMcMapface,
        },
        clear_color: rgb(0.45, 0.50, 0.55),
        sun: Some(Sun {
            direction: Vec3::new(1.0, -0.5, -0.35).normalize(),
            color: rgb(1.0, 0.95, 0.88),
            illuminance: 10_000.0,
            shadows: Some(SunShadows::default()),
        }),
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 0.0,
        },
        point_lights: Vec::new(),
        spot_lights: Vec::new(),
        shadow_maps: ShadowMapSizes::default(),
        environment: Some(tiergarten(IBL_INTENSITY)),
        fog: None,
        overlay: Vec::new(),
        time: 0.0,
        moon: None,
        sky: None,
    };
    let e = 10f32.to_radians();
    let low_sun = Scene {
        camera: Camera {
            ev100: 13.0,
            ..studio.camera
        },
        clear_color: Vec3::ZERO,
        sun: Some(Sun {
            direction: -Vec3::new(-0.8 * e.cos(), e.sin(), 0.6 * e.cos()).normalize(),
            color: Vec3::ONE,
            illuminance: RAW_SUNLIGHT,
            shadows: Some(SunShadows::default()),
        }),
        sky: Some(Sky::default()),
        environment: None,
        ..studio.clone()
    };
    let board = |name, capability, scene| {
        let (assets, objects) = content();
        Scenario {
            name,
            capability,
            feature: Feature::TexturedProps,
            width: 1280,
            height: 720,
            scene,
            objects,
            assets,
        }
    };
    [
        board(
            "procedural_materials",
            "procedural PBR materials (stone, wood, cloth)",
            studio,
        ),
        board(
            "procedural_materials_low_sun",
            "procedural PBR materials under a low sun (atmosphere)",
            low_sun,
        ),
    ]
}

/// `anisotropic_ground` (#262): the kit's cobbles (base colour and normal map, `assets/materials/`)
/// repeating every metre over a 400 m ground seen from a standing eye height (1.7 m) towards the
/// horizon, under a 35° sun and the Tiergarten environment map, every texture sampled at
/// anisotropy 16 (`Sampler::anisotropy_clamp`, Bevy's `ImageSamplerDescriptor::anisotropy_clamp`).
/// At grazing angles trilinear filtering blurs the cobbles into their mean within a few metres;
/// 16 taps along the footprint keep them out to the middle distance.
pub fn anisotropic_ground() -> Scenario {
    let mut assets = Assets::default();
    let sampler = Sampler {
        anisotropy_clamp: Some(16),
        ..Sampler::default()
    };
    let base = assets.load_texture(
        "materials/textures/stone.cobble.baseColor.png",
        true,
        sampler,
    );
    let normal = assets.load_texture("materials/textures/stone.cobble.normal.png", false, sampler);
    let mut ground = render_engine::mesh::MeshData::shape(Shape::Plane(Vec2::splat(400.0)));
    ground.uvs = ground
        .positions
        .iter()
        .map(|p| Vec2::new(p.x, p.z))
        .collect();
    let ground = assets.add_generated_mesh(ground);
    let objects = vec![MeshInstance {
        geometry: Geometry::Mesh(ground),
        translation: Vec3::ZERO,
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
        material: Material {
            perceptual_roughness: 0.8,
            base_color_texture: Some(base),
            normal_map_texture: Some(normal),
            ..Material::default()
        },
        skin: None,
    }];
    let scene = Scene {
        camera: Camera {
            eye: Vec3::new(0.0, 1.7, 0.0),
            target: Vec3::new(0.0, 0.7, -10.0),
            up: Vec3::Y,
            fov_y: 50f32.to_radians(),
            near: 0.1,
            ev100: 12.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::TonyMcMapface,
        },
        clear_color: rgb(0.45, 0.50, 0.55),
        sun: Some(Sun {
            direction: Vec3::new(0.6, -0.57, -0.55).normalize(),
            color: rgb(1.0, 0.95, 0.88),
            illuminance: 10_000.0,
            shadows: None,
        }),
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 0.0,
        },
        point_lights: Vec::new(),
        spot_lights: Vec::new(),
        shadow_maps: ShadowMapSizes::default(),
        environment: Some(tiergarten(IBL_INTENSITY)),
        fog: None,
        overlay: Vec::new(),
        time: 0.0,
        moon: None,
        sky: None,
    };
    Scenario {
        name: "anisotropic_ground",
        capability: "anisotropic texture filtering on a grazing ground (16×)",
        feature: Feature::TexturedProps,
        width: 1280,
        height: 720,
        scene,
        objects,
        assets,
    }
}

/// `baked_maps_uv1` (#337): masonry blocks drawn high to low, as asset-tooling bakes its kits: a
/// tiling rock colour and roughness on the first UV set (one repeat a metre), and a normal map and
/// occlusion baked onto unique second UVs (`UvChannel::Uv1`, Bevy's `*_channel`): each face its
/// cell of a 3 × 2 atlas, with a chamfer along its edges and a few round dents, darker in the
/// dents and crevices. Under a raking 10 000 lx sun with cascaded shadows and the Tiergarten
/// environment map, whose diffuse light the occlusion darkens. The normal map is tangent space
/// along the mesh's tangents, which come from the first UVs (Bevy's rule): each face's second UVs
/// run the same way as its first, so they fit.
pub fn baked_maps_uv1() -> Scenario {
    let mut assets = Assets::default();
    let tiling = Sampler::default();
    let rock = assets.load_texture("materials/textures/stone.rock.baseColor.png", true, tiling);
    let orm = assets.load_texture("materials/textures/stone.rock.orm.png", false, tiling);
    let baked = Sampler {
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        ..Sampler::default()
    };
    let (normal, occlusion) = baked_block_maps(256);
    let normal = assets.add_rgba(256, 256, normal, false, baked);
    let occlusion = assets.add_rgba(256, 256, occlusion, false, baked);
    let material = Material {
        perceptual_roughness: 1.0,
        base_color_texture: Some(rock),
        metallic_roughness_texture: Some(orm),
        normal_map_texture: Some(normal),
        normal_map_channel: UvChannel::Uv1,
        occlusion_texture: Some(occlusion),
        occlusion_channel: UvChannel::Uv1,
        ..Material::default()
    };
    let mut objects = vec![MeshInstance::new(
        Shape::Plane(Vec2::splat(60.0)),
        Vec3::ZERO,
        Material {
            base_color: rgb(0.32, 0.30, 0.26),
            perceptual_roughness: 0.9,
            ..Material::default()
        },
    )];
    for (size, at, turn) in [
        (Vec3::new(2.0, 1.0, 0.6), Vec3::new(-0.9, 0.5, -0.45), 15.0),
        (Vec3::splat(0.8), Vec3::new(1.05, 0.4, 0.25), -30.0),
        (Vec3::new(0.5, 1.6, 0.5), Vec3::new(0.35, 0.8, -1.45), 40.0),
    ] {
        let mesh = assets.add_generated_mesh(baked_block(size));
        objects.push(MeshInstance {
            geometry: Geometry::Mesh(mesh),
            translation: at,
            rotation: Quat::from_rotation_y(f32::to_radians(turn)),
            scale: Vec3::ONE,
            material,
            skin: None,
        });
    }
    let scene = Scene {
        camera: Camera {
            eye: Vec3::new(0.3, 2.3, 3.4),
            target: Vec3::new(0.0, 0.45, -0.4),
            up: Vec3::Y,
            fov_y: 45f32.to_radians(),
            near: 0.1,
            ev100: 12.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::TonyMcMapface,
        },
        clear_color: rgb(0.45, 0.50, 0.55),
        sun: Some(Sun {
            direction: Vec3::new(1.0, -0.5, -0.35).normalize(),
            color: rgb(1.0, 0.95, 0.88),
            illuminance: 10_000.0,
            shadows: Some(SunShadows::default()),
        }),
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 0.0,
        },
        point_lights: Vec::new(),
        spot_lights: Vec::new(),
        shadow_maps: ShadowMapSizes::default(),
        environment: Some(tiergarten(IBL_INTENSITY)),
        fog: None,
        overlay: Vec::new(),
        time: 0.0,
        moon: None,
        sky: None,
    };
    Scenario {
        name: "baked_maps_uv1",
        capability: "second UV set: tiling colour on UV0, baked normal and occlusion on UV1",
        feature: Feature::TexturedProps,
        width: 1280,
        height: 720,
        scene,
        objects,
        assets,
    }
}

/// The atlas cell of each of [`baked_block`]'s faces in its second UVs: 3 × 2 cells, each kept 4
/// texels (of 256) inside its edges so filtering does not reach the next.
fn baked_cell(face: usize) -> (Vec2, Vec2) {
    let size = Vec2::new(1.0 / 3.0, 0.5);
    let margin = Vec2::splat(4.0 / 256.0);
    let lo = Vec2::new((face % 3) as f32, (face / 3) as f32) * size;
    (lo + margin, size - 2.0 * margin)
}

/// A box of full side lengths `size` with a quad per face (outward normals, as `Shape::Cuboid`'s):
/// first UVs in metres along the face and second UVs over its [`baked_cell`] the same way round
/// (the caller generates tangents from the first).
fn baked_block(size: Vec3) -> render_engine::mesh::MeshData {
    let mut mesh = render_engine::mesh::MeshData::default();
    let h = size * 0.5;
    for (face, n) in [Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y, Vec3::Z, -Vec3::Z]
        .into_iter()
        .enumerate()
    {
        let u = if n.y.abs() > 0.5 {
            Vec3::X
        } else {
            Vec3::Y.cross(n).normalize()
        };
        let v = n.cross(u);
        let (half_u, half_v) = (u.abs().dot(h), v.abs().dot(h));
        let (lo, extent) = baked_cell(face);
        let base = mesh.positions.len() as u32;
        for (a, b) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            mesh.positions
                .push(n * n.abs().dot(h) + u * half_u * a + v * half_v * b);
            mesh.normals.push(n);
            mesh.uvs.push(Vec2::new(a * half_u, b * half_v));
            mesh.uvs_1
                .push(lo + Vec2::new((a + 1.0) * 0.5, (b + 1.0) * 0.5) * extent);
        }
        mesh.indices
            .extend([base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    mesh
}

/// [`baked_block`]'s maps on its second UVs, `size` texels square, RGBA8: a tangent-space normal
/// map (glTF, +Y towards decreasing v in both UV sets) and an occlusion map (R),
/// computed from a height field per face: a chamfer 8 % of the face wide along its edges and three
/// round dents. Outside a cell the nearest texel of its face repeats.
fn baked_block_maps(size: u32) -> (Vec<u8>, Vec<u8>) {
    let dents = [
        (Vec2::new(0.30, 0.35), 0.13),
        (Vec2::new(0.68, 0.62), 0.10),
        (Vec2::new(0.42, 0.78), 0.07),
    ];
    // Depth below the face at `p` in [0, 1]² (in face widths).
    let depth = |p: Vec2| {
        let edge = p.x.min(1.0 - p.x).min(p.y).min(1.0 - p.y);
        let mut d = (0.08 - edge).max(0.0) * 0.6;
        for (centre, r) in dents {
            let q = p.distance_squared(centre);
            if q < r * r {
                d = d.max(((r * r - q).sqrt() - 0.25 * r) * 0.5);
            }
        }
        d
    };
    let (mut normal, mut occlusion) = (Vec::new(), Vec::new());
    for y in 0..size {
        for x in 0..size {
            let uv = (Vec2::new(x as f32, y as f32) + 0.5) / size as f32;
            let face = (uv.x * 3.0).floor().min(2.0) as usize + 3 * usize::from(uv.y >= 0.5);
            let (lo, extent) = baked_cell(face);
            let p = ((uv - lo) / extent).clamp(Vec2::ZERO, Vec2::ONE);
            let e = 1.0 / 512.0;
            let dx = (depth(p + Vec2::X * e) - depth(p - Vec2::X * e)) / (2.0 * e);
            let dy = (depth(p + Vec2::Y * e) - depth(p - Vec2::Y * e)) / (2.0 * e);
            // The surface is −depth: its normal leans down the slope, away from the deeper side.
            let n = Vec3::new(dx, -dy, 1.0).normalize() * 0.5 + Vec3::splat(0.5);
            normal.extend((n * 255.0).round().to_array().map(|c| c as u8));
            normal.push(255);
            let ao = (1.0 - 3.0 * depth(p)).clamp(0.3, 1.0);
            let ao = (ao * 255.0).round() as u8;
            occlusion.extend([ao, ao, ao, 255]);
        }
    }
    (normal, occlusion)
}

/// Ordinary and mirrored UVs (#355), generated tangents beside authored glTF tangents.
/// A normal map tilts towards +green, so the sign error reverses the response to the sun.
pub fn tangent_handedness() -> Scenario {
    let mut assets = Assets::default();
    let rgba = vec![128, 218, 218, 255];
    let normal = assets.add_rgba(1, 1, rgba, false, Sampler::default());
    let material = Material {
        base_color: Vec3::splat(0.5),
        perceptual_roughness: 1.0,
        normal_map_texture: Some(normal),
        ..Material::default()
    };
    let mut objects = Vec::new();
    for sign in [1.0, -1.0] {
        let mut plane = render_engine::mesh::MeshData::shape(Shape::Plane(Vec2::splat(1.4)));
        plane.uvs = plane
            .positions
            .iter()
            .map(|p| Vec2::new(sign * p.x, p.z) / 1.4 + 0.5)
            .collect();
        let generated = assets.add_generated_mesh(plane.clone());
        // Analytic glTF tangent for this UV orientation, independent of the generator.
        plane.tangents = vec![(sign * Vec3::X).extend(sign); plane.positions.len()];
        let authored = assets.meshes.len();
        assets.meshes.push(plane);
        for (mesh, x) in [(generated, -0.8), (authored, 0.8)] {
            objects.push(MeshInstance {
                geometry: Geometry::Mesh(mesh),
                translation: Vec3::new(x, 0.0, sign * 0.8),
                rotation: Quat::IDENTITY,
                scale: Vec3::ONE,
                material,
                skin: None,
            });
        }
    }
    let scene = Scene {
        camera: Camera {
            eye: Vec3::new(0.0, 4.0, 3.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y: 45f32.to_radians(),
            near: 0.1,
            ev100: 12.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::AcesFitted,
        },
        clear_color: Vec3::splat(0.05),
        sun: Some(Sun {
            direction: Vec3::new(0.0, -0.6, 0.8),
            color: Vec3::ONE,
            illuminance: 20_000.0,
            shadows: None,
        }),
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 100.0,
        },
        point_lights: Vec::new(),
        spot_lights: Vec::new(),
        shadow_maps: ShadowMapSizes::default(),
        environment: None,
        fog: None,
        overlay: Vec::new(),
        time: 0.0,
        moon: None,
        sky: None,
    };
    Scenario {
        name: "tangent_handedness",
        capability: "glTF tangent handedness on ordinary and mirrored UVs",
        feature: Feature::TexturedProps,
        width: 640,
        height: 480,
        scene,
        objects,
        assets,
    }
}

/// `parallax_mapping` and `parallax_occlusion` (#362), after Bevy's `parallax_mapping` example:
/// ambientCG's CC0 `Bricks076C` (`assets/parallax/`: colour, OpenGL normal map, roughness and
/// its displacement inverted into Bevy's depth map, 256²) on a metre cube, one repeat a face, and
/// on the ground, one repeat a metre, under a low 16° sun with cascaded shadows and the Tiergarten
/// environment map, seen from low enough that the bricks' faces turn edge-on towards the horizon.
/// `parallax_mapping` takes the example's relief mapping (four binary steps, 32 layers, a depth of
/// 0.09); `parallax_occlusion` Bevy's default parallax occlusion mapping (16 layers, 0.1).
pub fn parallax_mapping() -> [Scenario; 2] {
    [
        (
            "parallax_mapping",
            "parallax mapping: relief mapping through a depth map",
            ParallaxMappingMethod::Relief { max_steps: 4 },
            32.0,
            0.09,
        ),
        (
            "parallax_occlusion",
            "parallax mapping: parallax occlusion mapping through a depth map",
            ParallaxMappingMethod::Occlusion,
            16.0,
            0.1,
        ),
    ]
    .map(|(name, capability, method, layers, depth)| {
        let mut assets = Assets::default();
        let tiling = Sampler::default();
        let load = |assets: &mut Assets, map: &str, srgb| {
            assets.load_texture(&format!("parallax/bricks.{map}.png"), srgb, tiling)
        };
        let material = Material {
            perceptual_roughness: 1.0,
            base_color_texture: Some(load(&mut assets, "baseColor", true)),
            metallic_roughness_texture: Some(load(&mut assets, "orm", false)),
            normal_map_texture: Some(load(&mut assets, "normal", false)),
            depth_map: Some(load(&mut assets, "depth", false)),
            parallax_depth_scale: depth,
            parallax_mapping_method: method,
            max_parallax_layer_count: layers,
            ..Material::default()
        };
        let ground = assets.add_generated_mesh(parallax_ground(8.0));
        let cube = assets.add_generated_mesh(parallax_cube(1.0));
        let objects = vec![
            MeshInstance {
                geometry: Geometry::Mesh(ground),
                translation: Vec3::ZERO,
                rotation: Quat::IDENTITY,
                scale: Vec3::ONE,
                material,
                skin: None,
            },
            MeshInstance {
                geometry: Geometry::Mesh(cube),
                translation: Vec3::new(0.0, 0.5, 0.0),
                rotation: Quat::from_rotation_y(-20f32.to_radians()),
                scale: Vec3::ONE,
                material,
                skin: None,
            },
        ];
        let scene = Scene {
            camera: Camera {
                eye: Vec3::new(1.9, 1.15, 2.5),
                target: Vec3::new(-0.1, 0.35, -0.1),
                up: Vec3::Y,
                fov_y: 45f32.to_radians(),
                near: 0.1,
                ev100: 11.0,
                shadow_filter: ShadowFilter::Gaussian,
                tonemapping: Tonemapping::TonyMcMapface,
            },
            clear_color: rgb(0.45, 0.50, 0.55),
            sun: Some(Sun {
                direction: Vec3::new(0.45, -0.3, -0.85).normalize(),
                color: rgb(1.0, 0.92, 0.8),
                illuminance: 10_000.0,
                shadows: Some(SunShadows::default()),
            }),
            ambient: Ambient {
                color: Vec3::ONE,
                brightness: 0.0,
            },
            point_lights: Vec::new(),
            spot_lights: Vec::new(),
            shadow_maps: ShadowMapSizes::default(),
            environment: Some(tiergarten(IBL_INTENSITY)),
            fog: None,
            overlay: Vec::new(),
            time: 0.0,
            moon: None,
            sky: None,
        };
        Scenario {
            name,
            capability,
            feature: Feature::TexturedProps,
            width: 1280,
            height: 720,
            scene,
            objects,
            assets,
        }
    })
}

/// A square ground `size` metres wide, its UVs in metres (x along u, z along v), so its texture
/// repeats every metre; the caller generates tangents.
fn parallax_ground(size: f32) -> render_engine::mesh::MeshData {
    let mut mesh = render_engine::mesh::MeshData::shape(Shape::Plane(Vec2::splat(size)));
    mesh.uvs = mesh.positions.iter().map(|p| Vec2::new(p.x, p.z)).collect();
    mesh
}

/// A cube of side `size` with one texture repeat per face, upright on its sides (v down the face,
/// as images run) and, on top and bottom, x along u and z along v; the caller generates tangents.
fn parallax_cube(size: f32) -> render_engine::mesh::MeshData {
    let mut mesh = render_engine::mesh::MeshData::shape(Shape::Cuboid(Vec3::splat(size)));
    mesh.uvs = mesh
        .positions
        .iter()
        .zip(&mesh.normals)
        .map(|(p, n)| {
            let p = *p / size + Vec3::splat(0.5);
            if n.y.abs() > 0.5 {
                Vec2::new(p.x, p.z)
            } else {
                // Across the face (to the right seen from outside), then down it.
                let right = Vec3::Y.cross(*n);
                let across = if right.dot(Vec3::ONE) > 0.0 {
                    right.dot(p)
                } else {
                    1.0 + right.dot(p)
                };
                Vec2::new(across, 1.0 - p.y)
            }
        })
        .collect();
    mesh
}

/// A dusk courtyard under low ambient light: a shadow-casting lantern hanging among PBR boxes, a
/// wall torch, a short-range ground light whose range ends inside the view, a shadow-casting
/// spot light from above and an unshadowed uplight washing a wall (a spot pointing upwards).
/// Rendered with the Gaussian filter, with 2×2 PCF on smaller maps, and with soft shadows (PCSS)
/// from both shadow-casting lights grown to 0.4 m spheres.
pub fn point_spot() -> [Scenario; 3] {
    let dielectric = |base_color, perceptual_roughness| Material {
        base_color,
        perceptual_roughness,
        ..Material::default()
    };
    let stone = dielectric(rgb(0.55, 0.52, 0.47), 0.85);
    let meshes = vec![
        MeshInstance::new(
            Shape::Plane(Vec2::splat(14.0)),
            Vec3::ZERO,
            dielectric(rgb(0.40, 0.38, 0.34), 0.8),
        ),
        // North and west walls.
        MeshInstance::new(
            Shape::Cuboid(Vec3::new(14.0, 3.0, 0.5)),
            Vec3::new(0.0, 1.5, -6.75),
            stone,
        ),
        MeshInstance::new(
            Shape::Cuboid(Vec3::new(0.5, 3.0, 13.0)),
            Vec3::new(-6.75, 1.5, -0.25),
            stone,
        ),
        // Boxes around the lantern.
        MeshInstance::new(
            Shape::Cuboid(Vec3::ONE),
            Vec3::new(-1.8, 0.5, 0.9),
            dielectric(rgb(0.70, 0.08, 0.06), 0.45),
        ),
        MeshInstance::new(
            Shape::Cuboid(Vec3::splat(1.2)),
            Vec3::new(1.6, 0.6, -1.2),
            Material {
                base_color: rgb(1.0, 0.71, 0.29),
                metallic: 1.0,
                perceptual_roughness: 0.3,
                ..Material::default()
            },
        ),
        MeshInstance::new(
            Shape::Cuboid(Vec3::new(0.7, 2.4, 0.7)),
            Vec3::new(-0.6, 1.2, -2.6),
            dielectric(rgb(0.10, 0.25, 0.65), 0.6),
        )
        .rotated(Quat::from_rotation_y(30f32.to_radians())),
        MeshInstance::new(
            Shape::Cuboid(Vec3::new(1.8, 0.4, 0.6)),
            Vec3::new(0.6, 0.2, 2.0),
            dielectric(rgb(0.85, 0.85, 0.82), 0.2),
        )
        .rotated(Quat::from_rotation_y(-20f32.to_radians())),
        MeshInstance::new(
            Shape::Sphere {
                radius: 0.5,
                sectors: 48,
                stacks: 24,
            },
            Vec3::new(2.8, 0.5, 1.4),
            dielectric(rgb(0.20, 0.55, 0.25), 0.35),
        ),
    ];
    let scene = Scene {
        camera: Camera {
            eye: Vec3::new(7.0, 6.0, 9.0),
            target: Vec3::new(-0.5, 0.5, -1.0),
            up: Vec3::Y,
            fov_y: 45f32.to_radians(),
            near: 0.1,
            ev100: 4.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::TonyMcMapface,
        },
        clear_color: rgb(0.03, 0.04, 0.08),
        sun: None,
        point_lights: vec![
            // Wall torch.
            PointLight {
                position: Vec3::new(-6.2, 2.0, -2.5),
                color: rgb(1.0, 0.6, 0.3),
                intensity: 3000.0,
                range: 7.0,
                radius: 0.1,
                shadows: None,
            },
            // Hanging lantern; listed second, shaded first (shadow casters lead, as in Bevy).
            PointLight {
                position: Vec3::new(0.0, 2.2, 0.0),
                color: rgb(1.0, 0.82, 0.6),
                intensity: 8000.0,
                range: 12.0,
                radius: 0.08,
                shadows: Some(LightShadows::POINT),
            },
            // A ground light whose 2.5 m range ends in plain view.
            PointLight {
                position: Vec3::new(4.0, 0.3, 3.5),
                color: rgb(0.5, 0.7, 1.0),
                intensity: 1500.0,
                range: 2.5,
                radius: 0.0,
                shadows: None,
            },
        ],
        spot_lights: vec![
            // Uplight on the north wall: points upwards (the spot direction's y sign).
            SpotLight {
                position: Vec3::new(3.5, 0.1, -5.8),
                direction: Vec3::new(0.0, 1.0, -0.35),
                color: rgb(0.7, 0.8, 1.0),
                intensity: 20_000.0,
                range: 6.0,
                radius: 0.0,
                inner_angle: 10f32.to_radians(),
                outer_angle: 30f32.to_radians(),
                shadows: None,
            },
            SpotLight {
                position: Vec3::new(4.5, 5.0, -3.5),
                direction: Vec3::new(-0.5, 0.0, 0.2) - Vec3::new(4.5, 5.0, -3.5),
                color: rgb(1.0, 0.95, 0.85),
                intensity: 60_000.0,
                range: 15.0,
                radius: 0.1,
                inner_angle: 20f32.to_radians(),
                outer_angle: 32f32.to_radians(),
                shadows: Some(LightShadows::SPOT),
            },
        ],
        shadow_maps: ShadowMapSizes::default(),
        ambient: Ambient {
            color: rgb(0.45, 0.55, 0.85),
            brightness: 4.0,
        },
        environment: None,
        fog: None,
        overlay: Vec::new(),
        time: 0.0,
        moon: None,
        sky: None,
    };
    // Coarse maps, so the 2×2 filter's texel steps cover enough pixels to gate.
    let mut hardware = scene.clone();
    hardware.camera.shadow_filter = ShadowFilter::Hardware2x2;
    hardware.shadow_maps = ShadowMapSizes {
        directional: 512,
        point: 256,
    };
    // Bevy's penumbrae stay narrow even from large lights, so the camera moves in on the
    // sphere's and the gold box's shadows.
    let mut soft = scene.clone();
    soft.camera.eye = Vec3::new(5.5, 2.2, 4.5);
    soft.camera.target = Vec3::new(3.0, 0.0, 0.0);
    for l in &mut soft.point_lights {
        if l.shadows.is_some() {
            l.radius = 0.5;
            l.shadows = l.shadows.map(LightShadows::soft);
        }
    }
    for l in &mut soft.spot_lights {
        if l.shadows.is_some() {
            l.radius = 0.5;
            l.shadows = l.shadows.map(LightShadows::soft);
        }
    }
    [
        Scenario {
            name: "point_spot",
            capability: "point + spot lights, cube + spot shadows (Gaussian)",
            feature: Feature::PointSpot,
            width: 1280,
            height: 720,
            scene,
            objects: meshes.clone(),
            assets: Default::default(),
        },
        Scenario {
            name: "point_spot_hardware",
            capability: "point + spot lights, cube + spot shadows (2×2 PCF)",
            feature: Feature::PointSpot,
            width: 1280,
            height: 720,
            scene: hardware,
            objects: meshes.clone(),
            assets: Default::default(),
        },
        Scenario {
            name: "point_spot_soft",
            capability: "point + spot lights, soft shadows (PCSS)",
            feature: Feature::PointSpot,
            width: 1280,
            height: 720,
            scene: soft,
            objects: meshes,
            assets: Default::default(),
        },
    ]
}

/// A long receding double row of pillars towards a low sun, under each `FogFalloff`, once
/// without and once with sun inscattering (whose glow the pillars' shadows break up).
pub fn fog_modes() -> Vec<Scenario> {
    let stone = Material {
        base_color: rgb(0.62, 0.58, 0.52),
        perceptual_roughness: 0.8,
        ..Material::default()
    };
    let mut meshes = vec![MeshInstance::new(
        Shape::Plane(Vec2::new(60.0, 300.0)),
        Vec3::new(0.0, 0.0, -120.0),
        Material {
            base_color: rgb(0.24, 0.26, 0.20),
            perceptual_roughness: 0.9,
            ..Material::default()
        },
    )];
    for i in 0..30 {
        for x in [-3.5, 3.5] {
            meshes.push(MeshInstance::new(
                Shape::Cuboid(Vec3::new(0.8, 5.0, 0.8)),
                Vec3::new(x, 2.5, -6.0 * i as f32),
                stone,
            ));
        }
    }
    let (elevation, azimuth) = (10f32.to_radians(), 12f32.to_radians());
    let haze = Vec4::new(0.40, 0.48, 0.58, 1.0);
    let base = Scene {
        camera: Camera {
            eye: Vec3::new(0.0, 2.5, 8.0),
            target: Vec3::new(0.0, 2.0, -30.0),
            up: Vec3::Y,
            fov_y: 45f32.to_radians(),
            near: 0.1,
            ev100: 10.5,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::TonyMcMapface,
        },
        clear_color: haze.truncate(),
        // Travelling towards the camera, so the glow sits behind the pillars.
        sun: Some(Sun {
            direction: Vec3::new(
                -elevation.cos() * azimuth.sin(),
                -elevation.sin(),
                elevation.cos() * azimuth.cos(),
            ),
            color: rgb(1.0, 0.92, 0.80),
            illuminance: 10_000.0,
            shadows: Some(SunShadows::default()),
        }),
        ambient: Ambient {
            color: rgb(0.75, 0.85, 1.0),
            brightness: 1500.0,
        },
        point_lights: Vec::new(),
        spot_lights: Vec::new(),
        shadow_maps: ShadowMapSizes::default(),
        environment: None,
        fog: None,
        overlay: Vec::new(),
        time: 0.0,
        moon: None,
        sky: None,
    };
    let falloffs = [
        (
            "fog_linear",
            FogFalloff::Linear {
                start: 5.0,
                end: 90.0,
            },
        ),
        ("fog_exponential", FogFalloff::from_visibility(120.0)),
        (
            "fog_exponential_squared",
            FogFalloff::from_visibility_squared(100.0),
        ),
        (
            "fog_atmospheric",
            FogFalloff::from_visibility_colors(
                150.0,
                Vec4::new(0.35, 0.5, 0.66, 1.0),
                Vec4::new(0.8, 0.844, 1.0, 1.0),
            ),
        ),
    ];
    let names_sun = [
        "fog_linear_sun",
        "fog_exponential_sun",
        "fog_exponential_squared_sun",
        "fog_atmospheric_sun",
    ];
    let mut out = Vec::new();
    for ((name, falloff), name_sun) in falloffs.into_iter().zip(names_sun) {
        let fog = Fog {
            color: haze,
            falloff,
            ..Fog::default()
        };
        let mut scene = base.clone();
        scene.fog = Some(fog);
        out.push(Scenario {
            name,
            capability: "distance fog",
            feature: Feature::Fog,
            width: 1280,
            height: 720,
            scene: scene.clone(),
            objects: meshes.clone(),
            assets: Default::default(),
        });
        scene.fog = Some(Fog {
            directional_light_color: Vec4::new(1.0, 0.85, 0.6, 0.5),
            directional_light_exponent: 20.0,
            ..fog
        });
        out.push(Scenario {
            name: name_sun,
            capability: "distance fog + sun inscattering",
            feature: Feature::Fog,
            width: 1280,
            height: 720,
            scene,
            objects: meshes.clone(),
            assets: Default::default(),
        });
    }
    out
}

/// Poly Haven's CC0 "Tiergarten" HDRI (overcast park), prefiltered by `bake_ibl` (see
/// `assets/ibl/README.md`).
fn tiergarten(intensity: f32) -> EnvironmentMap {
    let cube = |bytes: &[u8]| Arc::new(Cubemap::from_ktx2(bytes).expect("committed cube map"));
    EnvironmentMap {
        diffuse: cube(include_bytes!("../../assets/ibl/tiergarten_diffuse.ktx2")),
        specular: cube(include_bytes!("../../assets/ibl/tiergarten_specular.ktx2")),
        intensity,
    }
}

/// Two rows of UV spheres sweeping perceptual roughness 0 → 1, dielectric in front and metallic
/// behind, on a ground plane under the Tiergarten environment map: once with image-based light
/// only, once with a shadowing sun as well.
pub fn ibl_materials() -> [Scenario; 2] {
    let mut meshes = vec![MeshInstance::new(
        Shape::Plane(Vec2::splat(14.0)),
        Vec3::ZERO,
        Material {
            base_color: rgb(0.30, 0.30, 0.28),
            perceptual_roughness: 0.9,
            ..Material::default()
        },
    )];
    let roughness = [0.0, 0.15, 0.3, 0.45, 0.6, 0.8, 1.0];
    for (row, (metallic, base_color)) in [(0.0, rgb(0.75, 0.15, 0.12)), (1.0, rgb(1.0, 0.71, 0.29))]
        .into_iter()
        .enumerate()
    {
        for (i, &perceptual_roughness) in roughness.iter().enumerate() {
            meshes.push(MeshInstance::new(
                Shape::Sphere {
                    radius: 0.4,
                    sectors: 64,
                    stacks: 32,
                },
                Vec3::new(i as f32 - 3.0, 0.4, -1.1 * row as f32),
                Material {
                    base_color,
                    metallic,
                    perceptual_roughness,
                    ..Material::default()
                },
            ));
        }
    }
    let scene = Scene {
        camera: Camera {
            eye: Vec3::new(0.0, 2.2, 5.5),
            target: Vec3::new(0.0, 0.3, -0.6),
            up: Vec3::Y,
            fov_y: 45f32.to_radians(),
            near: 0.1,
            ev100: 10.8,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::TonyMcMapface,
        },
        clear_color: rgb(0.45, 0.50, 0.55),
        sun: None,
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 0.0,
        },
        point_lights: Vec::new(),
        spot_lights: Vec::new(),
        shadow_maps: ShadowMapSizes::default(),
        environment: Some(tiergarten(IBL_INTENSITY)),
        fog: None,
        overlay: Vec::new(),
        time: 0.0,
        moon: None,
        sky: None,
    };
    let mut sunlit = scene.clone();
    sunlit.sun = Some(Sun {
        direction: Vec3::new(0.6, -1.0, -0.5).normalize(),
        color: rgb(1.0, 0.95, 0.88),
        illuminance: 10_000.0,
        shadows: Some(SunShadows::single_cascade(20.0)),
    });
    sunlit.camera.ev100 = 11.5;
    [
        Scenario {
            name: "ibl_materials",
            capability: "environment map (IBL)",
            feature: Feature::Ibl,
            width: 1280,
            height: 720,
            scene,
            objects: meshes.clone(),
            assets: Default::default(),
        },
        Scenario {
            name: "ibl_materials_sun",
            capability: "IBL + sun + shadow",
            feature: Feature::Ibl,
            width: 1280,
            height: 720,
            scene: sunlit,
            objects: meshes,
            assets: Default::default(),
        },
    ]
}

/// cd/m² scale of the Tiergarten maps.
const IBL_INTENSITY: f32 = 2000.0;

/// The `sun_shadows` scene at a noon exposure (EV100 10.5, bright highlights on the gold box)
/// and three stops dimmer (EV100 13.5, dusk-like shadows near black), each with Tony McMapface and
/// AgX: the shoulder and the toe of both LUT operators.
/// The viewport's HDR bloom per scenario (`Viewport::set_bloom`, a Bevy `Bloom` component on the
/// camera): only the `bloom` scenarios have one.
pub fn bloom_settings(name: &str) -> Option<Bloom> {
    match name {
        "bloom_natural" => Some(Bloom::NATURAL),
        "bloom_emissive" => Some(Bloom::EMISSIVE),
        _ => None,
    }
}

/// `bloom_natural` and `bloom_emissive` (#233): a dusk courtyard with a torch (a flame over a
/// post, with its point light), a blue spell orb with its light, glowing runes on the wall and a
/// pale stone block in the low sun, under Bevy's `Bloom::NATURAL` and the restrained
/// `Bloom::EMISSIVE` (threshold 1, additive). At the frame's exposure the flame and the orb are
/// far above 1, the runes a little, and the sunlit block below it, so only the emissive parts
/// glow under the threshold.
pub fn bloom() -> [Scenario; 2] {
    let stone = |base_color, perceptual_roughness| Material {
        base_color,
        perceptual_roughness,
        ..Material::default()
    };
    let glow = |emissive| Material {
        base_color: Vec3::ZERO,
        emissive,
        ..Material::default()
    };
    let sphere = |radius| Shape::Sphere {
        radius,
        sectors: 32,
        stacks: 16,
    };
    let objects = || {
        let mut objects = vec![
            MeshInstance::new(
                Shape::Plane(Vec2::splat(20.0)),
                Vec3::ZERO,
                stone(rgb(0.12, 0.11, 0.10), 0.9),
            ),
            MeshInstance::new(
                Shape::Cuboid(Vec3::new(10.0, 4.0, 0.4)),
                Vec3::new(0.0, 2.0, -3.0),
                stone(rgb(0.25, 0.23, 0.21), 0.85),
            ),
            // The torch: a wooden post and its flame.
            MeshInstance::new(
                Shape::Cuboid(Vec3::new(0.12, 1.6, 0.12)),
                Vec3::new(-2.2, 0.8, 0.0),
                stone(rgb(0.20, 0.12, 0.06), 0.8),
            ),
            MeshInstance::new(
                sphere(0.16),
                Vec3::new(-2.2, 1.75, 0.0),
                glow(rgb(2400.0, 1100.0, 300.0)),
            ),
            // The spell orb.
            MeshInstance::new(
                sphere(0.25),
                Vec3::new(1.8, 1.3, 0.6),
                glow(rgb(300.0, 900.0, 3000.0)),
            ),
            // The block in the low sun.
            MeshInstance::new(
                Shape::Cuboid(Vec3::ONE),
                Vec3::new(0.2, 0.5, 1.0),
                stone(rgb(0.80, 0.78, 0.74), 0.7),
            )
            .rotated(Quat::from_rotation_y(25f32.to_radians())),
        ];
        // Runes on the wall.
        objects.extend((0..3).map(|i| {
            MeshInstance::new(
                Shape::Cuboid(Vec3::new(0.5, 0.08, 0.02)),
                Vec3::new(-0.6 + 0.6 * i as f32, 2.6 - 0.25 * i as f32, -2.79),
                glow(rgb(60.0, 500.0, 400.0)),
            )
        }));
        objects
    };
    let scene = Scene {
        camera: Camera {
            eye: Vec3::new(0.0, 2.2, 7.5),
            target: Vec3::new(0.0, 1.1, 0.0),
            up: Vec3::Y,
            fov_y: 45f32.to_radians(),
            near: 0.1,
            ev100: 7.0,
            shadow_filter: ShadowFilter::Hardware2x2,
            tonemapping: Tonemapping::TonyMcMapface,
        },
        clear_color: rgb(0.02, 0.03, 0.06),
        sun: Some(Sun {
            direction: Vec3::new(-0.6, -0.35, -0.5).normalize(),
            color: rgb(1.0, 0.7, 0.45),
            illuminance: 600.0,
            shadows: Some(SunShadows::single_cascade(20.0)),
        }),
        moon: None,
        sky: None,
        ambient: Ambient {
            color: rgb(0.6, 0.7, 1.0),
            brightness: 40.0,
        },
        point_lights: vec![
            PointLight {
                position: Vec3::new(-2.2, 1.75, 0.0),
                color: rgb(1.0, 0.55, 0.2),
                intensity: 2000.0,
                range: 8.0,
                radius: 0.16,
                shadows: None,
            },
            PointLight {
                position: Vec3::new(1.8, 1.3, 0.6),
                color: rgb(0.3, 0.55, 1.0),
                intensity: 1500.0,
                range: 8.0,
                radius: 0.25,
                shadows: None,
            },
        ],
        spot_lights: Vec::new(),
        shadow_maps: ShadowMapSizes::default(),
        environment: None,
        fog: None,
        overlay: Vec::new(),
        time: 0.0,
    };
    ["bloom_natural", "bloom_emissive"].map(|name| Scenario {
        name,
        capability: "HDR bloom",
        feature: Feature::Tonemap,
        width: 1280,
        height: 720,
        objects: objects(),
        assets: Default::default(),
        scene: scene.clone(),
    })
}

/// D3's FLIP gate of a lighting scenario against Bevy: mean and 99th percentile at most. Every
/// scenario has D3's 0.005 / 0.05 but the `ssao` ones, loosened when they were added (#232) to
/// 0.02 / 0.08: Bevy runs its ambient occlusion only without MSAA, so its silhouettes are
/// aliased against render-engine's 4× MSAA ones (the same scene without ambient occlusion on
/// either side, Bevy still without MSAA, scores 0.0017 / 0.0551 on the RTX 3060 Ti), and where
/// the depth chain is R32Float (the browser; no R16Float storage there) its fixed noise falls
/// ±1 level differently from Bevy's R16Float (0.0138 / 0.0625 natively on that path; 0.0056 /
/// 0.0520 on the R16Float one, with the pixels off the silhouettes within 0.11 levels on
/// average). Without ambient occlusion render-engine scores 0.12 / 0.31 against Bevy's.
pub fn flip_limits(name: &str) -> (f32, f32) {
    if ssao_settings(name).is_some() {
        (0.02, 0.08)
    } else {
        (0.005, 0.05)
    }
}

/// The viewport's screen-space ambient occlusion per scenario (`Viewport::set_ambient_occlusion`,
/// Bevy's `ScreenSpaceAmbientOcclusion` on a camera without MSAA): only the `ssao` scenarios
/// have one.
pub fn ssao_settings(name: &str) -> Option<AmbientOcclusion> {
    match name {
        "ssao_courtyard" => Some(AmbientOcclusion::DEFAULT),
        "ssao_courtyard_low" => Some(AmbientOcclusion {
            quality: AmbientOcclusionQuality::Low,
            ..AmbientOcclusion::DEFAULT
        }),
        _ => None,
    }
}

/// `foliage_translucency` (#274): leaf cards (double-sided quads) in a hedge, a low sun behind
/// them towards the camera, against Bevy's diffuse transmission (`diffuse_transmission` 0.4,
/// `thickness` 5 mm) with `TransmittedShadowReceiver`: the lit backs glow, the cards a stone
/// wall shades stay dark through their transmission too, and a point light at the side lights
/// some through. A plain hedge row without transmission beside it for comparison.
pub fn foliage_translucency() -> Scenario {
    use render_engine::material::Translucency;
    let mut assets = Assets::default();
    let mut card = render_engine::mesh::MeshData::shape(Shape::Plane(Vec2::splat(0.5)));
    // Upright, facing +z.
    for p in &mut card.positions {
        *p = Vec3::new(p.x, -p.z, 0.0);
    }
    card.normals.fill(Vec3::Z);
    assets.meshes.push(card);
    let leaf = |translucency| Material {
        base_color: rgb(0.20, 0.42, 0.08),
        perceptual_roughness: 0.6,
        double_sided: true,
        translucency,
        ..Material::default()
    };
    let mut objects = vec![
        MeshInstance::new(
            Shape::Plane(Vec2::splat(14.0)),
            Vec3::ZERO,
            Material {
                base_color: rgb(0.24, 0.20, 0.14),
                perceptual_roughness: 0.95,
                ..Material::default()
            },
        ),
        // The wall that shades the right of the hedge.
        MeshInstance::new(
            Shape::Cuboid(Vec3::new(1.6, 2.4, 0.3)),
            Vec3::new(1.4, 1.2, -2.6),
            Material {
                base_color: rgb(0.45, 0.43, 0.40),
                perceptual_roughness: 0.9,
                ..Material::default()
            },
        ),
    ];
    for i in 0..60u32 {
        let (col, row) = ((i % 12) as f32, (i / 12) as f32);
        let translucent = col >= 3.0;
        objects.push(MeshInstance {
            geometry: Geometry::Mesh(0),
            translation: Vec3::new(
                (col - 5.5) * 0.42,
                0.35 + row * 0.33 + 0.05 * ((i * 7 % 5) as f32),
                -0.6 - 0.12 * ((i * 3 % 4) as f32),
            ),
            rotation: Quat::from_rotation_y(((i * 37 % 50) as f32 - 25.0).to_radians())
                * Quat::from_rotation_x(((i * 11 % 30) as f32 - 15.0).to_radians()),
            scale: Vec3::ONE,
            material: leaf(translucent.then_some(Translucency::default())),
            skin: None,
        });
    }
    Scenario {
        name: "foliage_translucency",
        capability: "diffuse transmission through backlit leaves (#274)",
        feature: Feature::Foliage,
        width: 1280,
        height: 720,
        scene: Scene {
            camera: Camera {
                eye: Vec3::new(0.0, 1.2, 3.2),
                target: Vec3::new(0.0, 1.0, -0.6),
                up: Vec3::Y,
                fov_y: 50f32.to_radians(),
                near: 0.1,
                ev100: 11.5,
                shadow_filter: ShadowFilter::Gaussian,
                tonemapping: Tonemapping::TonyMcMapface,
            },
            // `foliage_cards`' sky: (0.55, 0.62, 0.72) at EV 11 tone-mapped onto an 8-bit
            // rounding edge that Firefox's WebGPU on lavapipe rounded one step the other way
            // across the whole sky (browser gate FLIP 0.0156 where every surface matched).
            clear_color: rgb(0.45, 0.55, 0.70),
            // Low, behind the hedge, shining towards the camera.
            sun: Some(Sun {
                direction: Vec3::new(-0.15, -0.3, 1.0).normalize(),
                color: rgb(1.0, 0.82, 0.6),
                illuminance: 25_000.0,
                shadows: Some(SunShadows::single_cascade(10.0)),
            }),
            ambient: Ambient {
                color: rgb(0.7, 0.8, 1.0),
                brightness: 600.0,
            },
            point_lights: vec![PointLight {
                position: Vec3::new(-2.6, 1.0, -1.4),
                color: rgb(1.0, 0.6, 0.3),
                intensity: 40_000.0,
                range: 6.0,
                radius: 0.0,
                shadows: None,
            }],
            spot_lights: Vec::new(),
            shadow_maps: ShadowMapSizes::default(),
            environment: None,
            fog: None,
            overlay: Vec::new(),
            time: 0.0,
            moon: None,
            sky: None,
        },
        objects,
        assets,
    }
}

/// `decal_road` (#598): a blended road, a puddle on it and an opaque track lying exactly on the
/// ground, whose metre-wide triangles they share no edge with, drawn over it by a depth bias, with
/// a crate standing on the road. Bevy's `depth_bias` is the constant alone, which takes a larger
/// one than `DepthBias::DECAL`'s to hold on a GPU without the slope term.
pub fn decal_road() -> Scenario {
    use render_engine::material::DepthBias;
    let bias = DepthBias {
        constant: 512,
        slope_scale: 0.0,
    };
    let mut assets = Assets::default();
    let mut ground = render_engine::mesh::MeshData::default();
    for (i, k) in (0..=24u32).flat_map(|k| (0..=24).map(move |i| (i, k))) {
        ground
            .positions
            .push(Vec3::new(i as f32 - 12.0, 0.0, k as f32 - 12.0));
        ground.normals.push(Vec3::Y);
        ground.uvs.push(Vec2::new(i as f32, k as f32));
        if i < 24 && k < 24 {
            let at = k * 25 + i;
            ground
                .indices
                .extend([0, 25, 26, 0, 26, 1].map(|corner| at + corner));
        }
    }
    assets.meshes.push(ground);
    // Strips across x at y = 0, bending in z, in slices as a road's ribbon is cut.
    let mut strip = |half_width: f32, bend: f32, from: f32, to: f32| {
        let mut m = render_engine::mesh::MeshData::default();
        for i in 0..=24u32 {
            let x = from + (to - from) * i as f32 / 24.0;
            let z = bend * (x * 0.31).sin();
            for side in [-1.0, 1.0] {
                m.positions.push(Vec3::new(x, 0.0, z - side * half_width));
                m.normals.push(Vec3::Y);
                m.uvs.push(Vec2::new(x, side));
            }
            if i < 24 {
                m.indices.extend([0, 2, 3, 0, 3, 1].map(|k| 2 * i + k));
            }
        }
        assets.meshes.push(m);
        Geometry::Mesh(assets.meshes.len() - 1)
    };
    let road = strip(1.3, 1.1, -11.5, 11.5);
    let puddle = strip(0.35, 0.4, -1.1, 0.9);
    let track = strip(0.4, -0.6, -11.5, 11.5);
    let decal = |geometry, translation, yaw: f32, material| MeshInstance {
        geometry,
        translation,
        rotation: Quat::from_rotation_y(yaw.to_radians()),
        scale: Vec3::ONE,
        material: Material {
            depth_bias: bias,
            ..material
        },
        skin: None,
    };
    let objects = vec![
        MeshInstance {
            geometry: Geometry::Mesh(0),
            translation: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
            material: Material {
                base_color: rgb(0.16, 0.26, 0.09),
                perceptual_roughness: 0.95,
                ..Material::default()
            },
            skin: None,
        },
        decal(
            track,
            Vec3::new(-2.5, 0.0, -1.0),
            68.0,
            Material {
                base_color: rgb(0.30, 0.22, 0.13),
                perceptual_roughness: 0.9,
                ..Material::default()
            },
        ),
        decal(
            road,
            Vec3::ZERO,
            12.0,
            Material {
                base_color: rgb(0.42, 0.37, 0.30),
                alpha: 0.9,
                perceptual_roughness: 0.85,
                alpha_mode: AlphaMode::Blend,
                ..Material::default()
            },
        ),
        // Nearer to the camera than the road's origin, so drawn after it.
        decal(
            puddle,
            Vec3::new(1.4, 0.0, 0.9),
            20.0,
            Material {
                base_color: rgb(0.05, 0.05, 0.05),
                alpha: 0.6,
                perceptual_roughness: 0.15,
                alpha_mode: AlphaMode::Blend,
                ..Material::default()
            },
        ),
        MeshInstance::new(
            Shape::Cuboid(Vec3::splat(0.9)),
            Vec3::new(-1.6, 0.45, 0.3),
            Material {
                base_color: rgb(0.50, 0.33, 0.17),
                perceptual_roughness: 0.8,
                ..Material::default()
            },
        ),
    ];
    Scenario {
        name: "decal_road",
        capability: "depth bias of decals lying on the ground (#598)",
        feature: Feature::TexturedProps,
        width: 1280,
        height: 720,
        scene: Scene {
            camera: Camera {
                eye: Vec3::new(1.5, 1.7, 7.5),
                target: Vec3::new(-0.3, 0.2, 0.0),
                up: Vec3::Y,
                fov_y: 50f32.to_radians(),
                near: 0.1,
                ev100: 13.0,
                shadow_filter: ShadowFilter::Gaussian,
                tonemapping: Tonemapping::TonyMcMapface,
            },
            clear_color: rgb(0.45, 0.55, 0.70),
            sun: Some(Sun {
                direction: Vec3::new(-0.5, -1.0, -0.35).normalize(),
                color: rgb(1.0, 0.95, 0.85),
                illuminance: 60_000.0,
                shadows: Some(SunShadows::single_cascade(20.0)),
            }),
            ambient: Ambient {
                color: rgb(0.7, 0.8, 1.0),
                brightness: 2_000.0,
            },
            point_lights: Vec::new(),
            spot_lights: Vec::new(),
            shadow_maps: ShadowMapSizes::default(),
            environment: None,
            fog: None,
            overlay: Vec::new(),
            time: 0.0,
            moon: None,
            sky: None,
        },
        objects,
        assets,
    }
}

/// `foliage_cards_keep` and `foliage_cards_flip` (#278): grass tufts of three crossed,
/// double-sided blade cards whose authored normals all point up (as asset kits author grass so
/// it shades like the ground), backlit by a low sun. Kept back faces shade like the fronts
/// (Bevy: `double_sided: false`, `cull_mode: None`); flipped ones, Bevy's `double_sided`, turn
/// the up normal down and render the camera-facing halves dark.
pub fn foliage_cards() -> [Scenario; 2] {
    use render_engine::material::BackFaceNormals;
    let mut blade = render_engine::mesh::MeshData::default();
    for k in 0..3 {
        let (s, c) = (k as f32 * 60f32.to_radians()).sin_cos();
        let side = Vec3::new(c, 0.0, s);
        let base = blade.positions.len() as u32;
        for (x, y) in [(-0.14, 0.0), (0.14, 0.0), (0.03, 0.85), (-0.03, 0.85)] {
            blade.positions.push(side * x + Vec3::Y * y);
            blade.normals.push(Vec3::Y);
            blade.uvs.push(Vec2::new(x + 0.5, 1.0 - y));
        }
        blade.indices.extend([0, 1, 2, 0, 2, 3].map(|i| base + i));
    }
    let mut assets = Assets::default();
    assets.meshes.push(blade);
    let mut objects = vec![MeshInstance::new(
        Shape::Plane(Vec2::splat(20.0)),
        Vec3::ZERO,
        Material {
            base_color: rgb(0.20, 0.16, 0.10),
            perceptual_roughness: 0.9,
            ..Material::default()
        },
    )];
    let grass = |back_face_normals| Material {
        base_color: rgb(0.16, 0.36, 0.07),
        perceptual_roughness: 0.75,
        double_sided: true,
        back_face_normals,
        ..Material::default()
    };
    let tufts = |back_face_normals| {
        (0..45).map(move |i| {
            let (col, row) = ((i % 9) as f32, (i / 9) as f32);
            let jitter = ((i * 37 % 11) as f32 / 11.0 - 0.5) * 0.3;
            MeshInstance {
                geometry: Geometry::Mesh(0),
                translation: Vec3::new((col - 4.0) * 0.55 + jitter, 0.0, (row - 2.5) * 0.6),
                rotation: Quat::from_rotation_y((i * 47 % 360) as f32 * 1f32.to_radians()),
                scale: Vec3::splat(0.8 + 0.4 * ((i * 13 % 7) as f32 / 7.0)),
                material: grass(back_face_normals),
                skin: None,
            }
        })
    };
    let scene = Scene {
        camera: Camera {
            eye: Vec3::new(0.4, 1.3, 4.2),
            target: Vec3::new(0.0, 0.35, 0.0),
            up: Vec3::Y,
            fov_y: 45f32.to_radians(),
            near: 0.1,
            ev100: 11.5,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::TonyMcMapface,
        },
        clear_color: rgb(0.45, 0.55, 0.70),
        // Low, from behind the tufts towards the camera.
        sun: Some(Sun {
            direction: Vec3::new(0.3, -0.35, 1.0).normalize(),
            color: rgb(1.0, 0.85, 0.65),
            illuminance: 20_000.0,
            shadows: Some(SunShadows::single_cascade(12.0)),
        }),
        ambient: Ambient {
            color: rgb(0.75, 0.85, 1.0),
            brightness: 800.0,
        },
        point_lights: Vec::new(),
        spot_lights: Vec::new(),
        shadow_maps: ShadowMapSizes::default(),
        environment: None,
        fog: None,
        overlay: Vec::new(),
        time: 0.0,
        moon: None,
        sky: None,
    };
    let keep = {
        objects.extend(tufts(BackFaceNormals::Keep));
        Scenario {
            name: "foliage_cards_keep",
            capability: "double-sided foliage cards keeping their authored normals (#278)",
            feature: Feature::Foliage,
            width: 1280,
            height: 720,
            scene: scene.clone(),
            objects: objects.clone(),
            assets,
        }
    };
    let mut assets = Assets::default();
    assets.meshes.push(keep.assets.meshes[0].clone());
    objects.truncate(1);
    objects.extend(tufts(BackFaceNormals::Flip));
    let flip = Scenario {
        name: "foliage_cards_flip",
        capability: "double-sided foliage cards with flipped back-face normals (Bevy's default)",
        feature: Feature::Foliage,
        width: 1280,
        height: 720,
        scene,
        objects,
        assets,
    };
    [keep, flip]
}

/// `alpha_to_coverage_grass` (#276): grass cards cut from a soft-edged alpha texture (blades
/// drawn in code, alpha falling off over a few texels) with `AlphaMode::AlphaToCoverage` under
/// the main pass's 4× MSAA, against Bevy's `AlphaToCoverage`; a low sun from the side, the cards
/// casting their 0.05 cut-out into a single cascade, so the edges, their coverage and the
/// shadows all show.
pub fn alpha_to_coverage_grass() -> Scenario {
    let mut assets = Assets::default();
    // 128² texels: seven blades from the bottom edge, each a tapering band of soft alpha.
    let size = 128u32;
    let mut rgba = Vec::with_capacity((size * size * 4) as usize);
    for y in 0..size {
        for x in 0..size {
            let (u, v) = (
                (x as f32 + 0.5) / size as f32,
                (y as f32 + 0.5) / size as f32,
            );
            let up = 1.0 - v;
            let mut alpha = 0.0f32;
            for b in 0..7 {
                let base = (b as f32 + 0.5) / 7.0;
                let lean = (b as f32 - 3.0) * 0.04;
                let height = 0.65 + 0.3 * ((b * 5 % 7) as f32 / 7.0);
                let centre = base + lean * up * up;
                let width = 0.045 * (1.0 - up / height).max(0.0);
                let d = (u - centre).abs();
                let a = ((width - d) * size as f32 / 2.5 + 0.5).clamp(0.0, 1.0);
                alpha = alpha.max(if up < height { a } else { 0.0 });
            }
            let shade = 0.55 + 0.45 * up;
            rgba.extend([
                (60.0 * shade) as u8,
                (130.0 * shade) as u8,
                (35.0 * shade) as u8,
                (alpha * 255.0).round() as u8,
            ]);
        }
    }
    let sampler = Sampler {
        address_mode_u: render_engine::wgpu::AddressMode::ClampToEdge,
        address_mode_v: render_engine::wgpu::AddressMode::ClampToEdge,
        ..Sampler::default()
    };
    let blades = assets.add_rgba(size, size, rgba, true, sampler);
    let mut card = render_engine::mesh::MeshData::shape(Shape::Plane(Vec2::splat(1.0)));
    // Stand the plane up, facing +z, its bottom edge on the ground; v runs down from its top.
    card.uvs = card
        .positions
        .iter()
        .map(|p| Vec2::new(p.x + 0.5, p.z + 0.5))
        .collect();
    for p in &mut card.positions {
        *p = Vec3::new(p.x, 0.5 - p.z, 0.0);
    }
    card.normals.fill(Vec3::Z);
    assets.meshes.push(card);
    let grass = Material {
        base_color: Vec3::ONE,
        perceptual_roughness: 0.8,
        base_color_texture: Some(blades),
        alpha_mode: AlphaMode::AlphaToCoverage,
        ..Material::default()
    };
    let mut objects = vec![MeshInstance::new(
        Shape::Plane(Vec2::splat(12.0)),
        Vec3::ZERO,
        Material {
            base_color: rgb(0.22, 0.18, 0.12),
            perceptual_roughness: 0.95,
            ..Material::default()
        },
    )];
    for i in 0..24u32 {
        let (col, row) = ((i % 6) as f32, (i / 6) as f32);
        objects.push(MeshInstance {
            geometry: Geometry::Mesh(0),
            translation: Vec3::new((col - 2.5) * 0.7 + (row % 2.0) * 0.3, 0.0, -row * 0.8),
            rotation: Quat::from_rotation_y(((i * 37 % 61) as f32 - 30.0).to_radians()),
            scale: Vec3::splat(0.8 + 0.05 * (i % 5) as f32),
            material: grass,
            skin: None,
        });
    }
    Scenario {
        name: "alpha_to_coverage_grass",
        capability: "alpha-to-coverage grass cards under 4× MSAA (#276)",
        feature: Feature::TexturedProps,
        width: 1280,
        height: 720,
        scene: Scene {
            camera: Camera {
                eye: Vec3::new(0.3, 1.1, 3.0),
                target: Vec3::new(0.0, 0.4, -1.0),
                up: Vec3::Y,
                fov_y: 45f32.to_radians(),
                near: 0.1,
                ev100: 11.5,
                shadow_filter: ShadowFilter::Gaussian,
                tonemapping: Tonemapping::TonyMcMapface,
            },
            clear_color: rgb(0.50, 0.60, 0.72),
            sun: Some(Sun {
                direction: Vec3::new(-0.8, -0.45, -0.4).normalize(),
                color: rgb(1.0, 0.9, 0.75),
                illuminance: 20_000.0,
                shadows: Some(SunShadows::single_cascade(10.0)),
            }),
            ambient: Ambient {
                color: rgb(0.75, 0.85, 1.0),
                brightness: 1_000.0,
            },
            point_lights: Vec::new(),
            spot_lights: Vec::new(),
            shadow_maps: ShadowMapSizes::default(),
            environment: None,
            fog: None,
            overlay: Vec::new(),
            time: 0.0,
            moon: None,
            sky: None,
        },
        objects,
        assets,
    }
}

/// `ssao_courtyard` and `ssao_courtyard_low` (#232): a stone corner under the Tiergarten
/// environment map and a low sun, the kind of place where contact shading matters: three steps
/// against the back wall, a crate in the corner and one on the floor, a ball resting on the
/// floor and a slab leaning against the side wall, with Bevy's default ambient occlusion (High)
/// and its cheapest (Low). Bevy runs it without MSAA, render-engine under its 4× MSAA main pass.
pub fn ssao() -> [Scenario; 2] {
    let stone = |base_color, perceptual_roughness| Material {
        base_color,
        perceptual_roughness,
        ..Material::default()
    };
    let wall = stone(rgb(0.45, 0.42, 0.38), 0.85);
    let objects = || {
        let mut objects = vec![
            MeshInstance::new(
                Shape::Plane(Vec2::splat(16.0)),
                Vec3::ZERO,
                stone(rgb(0.35, 0.33, 0.30), 0.9),
            ),
            // The back wall and the side wall: the corner.
            MeshInstance::new(
                Shape::Cuboid(Vec3::new(8.0, 3.0, 0.4)),
                Vec3::new(0.0, 1.5, -2.2),
                wall,
            ),
            MeshInstance::new(
                Shape::Cuboid(Vec3::new(0.4, 3.0, 5.0)),
                Vec3::new(-2.6, 1.5, 0.1),
                wall,
            ),
            // A crate in the corner and one on the open floor, turned.
            MeshInstance::new(
                Shape::Cuboid(Vec3::splat(0.8)),
                Vec3::new(-1.95, 0.4, -1.55),
                stone(rgb(0.50, 0.36, 0.22), 0.8),
            ),
            MeshInstance::new(
                Shape::Cuboid(Vec3::new(0.7, 0.5, 0.7)),
                Vec3::new(-0.4, 0.25, 0.9),
                stone(rgb(0.50, 0.36, 0.22), 0.8),
            )
            .rotated(Quat::from_rotation_y(30f32.to_radians())),
            // A ball resting on the floor.
            MeshInstance::new(
                Shape::Sphere {
                    radius: 0.35,
                    sectors: 48,
                    stacks: 24,
                },
                Vec3::new(1.1, 0.35, 0.8),
                stone(rgb(0.62, 0.60, 0.56), 0.6),
            ),
            // A slab leaning against the side wall.
            MeshInstance::new(
                Shape::Cuboid(Vec3::new(0.12, 1.6, 0.9)),
                Vec3::new(-2.2, 0.75, 0.9),
                stone(rgb(0.40, 0.40, 0.42), 0.9),
            )
            .rotated(Quat::from_rotation_z(-12f32.to_radians())),
        ];
        // Three steps against the back wall.
        objects.extend((0..3).map(|i| {
            let h = 0.2 * (i + 1) as f32;
            MeshInstance::new(
                Shape::Cuboid(Vec3::new(1.6, h, 0.4)),
                Vec3::new(1.4, h * 0.5, -1.8 + 0.4 * (2 - i) as f32),
                wall,
            )
        }));
        objects
    };
    let scene = Scene {
        camera: Camera {
            eye: Vec3::new(1.2, 2.4, 4.6),
            target: Vec3::new(-0.3, 0.5, -0.8),
            up: Vec3::Y,
            fov_y: 45f32.to_radians(),
            near: 0.1,
            ev100: 11.5,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::TonyMcMapface,
        },
        clear_color: rgb(0.45, 0.50, 0.55),
        // From behind the back wall's right end, so the corner lies in its shadow and only the
        // environment lights it.
        sun: Some(Sun {
            direction: Vec3::new(-0.45, -0.55, 0.7).normalize(),
            color: rgb(1.0, 0.92, 0.82),
            illuminance: 10_000.0,
            shadows: Some(SunShadows::single_cascade(20.0)),
        }),
        moon: None,
        sky: None,
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 0.0,
        },
        point_lights: Vec::new(),
        spot_lights: Vec::new(),
        shadow_maps: ShadowMapSizes::default(),
        environment: Some(tiergarten(IBL_INTENSITY)),
        fog: None,
        overlay: Vec::new(),
        time: 0.0,
    };
    ["ssao_courtyard", "ssao_courtyard_low"].map(|name| Scenario {
        name,
        capability: "screen-space ambient occlusion",
        feature: Feature::Ibl,
        width: 1280,
        height: 720,
        objects: objects(),
        assets: Default::default(),
        scene: scene.clone(),
    })
}

/// The colour grading and deband dither a scenario's camera has (#275), `None` for Bevy's
/// identity without dither.
pub fn color_grading_settings(name: &str) -> Option<(render_engine::grading::ColorGrading, bool)> {
    use render_engine::grading::{ColorGrading, ColorGradingGlobal, ColorGradingSection};
    match name {
        // An "emerald and amber" grade (mmorpg#1306): warm white balance, a touch of green tint,
        // lifted shadows, contrasty midtones, soft highlights, more saturation after tone mapping.
        "color_grading_emerald_amber" => Some((
            ColorGrading {
                global: ColorGradingGlobal {
                    exposure: 0.2,
                    temperature: 0.015,
                    tint: -0.008,
                    post_saturation: 1.15,
                    ..ColorGradingGlobal::default()
                },
                shadows: ColorGradingSection {
                    saturation: 1.1,
                    lift: 0.01,
                    gamma: 1.05,
                    ..ColorGradingSection::default()
                },
                midtones: ColorGradingSection {
                    contrast: 1.1,
                    ..ColorGradingSection::default()
                },
                highlights: ColorGradingSection {
                    saturation: 0.9,
                    gain: 1.05,
                    ..ColorGradingSection::default()
                },
            },
            true,
        )),
        // Hue rotation through HSV, the one term the grade above leaves out.
        "color_grading_hue" => Some((
            ColorGrading {
                global: ColorGradingGlobal {
                    hue: 0.35,
                    ..ColorGradingGlobal::default()
                },
                ..ColorGrading::default()
            },
            false,
        )),
        _ => None,
    }
}

/// `color_grading_emerald_amber` and `color_grading_hue` (#275): `sun_shadows`' scene graded
/// (`color_grading_settings`), the first with Bevy's deband dither.
pub fn color_grading() -> [Scenario; 2] {
    ["color_grading_emerald_amber", "color_grading_hue"].map(|name| Scenario {
        name,
        capability: "colour grading and deband dither (#275)",
        feature: Feature::Tonemap,
        ..sun_shadows()
    })
}

pub fn tonemap_range() -> [Scenario; 4] {
    [
        ("tonemap_range_noon_tony", 10.5, Tonemapping::TonyMcMapface),
        ("tonemap_range_noon_agx", 10.5, Tonemapping::AgX),
        ("tonemap_range_dim_tony", 13.5, Tonemapping::TonyMcMapface),
        ("tonemap_range_dim_agx", 13.5, Tonemapping::AgX),
    ]
    .map(|(name, ev100, tonemapping)| {
        let mut s = sun_shadows();
        s.name = name;
        s.capability = "HDR + tone mapping";
        s.feature = Feature::Tonemap;
        s.scene.camera.ev100 = ev100;
        s.scene.camera.tonemapping = tonemapping;
        s
    })
}

/// `hud_overlay` (#101): `sun_shadows` with a HUD over it (Bevy UI nodes with a
/// `BackgroundColor`): a white crosshair on the centre, a health bar (a half-transparent black
/// frame, a red fill and a translucent white highlight on top), an opaque block at the bottom
/// right and a translucent blue panel across the boxes and the sky. Pixels, linear RGBA.
pub fn hud_overlay() -> Scenario {
    let mut s = sun_shadows();
    let (w, h) = (s.width as f32, s.height as f32);
    let centre = Vec2::new(w, h) / 2.0;
    let quad = |x: f32, y: f32, width: f32, height: f32, color: Vec4| {
        OverlayQuad::new(Vec2::new(x, y), Vec2::new(width, height), color)
    };
    let white = Vec4::new(1.0, 1.0, 1.0, 0.9);
    s.scene.overlay = vec![
        OverlayQuad::centered(centre, Vec2::new(24.0, 2.0), white),
        OverlayQuad::centered(centre, Vec2::new(2.0, 24.0), white),
        quad(40.0, h - 72.0, 320.0, 32.0, Vec4::new(0.0, 0.0, 0.0, 0.55)),
        quad(
            44.0,
            h - 68.0,
            220.0,
            24.0,
            Vec4::new(0.80, 0.04, 0.03, 1.0),
        ),
        quad(44.0, h - 68.0, 220.0, 8.0, Vec4::new(1.0, 1.0, 1.0, 0.25)),
        quad(
            w - 240.0,
            h - 120.0,
            200.0,
            80.0,
            Vec4::new(0.02, 0.6, 0.15, 1.0),
        ),
        quad(
            w - 420.0,
            60.0,
            380.0,
            220.0,
            Vec4::new(0.05, 0.1, 0.6, 0.35),
        ),
    ];
    Scenario {
        name: "hud_overlay",
        capability: "screen-space overlay quads (HUD)",
        feature: Feature::Overlay,
        ..s
    }
}

/// A 32 × 16 atlas for `hud_overlay_shapes`, white with the shape in its alpha as a text or
/// icon atlas holds it: a disc in the left 16 × 16 cell (its edge anti-aliased) and a plus in the
/// right one. Bilinear and clamped.
fn overlay_atlas() -> TextureData {
    let (w, h) = (32u32, 16u32);
    let mut pixels = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let (cx, cy) = ((x % 16) as f32 + 0.5 - 8.0, y as f32 + 0.5 - 8.0);
            let alpha = if x < 16 {
                (6.5 - (cx * cx + cy * cy).sqrt()).clamp(0.0, 1.0)
            } else if cx.abs() < 2.0 && cy.abs() < 6.0 || cy.abs() < 2.0 && cx.abs() < 6.0 {
                1.0
            } else {
                0.0
            };
            pixels.extend([255, 255, 255, (alpha * 255.0).round() as u8]);
        }
    }
    TextureData {
        width: w,
        height: h,
        format: render_engine::wgpu::TextureFormat::Rgba8Unorm,
        levels: vec![pixels],
        sampler: Sampler {
            address_mode_u: render_engine::wgpu::AddressMode::ClampToEdge,
            address_mode_v: render_engine::wgpu::AddressMode::ClampToEdge,
            mag_filter: render_engine::wgpu::FilterMode::Linear,
            min_filter: render_engine::wgpu::FilterMode::Linear,
            mipmap_filter: render_engine::wgpu::MipmapFilterMode::Nearest,
            anisotropy_clamp: None,
        },
    }
}

/// `hud_overlay_shapes` (#163): `sun_shadows` with a HUD of rounded nodes and image nodes (Bevy
/// UI `Node`s with a `BorderRadius`, `ImageNode`s with a `rect` and a tint): a translucent
/// rounded panel across the boxes and the sky, a pill-shaped bar with its fill, a rounded opaque
/// chip, a rounded corner wider than half the node (clamped), the atlas's disc drawn texel for
/// texel and its plus stretched four times, both tinted, the whole atlas on a rounded node. Bevy
/// anti-aliases the rounded edges as render-engine does.
pub fn hud_overlay_shapes() -> Scenario {
    let mut s = sun_shadows();
    let (w, h) = (s.width as f32, s.height as f32);
    let at = |x: f32, y: f32, width: f32, height: f32, color: Vec4| {
        OverlayQuad::new(Vec2::new(x, y), Vec2::new(width, height), color)
    };
    let orange = Vec4::new(1.0, 0.25, 0.01, 1.0);
    s.scene.overlay = vec![
        at(
            w - 420.0,
            60.0,
            380.0,
            220.0,
            Vec4::new(0.01, 0.02, 0.05, 0.6),
        )
        .rounded(18.0),
        at(40.0, h - 64.0, 320.0, 14.0, Vec4::new(0.0, 0.0, 0.0, 0.5)).rounded(7.0),
        at(40.0, h - 64.0, 210.0, 14.0, Vec4::new(0.8, 0.8, 0.8, 1.0)).rounded(7.0),
        at(
            40.0,
            h - 110.0,
            120.0,
            36.0,
            Vec4::new(0.02, 0.03, 0.04, 0.9),
        )
        .rounded(9.0),
        at(180.0, h - 110.0, 60.0, 36.0, orange).rounded(40.0),
        // Images: the disc at 1:1, the plus stretched, the whole atlas on a rounded chip.
        at(w - 400.0, 80.0, 16.0, 16.0, Vec4::ONE),
        at(w - 370.0, 80.0, 64.0, 64.0, orange),
        at(w - 290.0, 80.0, 128.0, 64.0, Vec4::new(0.3, 0.8, 1.0, 1.0)).rounded(12.0),
    ];
    s.assets.textures.push(overlay_atlas());
    let atlas = s.assets.textures.len() - 1;
    let image = |quad: usize, uv_min: Vec2, uv_max: Vec2| OverlayImageRef {
        quad,
        texture: atlas,
        uv_min,
        uv_max,
    };
    s.assets.overlay_images = vec![
        image(5, Vec2::ZERO, Vec2::new(0.5, 1.0)),
        image(6, Vec2::new(0.5, 0.0), Vec2::ONE),
        image(7, Vec2::ZERO, Vec2::ONE),
    ];
    Scenario {
        name: "hud_overlay_shapes",
        capability: "overlay: rounded corners and images (HUD text, icons)",
        feature: Feature::Overlay,
        ..s
    }
}

fn rgb(r: f32, g: f32, b: f32) -> Vec3 {
    Vec3::new(r, g, b)
}

/// `camera_roll` (#691): `sun_shadows` seen by a camera that lies on its side and a little over.
pub fn camera_roll() -> Scenario {
    let mut s = sun_shadows();
    s.name = "camera_roll";
    s.capability = "rolled camera, sun+shadow";
    s.scene.camera.up = Vec3::new(1.0, -0.4, 0.2);
    s
}

/// Ground plane, PBR boxes (dielectric, metallic, rotated), a shadow-casting sun and ambient.
pub fn sun_shadows() -> Scenario {
    let dielectric = |base_color, perceptual_roughness| Material {
        base_color,
        perceptual_roughness,
        ..Material::default()
    };
    let meshes = vec![
        MeshInstance::new(
            Shape::Plane(Vec2::splat(24.0)),
            Vec3::ZERO,
            dielectric(rgb(0.22, 0.21, 0.19), 0.9),
        ),
        MeshInstance::new(
            Shape::Cuboid(Vec3::ONE),
            Vec3::new(-2.2, 0.5, 0.6),
            dielectric(rgb(0.70, 0.08, 0.06), 0.45),
        ),
        MeshInstance::new(
            Shape::Cuboid(Vec3::splat(1.4)),
            Vec3::new(1.4, 0.7, -0.4),
            Material {
                base_color: rgb(1.0, 0.71, 0.29),
                metallic: 1.0,
                perceptual_roughness: 0.3,
                ..Material::default()
            },
        ),
        MeshInstance::new(
            Shape::Cuboid(Vec3::new(0.8, 2.6, 0.8)),
            Vec3::new(-0.4, 1.3, -2.6),
            dielectric(rgb(0.10, 0.25, 0.65), 0.6),
        )
        .rotated(Quat::from_rotation_y(30f32.to_radians())),
        MeshInstance::new(
            Shape::Cuboid(Vec3::new(2.0, 0.3, 0.6)),
            Vec3::new(0.2, 0.15, 2.0),
            dielectric(rgb(0.85, 0.85, 0.82), 0.2),
        )
        .rotated(Quat::from_rotation_y(-20f32.to_radians())),
    ];
    Scenario {
        name: "sun_shadows",
        capability: "sun+shadow+ambient",
        feature: Feature::Shadows,
        width: 1280,
        height: 720,
        objects: meshes,
        assets: Default::default(),
        scene: Scene {
            camera: Camera {
                eye: Vec3::new(6.5, 5.0, 8.0),
                target: Vec3::new(0.0, 0.6, -0.5),
                up: Vec3::Y,
                fov_y: 45f32.to_radians(),
                near: 0.1,
                ev100: 10.5,
                shadow_filter: ShadowFilter::Hardware2x2,
                tonemapping: Tonemapping::AcesFitted,
            },
            clear_color: rgb(0.30, 0.48, 0.75),
            sun: Some(Sun {
                direction: Vec3::new(0.75, -1.0, 0.25).normalize(),
                color: rgb(1.0, 0.95, 0.88),
                illuminance: 10_000.0,
                shadows: Some(SunShadows::single_cascade(30.0)),
            }),
            ambient: Ambient {
                color: rgb(0.75, 0.85, 1.0),
                brightness: 1500.0,
            },
            point_lights: Vec::new(),
            spot_lights: Vec::new(),
            shadow_maps: ShadowMapSizes::default(),
            environment: None,
            fog: None,
            overlay: Vec::new(),
            time: 0.0,
            moon: None,
            sky: None,
        },
    }
}

/// `many_instances`: about 22 400 posts, crates and stones on a 400 × 350 m field (four shared
/// materials, like a game's props), lit by a sun with Bevy's default four cascades. The camera
/// stands near one edge and sees a wedge of it, so most instances lie outside the camera
/// frustum and many outside every cascade: its GPU time measures frustum culling per view.
pub fn many_instances() -> Scenario {
    let base = sun_cascades();
    let materials = [
        rgb(0.62, 0.58, 0.52),
        rgb(0.45, 0.30, 0.18),
        rgb(0.70, 0.12, 0.08),
        rgb(0.12, 0.30, 0.65),
    ]
    .map(|base_color| Material {
        base_color,
        perceptual_roughness: 0.7,
        ..Material::default()
    });
    let mut objects = vec![MeshInstance::new(
        Shape::Plane(Vec2::new(400.0, 350.0)),
        Vec3::new(0.0, 0.0, -165.0),
        Material {
            base_color: rgb(0.24, 0.26, 0.20),
            perceptual_roughness: 0.9,
            ..Material::default()
        },
    )];
    for row in 0..140 {
        for column in 0..160 {
            let (x, z) = (-198.75 + 2.5 * column as f32, 8.75 - 2.5 * row as f32);
            let k = row * 160 + column;
            let (shape, y) = match k % 3 {
                0 => (Shape::Cuboid(Vec3::new(0.3, 1.6, 0.3)), 0.8),
                1 => (Shape::Cuboid(Vec3::splat(0.9)), 0.45),
                _ => (
                    Shape::Sphere {
                        radius: 0.4,
                        sectors: 16,
                        stacks: 8,
                    },
                    0.4,
                ),
            };
            objects.push(
                MeshInstance::new(shape, Vec3::new(x, y, z), materials[k % 4])
                    .rotated(Quat::from_rotation_y((37.0 * k as f32).to_radians())),
            );
        }
    }
    Scenario {
        name: "many_instances",
        capability: "frustum culling (camera + cascades)",
        feature: Feature::Culling,
        objects,
        scene: Scene {
            camera: Camera {
                eye: Vec3::new(0.0, 4.0, 14.0),
                target: Vec3::new(-6.0, 0.5, -20.0),
                ..base.scene.camera
            },
            ..base.scene
        },
        ..base
    }
}

/// Experiment #59, deliberately excluded from `all()` so that adding an experimental
/// occlusion workload does not change the established parity/performance gates.
pub fn occluded_instances() -> Scenario {
    occluded_instances_density(1)
}

/// Every nth prop, with all occluders retained. The low/medium/full cases
/// locate the minimum density where paying for two-phase Hi-Z becomes useful.
pub fn occluded_instances_density(stride: usize) -> Scenario {
    assert!([1, 2, 4].contains(&stride));
    let mut scenario = many_instances();
    scenario.name = match stride {
        1 => "occluded_instances",
        2 => "occluded_instances_50",
        _ => "occluded_instances_25",
    };
    scenario.objects = scenario
        .objects
        .into_iter()
        .enumerate()
        .filter_map(|(i, obj)| (i == 0 || (i - 1) % stride == 0).then_some(obj))
        .collect();
    scenario.capability = "Hi-Z experiment: dense props behind opaque buildings";
    let wall = Material {
        base_color: rgb(0.43, 0.40, 0.36),
        perceptual_roughness: 0.9,
        ..Material::default()
    };
    // Three offset building rows: broad occluders, deliberate openings, and
    // foreground props that remain partly visible around the silhouettes.
    for (z, gaps) in [
        (-34.0, [(-150.0, -10.0), (14.0, 150.0)]),
        (-91.0, [(-150.0, -35.0), (-10.0, 150.0)]),
        (-153.0, [(-150.0, 15.0), (35.0, 150.0)]),
    ] {
        for (left, right) in gaps {
            scenario.objects.push(MeshInstance::new(
                Shape::Cuboid(Vec3::new(right - left, 20.0, 5.0)),
                Vec3::new((left + right) * 0.5, 10.0, z),
                wall,
            ));
        }
    }
    // A small near-plane crossing and a protruding piece of façade are useful
    // regression witnesses during the camera-cut and moving-camera captures.
    scenario.objects.push(MeshInstance::new(
        Shape::Cuboid(Vec3::new(0.7, 0.8, 1.5)),
        Vec3::new(0.45, 3.5, 13.6),
        wall,
    ));
    scenario.objects.push(MeshInstance::new(
        Shape::Cuboid(Vec3::new(6.0, 3.0, 7.0)),
        Vec3::new(13.0, 19.8, -34.0),
        wall,
    ));
    scenario
}

/// Bevy's default cascades (4 cascades, 10 m first far bound, 150 m, 20% overlap) and Gaussian
/// filtering over a long corridor of pillars and boxes seen from a low camera, with the sun at
/// 35° elevation so shadows cross every cascade boundary and the maximum shadow distance.
pub fn sun_cascades() -> Scenario {
    let stone = Material {
        base_color: rgb(0.62, 0.58, 0.52),
        perceptual_roughness: 0.8,
        ..Material::default()
    };
    let mut meshes = vec![MeshInstance::new(
        Shape::Plane(Vec2::splat(200.0)),
        Vec3::new(0.0, 0.0, -60.0),
        Material {
            base_color: rgb(0.24, 0.26, 0.20),
            perceptual_roughness: 0.9,
            ..Material::default()
        },
    )];
    for i in 0..23 {
        let z = 4.0 - 7.0 * i as f32;
        for x in [-4.5, 4.5] {
            meshes.push(MeshInstance::new(
                Shape::Cuboid(Vec3::new(0.8, 4.0, 0.8)),
                Vec3::new(x, 2.0, z),
                stone,
            ));
        }
        if i % 2 == 1 {
            let hue = [
                rgb(0.70, 0.12, 0.08),
                rgb(0.12, 0.30, 0.65),
                rgb(0.80, 0.62, 0.20),
            ][i % 3];
            meshes.push(
                MeshInstance::new(
                    Shape::Cuboid(Vec3::splat(1.5)),
                    Vec3::new(if i % 4 == 1 { -1.2 } else { 1.2 }, 0.75, z - 3.5),
                    Material {
                        base_color: hue,
                        perceptual_roughness: 0.5,
                        ..Material::default()
                    },
                )
                .rotated(Quat::from_rotation_y((15.0 * i as f32).to_radians())),
            );
        }
    }
    let (elevation, azimuth) = (35f32.to_radians(), 120f32.to_radians());
    Scenario {
        name: "sun_cascades",
        capability: "sun+cascaded shadows (Gaussian)",
        feature: Feature::Shadows,
        width: 1280,
        height: 720,
        objects: meshes,
        assets: Default::default(),
        scene: Scene {
            camera: Camera {
                eye: Vec3::new(0.0, 3.0, 8.0),
                target: Vec3::new(0.0, 1.0, -20.0),
                up: Vec3::Y,
                fov_y: 45f32.to_radians(),
                near: 0.1,
                ev100: 10.5,
                shadow_filter: ShadowFilter::Gaussian,
                tonemapping: Tonemapping::AcesFitted,
            },
            clear_color: rgb(0.32, 0.50, 0.78),
            sun: Some(Sun {
                direction: Vec3::new(
                    elevation.cos() * azimuth.sin(),
                    -elevation.sin(),
                    elevation.cos() * azimuth.cos(),
                ),
                color: rgb(1.0, 0.95, 0.88),
                illuminance: 10_000.0,
                shadows: Some(SunShadows::default()),
            }),
            ambient: Ambient {
                color: rgb(0.75, 0.85, 1.0),
                brightness: 1500.0,
            },
            point_lights: Vec::new(),
            spot_lights: Vec::new(),
            shadow_maps: ShadowMapSizes::default(),
            environment: None,
            fog: None,
            overlay: Vec::new(),
            time: 0.0,
            moon: None,
            sky: None,
        },
    }
}

/// The frame both sides start temporal anti-aliasing's history over at (`taa_path`): Bevy's first
/// frames may draw before everything is prepared, so the path's history starts after them.
pub const TAA_RESET_FRAME: u32 = 4;

/// The last frame of a temporal anti-aliasing scenario's path, the one both sides capture: the
/// Bevy side's screenshot frame (`bevy_side::WARMUP_FRAMES`, counted from 1) less one.
pub const TAA_CAPTURE_FRAME: u32 = 29;

/// The viewport's temporal anti-aliasing per scenario (`Viewport::set_temporal_anti_aliasing`
/// with `Msaa::Off`; Bevy's `TemporalAntiAliasing` on a camera with `Msaa::Off`): Bevy's resolve
/// alone, with its mip bias.
pub fn taa_settings(name: &str) -> Option<render_engine::renderer::TemporalAntiAliasing> {
    (name == "taa_tufts").then_some(render_engine::renderer::TemporalAntiAliasing::BEVY)
}

/// A temporal anti-aliasing scenario's camera at frame `frame` of its path (from 0): held where
/// it starts until the reset, a slow dolly to the left, about 1.5 pixels a frame across the
/// tufts, then held for the last eight frames while the history settles.
pub fn taa_path(s: &Scenario, frame: u32) -> Camera {
    let moving = frame.clamp(TAA_RESET_FRAME, TAA_CAPTURE_FRAME - 8) - TAA_RESET_FRAME;
    let offset = Vec3::new(-0.004, 0.0005, 0.0) * moving as f32;
    Camera {
        eye: s.scene.camera.eye + offset,
        target: s.scene.camera.target + offset * 0.5,
        ..s.scene.camera
    }
}

/// `taa_tufts` (#356): temporal anti-aliasing over a fixed camera path, against Bevy's
/// `TemporalAntiAliasing` (with `Msaa::Off` on both sides): `foliage_cards_keep`'s tufts of thin
/// blade cards, which alias under one sample per pixel, the camera dollying past them and then
/// holding still (`taa_path`). The captured frame is the path's last: its history reprojected
/// along the camera's motion vectors and clipped, then settling for eight frames.
pub fn taa_tufts() -> Scenario {
    let [keep, _] = foliage_cards();
    Scenario {
        name: "taa_tufts",
        capability: "temporal anti-aliasing over a camera path (#356)",
        ..keep
    }
}

#[cfg(test)]
mod occlusion_tests {
    #[test]
    fn experimental_occluders_do_not_change_the_open_field_control() {
        let open = super::many_instances();
        let hidden = super::occluded_instances();
        assert_eq!(open.objects.len(), 22_401);
        assert_eq!(hidden.objects.len(), open.objects.len() + 8);
        assert_eq!(open.scene.camera.eye, hidden.scene.camera.eye);
        assert_eq!(open.scene.camera.target, hidden.scene.camera.target);
        assert_eq!(hidden.name, "occluded_instances");
        assert_eq!(super::occluded_instances_density(2).objects.len(), 11_209);
        assert_eq!(super::occluded_instances_density(4).objects.len(), 5_609);
    }
}
