//! The oracle's three.js side (technical decisions D8): each lighting scenario rendered in
//! headless Chromium through `packages/three-lighting` and compared with Bevy under the same FLIP
//! gate as render-engine.
//!
//! `export` writes a scenario as `<name>.three.json` (scene values in Bevy units, objects with
//! their transforms and materials) plus `<name>.three.bin` (vertex and index data, little
//! endian). `render` runs `oracle/three/render.mjs` once for all exported scenarios, which writes
//! `<name>.three.png` next to them.
//!
//! Scenarios that use something the port does not cover yet are not exported; the reason is
//! reported as a known gap with its follow-up issue (`GAPS`).

use crate::content::{Assets, Geometry, MeshInstance};
use crate::particles::{Driver, ParticleScenario, Spawn};
use crate::scenarios::Scenario;
use render_engine::material::{AlphaMode, BackFaceNormals, ParallaxMappingMethod};
use render_engine::mesh::MeshData;
use render_engine::particles;
use render_engine::scene::{FogFalloff, LightShadows, Scene, ShadowFilter, Tonemapping};
use render_engine::wgpu;
use render_engine::world::TextureId;
use serde_json::{Value, json};
use std::{collections::HashMap, path::Path};

/// Scenarios whose three.js side does not pass yet, with the issue that tracks each. A listed
/// scenario's failure does not fail the run; every other exported scenario must pass the gate.
pub const GAPS: &[(&str, u32)] = &[];

/// Follow-up issue per capability the port does not cover yet.
const UNPORTED_ISSUE: &[(&str, u32)] = &[];

pub fn gap_issue(name: &str) -> Option<u32> {
    GAPS.iter().find(|(n, _)| *n == name).map(|(_, i)| *i)
}

/// Why `s` cannot be exported yet, if anything is missing on the three.js side. The port covers
/// every lighting capability today; a scenario with one it does not cover returns its reason
/// here, with the follow-up issue in `UNPORTED_ISSUE`.
///
/// The screen-space overlay (`Scene::overlay`) is not lighting and stays unported for good: the
/// web client draws its HUD in CSS over the canvas, so it has no follow-up issue.
///
/// HDR bloom (`Viewport::set_bloom`, #233) is not ported either: it is an optional effect,
/// adopted by a game only on evidence, and on WebGL 2 three-lighting reports it unsupported
/// (`bloomSupport`), so a page there renders without it. Porting it waits for a game that wants
/// it on WebGL 2.
///
/// Screen-space ambient occlusion (`Viewport::set_ambient_occlusion`, #232) likewise: optional,
/// and three-lighting reports it unsupported on WebGL 2 (`ambientOcclusionSupport`: no compute
/// or storage textures there).
pub fn unsupported(s: &Scenario) -> Option<&'static str> {
    if crate::scenarios::bloom_settings(s.name).is_some() {
        return Some("HDR bloom: unsupported on WebGL 2 (three-lighting `bloomSupport`)");
    }
    if crate::scenarios::ssao_settings(s.name).is_some() {
        return Some(
            "ambient occlusion: unsupported on WebGL 2 (three-lighting `ambientOcclusionSupport`)",
        );
    }
    (!s.scene.overlay.is_empty()).then_some("HUD overlay: the web client draws it in CSS")
}

pub fn unported_issue(reason: &str) -> Option<u32> {
    UNPORTED_ISSUE
        .iter()
        .find(|(r, _)| *r == reason)
        .map(|(_, i)| *i)
}

fn v3(v: render_engine::glam::Vec3) -> Value {
    json!([v.x, v.y, v.z])
}

fn v4(v: render_engine::glam::Vec4) -> Value {
    json!([v.x, v.y, v.z, v.w])
}

/// Writes `<name>.three.json` and `<name>.three.bin` into `dir`.
pub fn export(s: &Scenario, dir: &Path) -> Result<(), String> {
    let (mut doc, bin) = scene_document(s.name, s.width, s.height, &s.scene, &s.objects, &s.assets);
    if let Some(taa) = crate::scenarios::taa_settings(s.name) {
        doc["taa"] = taa_document(s, taa);
    }
    write(s.name, &doc, &bin, dir)
}

/// Temporal anti-aliasing (#356, its port #360): three-lighting's `Lighting.temporalAntiAliasing`
/// and the scenario's camera path (`scenarios::taa_path`), the history started over at
/// `TAA_RESET_FRAME` and the last frame captured, as the engine side renders it.
fn taa_document(s: &Scenario, taa: render_engine::renderer::TemporalAntiAliasing) -> Value {
    let path: Vec<Value> = (0..=crate::scenarios::TAA_CAPTURE_FRAME)
        .map(|frame| {
            let camera = crate::scenarios::taa_path(s, frame);
            json!({ "eye": v3(camera.eye), "target": v3(camera.target) })
        })
        .collect();
    json!({
        "settings": {
            "sharpening": taa.sharpening,
            "mipBias": taa.mip_bias,
            "disocclusion": taa.disocclusion,
            "reactive": taa.reactive,
        },
        "path": path,
        "resetFrame": crate::scenarios::TAA_RESET_FRAME,
    })
}

fn write(name: &str, doc: &Value, bin: &[u8], dir: &Path) -> Result<(), String> {
    std::fs::write(dir.join(format!("{name}.three.json")), doc.to_string())
        .map_err(|e| e.to_string())?;
    std::fs::write(dir.join(format!("{name}.three.bin")), bin).map_err(|e| e.to_string())
}

/// A scene as the three.js side builds it (`oracle/three/scene.js`): its JSON document and the
/// binary data the document points into.
fn scene_document(
    name: &str,
    width: u32,
    height: u32,
    scene: &Scene,
    scene_objects: &[MeshInstance],
    assets: &Assets,
) -> (Value, Vec<u8>) {
    let mut bin: Vec<u8> = Vec::new();
    let push_f32 = |bin: &mut Vec<u8>, data: &[f32]| {
        let offset = bin.len();
        for v in data {
            bin.extend_from_slice(&v.to_le_bytes());
        }
        json!({ "offset": offset, "count": data.len() })
    };
    let mut meshes = Vec::new();
    let mut shapes: HashMap<String, usize> = HashMap::new();
    let add_mesh = |bin: &mut Vec<u8>, m: &MeshData| -> Value {
        let positions: Vec<f32> = m.positions.iter().flat_map(|p| p.to_array()).collect();
        let normals: Vec<f32> = m.normals.iter().flat_map(|p| p.to_array()).collect();
        let positions = push_f32(bin, &positions);
        let normals = push_f32(bin, &normals);
        let mut optional = |data: Vec<f32>| (!data.is_empty()).then(|| push_f32(bin, &data));
        let uvs = optional(m.uvs.iter().flat_map(|v| v.to_array()).collect());
        let uvs1 = optional(m.uvs_1.iter().flat_map(|v| v.to_array()).collect());
        let tangents = optional(m.tangents.iter().flat_map(|v| v.to_array()).collect());
        let colors = optional(m.colors.iter().flat_map(|v| v.to_array()).collect());
        let weights = optional(m.weights.iter().flat_map(|v| v.to_array()).collect());
        // Four u16 per vertex: 8-byte multiples, so the data that follows stays aligned.
        let joints = (!m.joints.is_empty()).then(|| {
            let offset = bin.len();
            for j in m.joints.iter().flatten() {
                bin.extend_from_slice(&j.to_le_bytes());
            }
            json!({ "offset": offset, "count": m.joints.len() * 4 })
        });
        let offset = bin.len();
        for i in &m.indices {
            bin.extend_from_slice(&i.to_le_bytes());
        }
        json!({
            "positions": positions,
            "normals": normals,
            "uvs": uvs,
            "uvs1": uvs1,
            "tangents": tangents,
            "colors": colors,
            "joints": joints,
            "weights": weights,
            "indices": { "offset": offset, "count": m.indices.len() },
        })
    };
    // Texels as uploaded (RGBA8, every mip level); 4-byte multiples, so the f32 data that
    // follows stays aligned.
    let textures: Vec<Value> = assets
        .textures
        .iter()
        .map(|t| {
            let levels: Vec<Value> = t
                .levels
                .iter()
                .map(|level| {
                    let offset = bin.len();
                    bin.extend_from_slice(level);
                    json!({ "offset": offset, "length": level.len() })
                })
                .collect();
            let address = |a: wgpu::AddressMode| match a {
                wgpu::AddressMode::Repeat => "repeat",
                wgpu::AddressMode::MirrorRepeat => "mirrorRepeat",
                _ => "clampToEdge",
            };
            let filter = |f: wgpu::FilterMode| match f {
                wgpu::FilterMode::Nearest => "nearest",
                wgpu::FilterMode::Linear => "linear",
            };
            let s = t.sampler;
            json!({
                "width": t.width,
                "height": t.height,
                "srgb": t.format == wgpu::TextureFormat::Rgba8UnormSrgb,
                "levels": levels,
                "sampler": {
                    "addressModeU": address(s.address_mode_u),
                    "addressModeV": address(s.address_mode_v),
                    "magFilter": filter(s.mag_filter),
                    "minFilter": filter(s.min_filter),
                    "mipmapFilter": match s.mipmap_filter {
                        wgpu::MipmapFilterMode::Nearest => "nearest",
                        wgpu::MipmapFilterMode::Linear => "linear",
                    },
                    "anisotropyClamp": s.anisotropy_clamp,
                },
            })
        })
        .collect();
    // Per skin, its joints' mesh-local transforms and inverse bind matrices (column major).
    let mats = |m: &[render_engine::glam::Mat4]| -> Vec<f32> {
        m.iter().flat_map(|m| m.to_cols_array()).collect()
    };
    let skins: Vec<Value> = assets
        .skins
        .iter()
        .map(|skin| {
            json!({
                "modelFromJoint": push_f32(&mut bin, &mats(&skin.model_from_joint)),
                "inverseBindposes": push_f32(&mut bin, &mats(&skin.inverse_bindposes)),
            })
        })
        .collect();
    let mut objects = Vec::new();
    for o in scene_objects {
        let mesh = match o.geometry {
            Geometry::Shape(shape) => {
                let key = format!("{shape:?}");
                match shapes.get(&key) {
                    Some(&i) => i,
                    None => {
                        meshes.push(add_mesh(&mut bin, &MeshData::shape(shape)));
                        shapes.insert(key, meshes.len() - 1);
                        meshes.len() - 1
                    }
                }
            }
            Geometry::Mesh(i) => {
                let key = format!("mesh{i}");
                match shapes.get(&key) {
                    Some(&j) => j,
                    None => {
                        meshes.push(add_mesh(&mut bin, &assets.meshes[i]));
                        shapes.insert(key, meshes.len() - 1);
                        meshes.len() - 1
                    }
                }
            }
        };
        let m = &o.material;
        objects.push(json!({
            "mesh": mesh,
            "matrix": o.transform().to_cols_array(),
            "skin": o.skin,
            "material": {
                "baseColor": v3(m.base_color),
                "alpha": m.alpha,
                "metallic": m.metallic,
                "perceptualRoughness": m.perceptual_roughness,
                "reflectance": m.reflectance,
                "emissive": v3(m.emissive),
                "baseColorTexture": m.base_color_texture,
                "emissiveTexture": m.emissive_texture,
                "metallicRoughnessTexture": m.metallic_roughness_texture,
                "normalMapTexture": m.normal_map_texture,
                "occlusionTexture": m.occlusion_texture,
                // Each texture's UV set (#337).
                "baseColorChannel": channel(m.base_color_channel),
                "emissiveChannel": channel(m.emissive_channel),
                "metallicRoughnessChannel": channel(m.metallic_roughness_channel),
                "normalMapChannel": channel(m.normal_map_channel),
                "occlusionChannel": channel(m.occlusion_channel),
                // Parallax mapping (#362).
                "depthMap": m.depth_map,
                "parallaxDepthScale": m.parallax_depth_scale,
                "parallaxMappingMethod": match m.parallax_mapping_method {
                    ParallaxMappingMethod::Occlusion => "occlusion",
                    ParallaxMappingMethod::Relief { .. } => "relief",
                },
                "maxReliefMappingSearchSteps": match m.parallax_mapping_method {
                    ParallaxMappingMethod::Occlusion => 0,
                    ParallaxMappingMethod::Relief { max_steps } => max_steps,
                },
                "maxParallaxLayerCount": m.max_parallax_layer_count,
                "alphaMode": match m.alpha_mode {
                    AlphaMode::Opaque => "opaque",
                    AlphaMode::Mask(_) => "mask",
                    AlphaMode::Blend => "blend",
                    AlphaMode::AlphaToCoverage => "alphaToCoverage",
                },
                "alphaCutoff": match m.alpha_mode {
                    AlphaMode::Mask(cutoff) => cutoff,
                    _ => 0.5,
                },
                "doubleSided": m.double_sided,
                "backFaceNormals": match m.back_face_normals {
                    BackFaceNormals::Flip => "flip",
                    BackFaceNormals::Keep => "keep",
                    BackFaceNormals::Mirror => "mirror",
                },
                "unlit": m.unlit,
                "translucency": m.translucency.map(|t| json!({
                    "diffuseTransmission": t.diffuse_transmission,
                    "thickness": t.thickness,
                    "forwardScatter": t.forward_scatter,
                    "forwardScatterExponent": t.forward_scatter_exponent,
                })),
            },
        }));
    }

    let cam = &scene.camera;
    let sun = scene.sun.map(|sun| {
        json!({
            "direction": v3(sun.direction),
            "color": v3(sun.color),
            "illuminance": sun.illuminance,
            "shadows": sun.shadows.map(|c| json!({
                "numCascades": c.num_cascades,
                "minDistance": c.min_distance,
                "firstCascadeFarBound": c.first_cascade_far_bound,
                "maxDistance": c.max_distance,
                "overlapProportion": c.overlap_proportion,
                "depthBias": c.depth_bias,
                "normalBias": c.normal_bias,
            })),
        })
    });
    let shadows = |s: Option<LightShadows>| {
        s.map(|s| {
            json!({
                "depthBias": s.depth_bias,
                "normalBias": s.normal_bias,
                "nearZ": s.near_z,
                "soft": s.soft,
            })
        })
    };
    let point_lights: Vec<Value> = scene
        .point_lights
        .iter()
        .map(|l| {
            json!({
                "position": v3(l.position),
                "color": v3(l.color),
                "intensity": l.intensity,
                "range": l.range,
                "radius": l.radius,
                "shadows": shadows(l.shadows),
            })
        })
        .collect();
    let spot_lights: Vec<Value> = scene
        .spot_lights
        .iter()
        .map(|l| {
            json!({
                "position": v3(l.position),
                "direction": v3(l.direction),
                "color": v3(l.color),
                "intensity": l.intensity,
                "range": l.range,
                "radius": l.radius,
                "innerAngle": l.inner_angle,
                "outerAngle": l.outer_angle,
                "shadows": shadows(l.shadows),
            })
        })
        .collect();
    // Tiergarten is the only committed environment map (assets/ibl).
    let environment = scene.environment.as_ref().map(|e| {
        json!({
            "diffuse": "assets/ibl/tiergarten_diffuse.ktx2",
            "specular": "assets/ibl/tiergarten_specular.ktx2",
            "intensity": e.intensity,
        })
    });
    let fog = scene.fog.map(|f| {
        let falloff = match f.falloff {
            FogFalloff::Linear { start, end } => {
                json!({ "type": "linear", "start": start, "end": end })
            }
            FogFalloff::Exponential { density } => {
                json!({ "type": "exponential", "density": density })
            }
            FogFalloff::ExponentialSquared { density } => {
                json!({ "type": "exponentialSquared", "density": density })
            }
            FogFalloff::Atmospheric {
                extinction,
                inscattering,
            } => json!({
                "type": "atmospheric",
                "extinction": v3(extinction),
                "inscattering": v3(inscattering),
            }),
        };
        json!({
            "color": v4(f.color),
            "directionalLightColor": v4(f.directional_light_color),
            "directionalLightExponent": f.directional_light_exponent,
            "falloff": falloff,
        })
    });
    let moon = scene.moon.map(|m| {
        json!({
            "direction": v3(m.direction),
            "color": v3(m.color),
            "illuminance": m.illuminance,
        })
    });
    let disk = |d: render_engine::scene::SunDisk| json!({ "angularSize": d.angular_size, "intensity": d.intensity });
    let sky = scene.sky.map(|s| {
        json!({
            "groundAlbedo": v3(s.ground_albedo),
            "sunDisk": disk(s.sun_disk),
            "moonDisk": disk(s.moon_disk),
            "environmentIntensity": s.environment_intensity,
        })
    });
    // Colour grading (#275): Lighting.colorGrading and debandDither.
    let grading = crate::scenarios::color_grading_settings(name);
    let section = |s: render_engine::grading::ColorGradingSection| {
        json!({
            "saturation": s.saturation,
            "contrast": s.contrast,
            "gamma": s.gamma,
            "gain": s.gain,
            "lift": s.lift,
        })
    };
    let color_grading = grading.map(|(g, _)| {
        json!({
            "global": {
                "exposure": g.global.exposure,
                "temperature": g.global.temperature,
                "tint": g.global.tint,
                "hue": g.global.hue,
                "postSaturation": g.global.post_saturation,
                "midtonesRange": [g.global.midtones_range.x, g.global.midtones_range.y],
            },
            "shadows": section(g.shadows),
            "midtones": section(g.midtones),
            "highlights": section(g.highlights),
        })
    });
    let doc = json!({
        "name": name,
        "width": width,
        "height": height,
        "colorGrading": color_grading,
        "debandDither": grading.is_some_and(|(_, dither)| dither),
        "camera": {
            "eye": v3(cam.eye),
            "target": v3(cam.target),
            "fovY": cam.fov_y,
            "near": cam.near,
            "ev100": cam.ev100,
            "shadowFilter": match cam.shadow_filter {
                ShadowFilter::Gaussian => "gaussian",
                ShadowFilter::Hardware2x2 => "hardware2x2",
            },
            "tonemapping": match cam.tonemapping {
                Tonemapping::AcesFitted => "acesFitted",
                Tonemapping::TonyMcMapface => "tonyMcMapface",
                Tonemapping::AgX => "agx",
            },
        },
        "clearColor": v3(scene.clear_color),
        "sun": sun,
        "moon": moon,
        "sky": sky,
        "ambient": { "color": v3(scene.ambient.color), "brightness": scene.ambient.brightness },
        "shadowMapSize": scene.shadow_maps.directional,
        "pointShadowMapSize": scene.shadow_maps.point,
        "pointLights": point_lights,
        "spotLights": spot_lights,
        "environment": environment,
        "fog": fog,
        "meshes": meshes,
        "textures": textures,
        "skins": skins,
        "objects": objects,
    });
    (doc, bin)
}

/// Renders the exported scenarios in headless Chromium (`oracle/three/render.mjs`, WebGL through
/// ANGLE on Vulkan). Needs `node` and the repository's npm dependencies (`bun install`). On a
/// software adapter Chromium gets lavapipe's Vulkan ICD, the device the Bevy side runs on, so
/// both sides store f16 and sRGB values the same way.
pub fn render(names: &[&str], dir: &Path, software: bool, frames: u32) -> Result<(), String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let dir = std::path::absolute(dir).map_err(|e| e.to_string())?;
    let mut command = std::process::Command::new("node");
    command
        .arg(root.join("oracle/three/render.mjs"))
        .arg(&dir)
        .args(names)
        .current_dir(&root)
        .env("THREE_FRAMES", frames.to_string());
    if software {
        command.env("THREE_VK_ICD", lavapipe_icd()?);
    }
    let status = command
        .status()
        .map_err(|e| format!("cannot run node: {e}"))?;
    if !status.success() {
        return Err(format!("three side exited with {status}"));
    }
    Ok(())
}

/// lavapipe's Vulkan ICD manifest (`lvp_icd.json`, or `lvp_icd.<arch>.json` on Ubuntu).
fn lavapipe_icd() -> Result<std::path::PathBuf, String> {
    let dir = Path::new("/usr/share/vulkan/icd.d");
    std::fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .flatten()
        .map(|e| e.path())
        .find(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("lvp_icd") && n.ends_with(".json"))
        })
        .ok_or_else(|| format!("no lavapipe ICD in {}", dir.display()))
}

/// A [`particles::Value`] as `packages/three-lighting/src/particles.ts` takes it: the constant, or
/// `{min, max}`.
fn value<T: Copy>(v: particles::Value<T>, f: impl Fn(T) -> Value) -> Value {
    match v {
        particles::Value::Const(c) => f(c),
        particles::Value::Uniform { min, max } => json!({ "min": f(min), "max": f(max) }),
    }
}

/// render-engine's emitter description in the shape of `particles.js`' `emitterDescription`,
/// its texture as an index into the exported textures (`textures` are the uploaded ids, in
/// asset order).
fn emitter_json(d: &particles::Emitter, textures: &[TextureId]) -> Value {
    use particles::InitModifier as M;
    let num = |v: f32| json!(v);
    let init: Vec<Value> = d
        .init
        .iter()
        .map(|m| match *m {
            M::PositionSphere {
                center,
                radius,
                dimension,
            } => json!({
                "kind": "positionSphere",
                "center": v3(center),
                "radius": radius,
                "dimension": match dimension {
                    particles::ShapeDimension::Volume => "volume",
                    particles::ShapeDimension::Surface => "surface",
                },
            }),
            M::Position(v) => json!({ "kind": "position", "value": value(v, v3) }),
            M::VelocitySphere { center, speed } => json!({
                "kind": "velocitySphere",
                "center": v3(center),
                "speed": value(speed, num),
            }),
            M::Velocity(v) => json!({ "kind": "velocity", "value": value(v, v3) }),
            M::VelocityCone {
                direction,
                spread,
                speed,
            } => json!({
                "kind": "velocityCone",
                "direction": v3(direction),
                "spread": spread,
                "speed": value(speed, num),
            }),
            M::Lifetime(v) => json!({ "kind": "lifetime", "value": value(v, num) }),
            M::Age(v) => json!({ "kind": "age", "value": value(v, num) }),
            M::Size(v) => json!({ "kind": "size", "value": value(v, num) }),
            M::Color(v) => json!({ "kind": "color", "value": value(v, v4) }),
        })
        .collect();
    let gradient = |keys: Vec<(f32, Value)>| -> Value {
        keys.into_iter().map(|(t, v)| json!([t, v])).collect()
    };
    json!({
        "capacity": d.capacity,
        "spawner": {
            "count": d.spawner.count,
            "spawnDuration": d.spawner.spawn_duration,
            "period": d.spawner.period,
            "cycles": d.spawner.cycles,
        },
        "seed": d.seed,
        "init": init,
        "accel": v3(d.accel),
        "sizeOverLife": d.size_over_life.as_ref().map(|g| {
            gradient(g.keys.iter().map(|&(t, v)| (t, json!([v.x, v.y]))).collect())
        }),
        "colorOverLife": d.color_over_life.as_ref().map(|c| json!({
            "gradient": gradient(c.gradient.keys.iter().map(|&(t, v)| (t, v4(v))).collect()),
            "blend": match c.blend {
                particles::ColorBlend::Overwrite => "overwrite",
                particles::ColorBlend::Multiply => "multiply",
                particles::ColorBlend::Add => "add",
            },
        })),
        "orient": match d.orient {
            particles::Orient::CameraPlane => "cameraPlane",
            particles::Orient::AlongVelocity => "alongVelocity",
        },
        "texture": d.texture.map(|t| json!({
            "texture": textures.iter().position(|&id| id == t.texture),
            "mapping": match t.mapping {
                particles::TextureMapping::Modulate => "modulate",
                particles::TextureMapping::ModulateRgb => "modulateRgb",
                particles::TextureMapping::ModulateOpacityFromR => "modulateOpacityFromR",
            },
            "flipbook": t.flipbook.map(|f| json!({ "grid": [f.grid.x, f.grid.y], "frames": f.frames })),
        })),
        "roundness": d.roundness,
        "depthFade": d.depth_fade,
        "lighting": d.lighting.map(|l| json!({
            "perceptualRoughness": l.perceptual_roughness,
            "metallic": l.metallic,
            "reflectance": l.reflectance,
        })),
        "fog": d.fog,
        "blend": match d.blend {
            particles::ParticleBlend::Add => "add",
            particles::ParticleBlend::Alpha => "alpha",
        },
        "active": d.active,
        "cosmetic": d.cosmetic,
    })
}

/// Writes a particle scenario for the three.js side: its scene, and under `particles` what
/// `run_engine_particles` does with it: the emitters (`descs`, render-engine's descriptions,
/// added inactive), their drivers and translations, Bevy's first spawn update and spawn counts,
/// the capture frames, and per consumer-fed emitter the states it is handed after every step.
pub fn export_particles(
    s: &ParticleScenario,
    descs: &[particles::Emitter],
    textures: &[TextureId],
    first_spawn_update: u32,
    spawns: &[Vec<u32>],
    dir: &Path,
) -> Result<(), String> {
    let (mut doc, bin) = scene_document(s.name, s.width, s.height, &s.scene, &s.objects, &s.assets);
    let last = s.captures.iter().map(|c| c.frame).max().unwrap_or(0);
    let emitters: Vec<Value> = s
        .emitters
        .iter()
        .zip(descs)
        .enumerate()
        .map(|(i, (e, desc))| {
            // The effect seed of frame 1, where a snapshot's replay starts.
            let first_seed = (1..first_spawn_update)
                .fold(s.seed.wrapping_add(i as u32), |seed, _| {
                    particles::next_seed(seed)
                });
            let snapshot = (e.driver == Driver::Snapshot).then(|| {
                (1..=last)
                    .map(|frame| {
                        e.replay(first_seed, &spawns[i], frame)
                            .iter()
                            .map(|p| {
                                json!({
                                    "position": v3(p.position),
                                    "velocity": v3(p.velocity),
                                    "age": p.age,
                                    "lifetime": p.lifetime,
                                    "size": p.size,
                                    "color": v4(p.color),
                                })
                            })
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>()
            });
            json!({
                "desc": emitter_json(desc, textures),
                "translation": v3(e.translation),
                "driver": match e.driver {
                    Driver::Spawner => "spawner",
                    Driver::Trigger => "trigger",
                    Driver::Snapshot => "snapshot",
                },
                "burst": match e.spawn {
                    Spawn::Burst { count } => count,
                    Spawn::Rate { .. } => 0,
                },
                "spawns": spawns[i],
                "snapshot": snapshot,
            })
        })
        .collect();
    doc["particles"] = json!({
        "dt": crate::particles::DT,
        "firstSpawnUpdate": first_spawn_update,
        "captures": s.captures.iter().map(|c| json!({ "frame": c.frame, "label": c.label() })).collect::<Vec<_>>(),
        "emitters": emitters,
    });
    write(s.name, &doc, &bin, dir)
}

/// A UV set as three-lighting's `LitMaterial` names it (#337).
fn channel(c: render_engine::material::UvChannel) -> &'static str {
    match c {
        render_engine::material::UvChannel::Uv0 => "uv0",
        render_engine::material::UvChannel::Uv1 => "uv1",
    }
}
