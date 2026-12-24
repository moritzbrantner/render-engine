//! The oracle's three.js side (technical decisions D8): each lighting scenario rendered in
//! headless Chromium through `packages/three-lighting` and compared with Bevy under the same FLIP
//! gate as render-engine.
//!
//! `export` writes a scenario as `<name>.three.json` (its content as a mirrored World's changes,
//! #551, and its `Scene` as `Lighting`'s fields) plus `<name>.three.bin` (the bytes the changes
//! point into, little endian). `render` runs `oracle/three/render.mjs` once for all exported
//! scenarios, which writes `<name>.three.png` next to them.
//!
//! Scenarios that need a feature the WebGL 2 tier does not draw are not exported; they are
//! reported as tier gaps with the feature and its issue (`GAPS`).

use crate::content::{Assets, MeshInstance};
use crate::particles::{Driver, ParticleScenario, Spawn};
use crate::scenarios::Scenario;

use render_engine::mirror::scene_json;
use render_engine::particles;
use render_engine::scene::Scene;
use render_engine::world::{TextureId, World};
use serde_json::{Value, json};
use std::path::Path;

/// A feature the WebGL 2 tier does not draw.
pub struct Gap {
    pub feature: &'static str,
    /// The issue that added the feature natively and on WebGPU.
    pub issue: u32,
    /// The oracle scenarios that need it, not rendered on the three.js side; none for a feature
    /// without a Bevy counterpart.
    pub scenarios: &'static [&'static str],
}

/// The WebGL 2 tier's gaps (D8: WebGPU is the primary browser lane, WebGL 2 a reduced tier). A
/// new rendering feature is either ported to three-lighting or listed here, with its line in the
/// tier list (`docs/webgl2-fallback.md`), and ported once a consumer asks for it on WebGL 2.
/// Every scenario not listed must pass the gate on the three.js side.
pub const GAPS: &[Gap] = &[
    Gap {
        feature: "HDR bloom",
        issue: 233,
        scenarios: &["bloom_natural", "bloom_emissive"],
    },
    Gap {
        feature: "Screen-space ambient occlusion",
        issue: 232,
        scenarios: &["ssao_courtyard", "ssao_courtyard_low"],
    },
    Gap {
        feature: "Local water reflections",
        issue: 228,
        scenarios: &[],
    },
    Gap {
        feature: "Underwater view",
        issue: 230,
        scenarios: &[],
    },
    Gap {
        feature: "Light shafts",
        issue: 279,
        scenarios: &[],
    },
    Gap {
        feature: "Dynamic render resolution",
        issue: 203,
        scenarios: &[],
    },
    Gap {
        feature: "HUD overlay",
        issue: 101,
        scenarios: &["hud_overlay", "hud_overlay_shapes"],
    },
    Gap {
        feature: "Dithered shadows of fading instances",
        issue: 277,
        scenarios: &[],
    },
    Gap {
        feature: "Irradiance volumes",
        issue: 669,
        scenarios: &["irradiance_room"],
    },
];

/// The gap that keeps the three.js side from rendering `scenario`, if any.
pub fn gap(scenario: &str) -> Option<&'static Gap> {
    GAPS.iter().find(|g| g.scenarios.contains(&scenario))
}

/// A gap's entry in the report: not rendered, and never failing the run.
pub fn gap_report(gap: &Gap) -> Value {
    json!({
        "status": "gap",
        "reason": gap.feature,
        "issue": gap.issue,
        "result": format!("WebGL 2 tier gap: {} (#{})", gap.feature, gap.issue),
        "passed": false,
        "blocking": false,
    })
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
/// A scene as the three.js side builds it (`oracle/three/scene.js`): the scenario's content filled
/// into a mirrored `World` by the engine side's own `content::fill` (#551) and its changes, which
/// three-lighting's `WorldMirror` draws; the `Scene` as `Lighting`'s fields (`mirror::scene_json`,
/// `applyScene`); and what only the oracle sets (the environment map's files, colour grading).
/// Returns the document and the changes' bytes.
fn scene_document(
    name: &str,
    width: u32,
    height: u32,
    scene: &Scene,
    scene_objects: &[MeshInstance],
    assets: &Assets,
) -> (Value, Vec<u8>) {
    let mut world = World::mirrored();
    let (instances, textures) = crate::content::fill(&mut world, assets, scene_objects);
    let changes = world.mirror_changes(&instances);
    let commands: Value = serde_json::from_str(&changes.commands).expect("the mirror's JSON");
    let lighting: Value = serde_json::from_str(&scene_json(scene)).expect("the scene's JSON");
    // Tiergarten is the only committed environment map (assets/ibl).
    let environment = scene.environment.as_ref().map(|e| {
        json!({
            "diffuse": "assets/ibl/tiergarten_diffuse.ktx2",
            "specular": "assets/ibl/tiergarten_specular.ktx2",
            "intensity": e.intensity,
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
        "scene": lighting,
        "environment": environment,
        "world": commands,
        // The page's ids of the scenario's textures, in `Assets::textures` order (the particle
        // scenarios' emitters name theirs by that index).
        "textureIds": textures
            .iter()
            .map(|&t| world.mirror_texture_id(t).expect("a mirrored texture"))
            .collect::<Vec<_>>(),
    });
    (doc, changes.data.contiguous().into_owned())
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
