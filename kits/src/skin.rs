//! A glTF skin and the animations that move it, as `render-engine-animation`'s types (#667, #668).

use crate::scene::Skin;
use gltf::animation::util::ReadOutputs;
use render_engine::glam::{Mat4, Quat, Vec3};
use render_engine_animation::{
    Channel, Clip, Interpolation, Joint, Skeleton, Track, Transform, Value,
};
use std::borrow::Cow;

/// What a node is to a skin.
#[derive(Clone, Copy, PartialEq)]
enum Role {
    None,
    Joint(usize),
    /// No joint, but between two or above the root: part of a [`Joint::base`].
    Carrier,
}

/// `skin` of `gltf`.
pub(crate) fn read(
    skin: &gltf::Skin,
    gltf: &gltf::Document,
    buffers: &[Cow<'_, [u8]>],
) -> Result<Skin, String> {
    let nodes: Vec<gltf::Node> = gltf.nodes().collect();
    let mut parents = vec![None; nodes.len()];
    for node in &nodes {
        for child in node.children() {
            parents[child.index()] = Some(node.index());
        }
    }
    let indices: Vec<usize> = skin.joints().map(|n| n.index()).collect();
    let mut roles = vec![Role::None; nodes.len()];
    for (i, &node) in indices.iter().enumerate() {
        roles[node] = Role::Joint(i);
    }
    let inverse_binds: Vec<Mat4> = match skin.inverse_bind_matrices() {
        None => vec![Mat4::IDENTITY; indices.len()],
        Some(_) => skin
            .reader(|b| buffers.get(b.index()).map(AsRef::as_ref))
            .read_inverse_bind_matrices()
            .ok_or("its inverse bind matrices have no data")?
            .map(|m| Mat4::from_cols_array_2d(&m))
            .collect(),
    };
    if inverse_binds.len() < indices.len() {
        return Err(format!(
            "{} inverse bind matrices for {} joints",
            inverse_binds.len(),
            indices.len()
        ));
    }
    let joints = indices
        .iter()
        .zip(inverse_binds)
        .map(|(&index, inverse_bind)| {
            let mut base = Mat4::IDENTITY;
            let mut parent = None;
            let mut above = parents[index];
            let mut climbed = 0;
            while let Some(node) = above {
                if let Role::Joint(joint) = roles[node] {
                    parent = Some(joint);
                    break;
                }
                climbed += 1;
                if climbed > nodes.len() {
                    return Err(format!("joint node {index} has no root above it"));
                }
                roles[node] = Role::Carrier;
                base = Mat4::from_cols_array_2d(&nodes[node].transform().matrix()) * base;
                above = parents[node];
            }
            let (translation, rotation, scale) = nodes[index].transform().decomposed();
            Ok(Joint {
                name: nodes[index].name().unwrap_or_default().to_owned(),
                parent,
                base,
                rest: Transform {
                    translation: translation.into(),
                    rotation: Quat::from_array(rotation),
                    scale: scale.into(),
                },
                inverse_bind,
            })
        })
        .collect::<Result<_, String>>()?;
    Ok(Skin {
        skeleton: Skeleton::new(joints).map_err(|e| e.to_string())?,
        clips: clips(gltf, &roles, buffers)?,
    })
}

/// The animations of `gltf`, a document without the skin, as they move `skeleton`: its nodes are
/// the joints of the same names.
pub(crate) fn read_clips(
    skeleton: &Skeleton,
    gltf: &gltf::Document,
    buffers: &[Cow<'_, [u8]>],
) -> Result<Vec<Clip>, String> {
    let nodes: Vec<gltf::Node> = gltf.nodes().collect();
    let mut roles = vec![Role::None; nodes.len()];
    for (index, joint) in skeleton.joints().iter().enumerate() {
        let node = nodes
            .iter()
            .position(|node| node.name() == Some(&joint.name))
            .ok_or_else(|| format!("no node is named after joint {index} {:?}", joint.name))?;
        roles[node] = Role::Joint(index);
    }
    let mut parents = vec![None; nodes.len()];
    for node in &nodes {
        for child in node.children() {
            parents[child.index()] = Some(node.index());
        }
    }
    for index in 0..nodes.len() {
        if !matches!(roles[index], Role::Joint(_)) {
            continue;
        }
        let mut above = parents[index];
        // Above a joint or a carrier, the nodes are marked by its own climb.
        while let Some(node) = above.filter(|&node| roles[node] == Role::None) {
            roles[node] = Role::Carrier;
            above = parents[node];
        }
    }
    clips(gltf, &roles, buffers)
}

/// Every animation of `gltf` that moves joints; one of other nodes alone is none of the skin's.
fn clips(
    gltf: &gltf::Document,
    roles: &[Role],
    buffers: &[Cow<'_, [u8]>],
) -> Result<Vec<Clip>, String> {
    let mut clips = Vec::new();
    for animation in gltf.animations() {
        let name = animation.name().unwrap_or_default();
        let channels = channels(&animation, roles, buffers)
            .map_err(|e| format!("animation {} {name:?}: {e}", animation.index()))?;
        if !channels.is_empty() {
            clips.push(Clip::new(name, channels).map_err(|e| e.to_string())?);
        }
    }
    Ok(clips)
}

/// The channels of `animation` that move joints.
fn channels(
    animation: &gltf::Animation,
    roles: &[Role],
    buffers: &[Cow<'_, [u8]>],
) -> Result<Vec<Channel>, String> {
    let mut channels = Vec::new();
    for channel in animation.channels() {
        let node = channel.target().node();
        let joint = match roles[node.index()] {
            Role::Joint(joint) => joint,
            Role::None => continue,
            Role::Carrier => {
                return Err(format!(
                    "it moves node {} {:?}, which is no joint but has joints below it",
                    node.index(),
                    node.name().unwrap_or_default()
                ));
            }
        };
        let reader = channel.reader(|b| buffers.get(b.index()).map(AsRef::as_ref));
        let no_data = || format!("joint {joint} has a channel without data");
        let times: Vec<f32> = reader.read_inputs().ok_or_else(no_data)?.collect();
        let interpolation = match channel.sampler().interpolation() {
            gltf::animation::Interpolation::Step => Interpolation::Step,
            gltf::animation::Interpolation::Linear => Interpolation::Linear,
            gltf::animation::Interpolation::CubicSpline => Interpolation::CubicSpline,
        };
        fn track<T: Value>(
            joint: usize,
            times: Vec<f32>,
            values: impl Iterator<Item = T>,
            interpolation: Interpolation,
        ) -> Result<Track<T>, String> {
            Track::new(times, values.collect(), interpolation)
                .map_err(|e| format!("joint {joint}: {e}"))
        }
        channels.push(match reader.read_outputs().ok_or_else(no_data)? {
            ReadOutputs::Translations(values) => Channel::Translation {
                joint,
                track: track(joint, times, values.map(Vec3::from), interpolation)?,
            },
            ReadOutputs::Rotations(values) => Channel::Rotation {
                joint,
                track: track(
                    joint,
                    times,
                    values.into_f32().map(Quat::from_array),
                    interpolation,
                )?,
            },
            ReadOutputs::Scales(values) => Channel::Scale {
                joint,
                track: track(joint, times, values.map(Vec3::from), interpolation)?,
            },
            ReadOutputs::MorphTargetWeights(_) => continue,
        });
    }
    Ok(channels)
}
