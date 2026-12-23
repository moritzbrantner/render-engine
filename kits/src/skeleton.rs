//! A glTF skin as plain data (#667): its joints, how they hang together, where they rest and
//! their inverse bind matrices, and from a pose of them the joint matrices
//! [`World::set_skin`](render_engine::world::World::set_skin) takes.

use crate::Error;
use render_engine::glam::{Mat4, Quat, Vec3};
use std::borrow::Cow;

/// A node's transform as glTF states and animates it: scale, then rotation, then translation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transform {
    pub translation: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}

impl Transform {
    pub const IDENTITY: Self = Self {
        translation: Vec3::ZERO,
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
    };

    pub fn matrix(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.translation)
    }
}

/// One joint of a [`Skeleton`].
#[derive(Clone, Debug, PartialEq)]
pub struct Joint {
    /// Its node's name (empty without one).
    pub name: String,
    /// The nearest joint above it, as an index into [`Skeleton::joints`]; `None` for a root.
    pub parent: Option<usize>,
    /// The fixed transform of the nodes between that joint (for a root, the scene) and this
    /// one's node: an armature above the root, a helper between two bones. The identity where
    /// there are none.
    pub base: Mat4,
    /// Its own node's transform at rest, under [`Joint::base`]: what an animation replaces.
    pub rest: Transform,
    /// Its inverse bind matrix: from the mesh's space to the joint's, as the mesh was bound.
    pub inverse_bind: Mat4,
}

/// A skin's joints in the file's order, which `JOINTS_0` and a palette index.
#[derive(Clone, Debug, PartialEq)]
pub struct Skeleton {
    joints: Vec<Joint>,
    /// The joints' indices, each after its parent's: the file's order need not be.
    order: Vec<usize>,
}

impl Skeleton {
    /// Fails where a joint's parent is no joint of `joints`, or is below it.
    pub fn new(joints: Vec<Joint>) -> Result<Self, Error> {
        let fail = |message| Err(Error::new("skeleton", message));
        let mut children = vec![Vec::new(); joints.len()];
        let mut order = Vec::with_capacity(joints.len());
        for (i, joint) in joints.iter().enumerate() {
            match joint.parent {
                None => order.push(i),
                Some(p) if p < joints.len() => children[p].push(i),
                Some(p) => return fail(format!("joint {i} hangs from joint {p}, which is none")),
            }
        }
        let mut next = 0;
        while let Some(&i) = order.get(next) {
            order.append(&mut children[i]);
            next += 1;
        }
        if order.len() != joints.len() {
            return fail("its joints hang from each other in a circle".into());
        }
        Ok(Self { joints, order })
    }

    pub fn joints(&self) -> &[Joint] {
        &self.joints
    }

    /// The joint named `name`.
    pub fn joint(&self, name: &str) -> Option<usize> {
        self.joints.iter().position(|j| j.name == name)
    }

    /// Every joint's transform at rest: a pose to change joints of.
    pub fn rest_pose(&self) -> Vec<Transform> {
        self.joints.iter().map(|j| j.rest).collect()
    }

    /// The palette of `pose`, one transform per joint in place of its [`Joint::rest`]: what
    /// [`World::set_skin`](render_engine::world::World::set_skin) takes. In the piece's frame, so
    /// the instance's `world_from_local` places the figure.
    ///
    /// # Panics
    ///
    /// If `pose` is not one transform per joint.
    pub fn palette(&self, pose: &[Transform]) -> Vec<Mat4> {
        assert_eq!(pose.len(), self.joints.len(), "a transform per joint");
        let mut palette = vec![Mat4::IDENTITY; pose.len()];
        for &i in &self.order {
            let joint = &self.joints[i];
            let parent = joint.parent.map_or(Mat4::IDENTITY, |p| palette[p]);
            palette[i] = parent * joint.base * pose[i].matrix();
        }
        for (matrix, joint) in palette.iter_mut().zip(&self.joints) {
            *matrix *= joint.inverse_bind;
        }
        palette
    }

    /// The palette at rest.
    pub fn rest_palette(&self) -> Vec<Mat4> {
        self.palette(&self.rest_pose())
    }
}

/// `skin` of `gltf`.
pub(crate) fn read(
    skin: &gltf::Skin,
    gltf: &gltf::Document,
    buffers: &[Cow<'_, [u8]>],
) -> Result<Skeleton, String> {
    let nodes: Vec<gltf::Node> = gltf.nodes().collect();
    let mut parents = vec![None; nodes.len()];
    for node in &nodes {
        for child in node.children() {
            parents[child.index()] = Some(node.index());
        }
    }
    let indices: Vec<usize> = skin.joints().map(|n| n.index()).collect();
    let mut joint_of = vec![None; nodes.len()];
    for (i, &node) in indices.iter().enumerate() {
        joint_of[node] = Some(i);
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
            let mut above = parents[index];
            let mut climbed = 0;
            while let Some(node) = above.filter(|&n| joint_of[n].is_none()) {
                climbed += 1;
                if climbed > nodes.len() {
                    return Err(format!("joint node {index} has no root above it"));
                }
                base = Mat4::from_cols_array_2d(&nodes[node].transform().matrix()) * base;
                above = parents[node];
            }
            let (translation, rotation, scale) = nodes[index].transform().decomposed();
            Ok(Joint {
                name: nodes[index].name().unwrap_or_default().to_owned(),
                parent: above.and_then(|n| joint_of[n]),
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
    Skeleton::new(joints).map_err(|e| e.message)
}
