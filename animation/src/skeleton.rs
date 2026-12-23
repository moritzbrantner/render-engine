//! A skin's joints as plain data (#667): how they hang together, where they rest and their
//! inverse bind matrices, and from a pose of them the joint matrices the engine's
//! `World::set_skin` takes.

use glam::{Mat4, Quat, Vec3};
use std::fmt;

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

    /// Towards `other` by `share` in `0..=1`: rotations on the shorter arc.
    pub(crate) fn blended(&self, other: &Self, share: f32) -> Self {
        Self {
            translation: self.translation.lerp(other.translation, share),
            rotation: self.rotation.slerp(other.rotation, share).normalize(),
            scale: self.scale.lerp(other.scale, share),
        }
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

/// Why [`Skeleton::new`] refused its joints.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SkeletonError {
    /// `joint` hangs from `parent`, which is no joint.
    NoParent {
        joint: usize,
        parent: usize,
    },
    Circle,
}

impl fmt::Display for SkeletonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoParent { joint, parent } => {
                write!(f, "joint {joint} hangs from joint {parent}, which is none")
            }
            Self::Circle => write!(f, "its joints hang from each other in a circle"),
        }
    }
}

impl std::error::Error for SkeletonError {}

impl Skeleton {
    /// Fails where a joint's parent is no joint of `joints`, or is below it.
    pub fn new(joints: Vec<Joint>) -> Result<Self, SkeletonError> {
        let mut children = vec![Vec::new(); joints.len()];
        let mut order = Vec::with_capacity(joints.len());
        for (i, joint) in joints.iter().enumerate() {
            match joint.parent {
                None => order.push(i),
                Some(p) if p < joints.len() => children[p].push(i),
                Some(parent) => return Err(SkeletonError::NoParent { joint: i, parent }),
            }
        }
        let mut next = 0;
        while let Some(&i) = order.get(next) {
            order.append(&mut children[i]);
            next += 1;
        }
        if order.len() != joints.len() {
            return Err(SkeletonError::Circle);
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

    /// The palette of `pose`, one transform per joint in place of its [`Joint::rest`]: what the
    /// engine's `World::set_skin` takes. In the piece's frame, so the instance's
    /// `world_from_local` places the figure.
    ///
    /// # Panics
    ///
    /// If `pose` is not one transform per joint.
    pub fn palette(&self, pose: &[Transform]) -> Vec<Mat4> {
        let mut palette = Vec::new();
        self.palette_into(pose, &mut palette);
        palette
    }

    /// [`Skeleton::palette`] in place of what `palette` holds, for one kept from frame to frame.
    ///
    /// # Panics
    ///
    /// If `pose` is not one transform per joint.
    pub fn palette_into(&self, pose: &[Transform], palette: &mut Vec<Mat4>) {
        assert_eq!(pose.len(), self.joints.len(), "a transform per joint");
        palette.clear();
        palette.resize(pose.len(), Mat4::IDENTITY);
        for &i in &self.order {
            let joint = &self.joints[i];
            let parent = joint.parent.map_or(Mat4::IDENTITY, |p| palette[p]);
            palette[i] = parent * joint.base * pose[i].matrix();
        }
        for (matrix, joint) in palette.iter_mut().zip(&self.joints) {
            *matrix *= joint.inverse_bind;
        }
    }

    /// The palette at rest.
    pub fn rest_palette(&self) -> Vec<Mat4> {
        self.palette(&self.rest_pose())
    }
}
