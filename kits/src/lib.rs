//! asset-tooling's kits for render-engine (#347): one reader for every consumer, so a kit
//! convention is ported once.
//!
//! A kit is a rolling release of asset-tooling (`docs/kit-standard.md` there): `manifest.json`
//! lists every entry (`key`) in its variants (`default`, `lod1`, …, `lod2.baked`), each a glTF
//! scene with external buffers and KTX2 (Basis Universal) or PNG textures under `resources/`,
//! and one entry carries the kit's descriptor as an attachment. This crate reads them into
//! render-engine's types:
//!
//! - [`Kit`]: the manifest and the descriptor, over any [`Files`] (bytes by kit-relative path:
//!   [`Dir`] natively, what a page fetched in the browser); its entries' [`Piece`]s (bounds, kind,
//!   individual, crown, maximum distance, baked levels, surface detail), and the individuals of
//!   a species.
//! - [`scene`]: a glTF scene into [`MeshData`](render_engine::mesh::MeshData) and a
//!   [`KitMaterial`](scene::KitMaterial) (a [`StandardMaterial`](render_engine::material::StandardMaterial)
//!   and the textures it names), with the kits' conventions: `_WIND`, `TEXCOORD_1` and each
//!   texture's `texCoord`, `extras.normalMapSpace: "object"`, `KHR_texture_basisu`,
//!   `KHR_materials_emissive_strength`, `KHR_materials_unlit`, tangents from the file or
//!   MikkTSpace.
//!   A glTF skin becomes a [`Skeleton`] and the animations that move it [`Clip`]s
//!   ([`scene::Skin`]), of `render-engine-animation`, which plays and blends them (#667, #668).
//! - [`texture`]: KTX2 transcoded to RGBA8 or BC7 with its own mips, PNG box-filtered into a mip
//!   chain.
//! - [`lod`]: the LOD chain (`lodChain`, else `lods`) with its tiers, switch distances, maximum
//!   distance and baked variants.
//! - [`Loader`]: all of it in a [`World`](render_engine::world::World): textures uploaded once,
//!   models, LOD models linked level to level, with shadow proxies from the hull.
//! - [`layered`]: a layered kit's `surface` block and shared library into a
//!   [`LayeredSurface`](render_engine::layered::LayeredSurface) (#393), `_SURFACE_MASK` into
//!   [`MeshData::surface_mask`](render_engine::mesh::MeshData::surface_mask).
//! - [`dress`]: a humanoid body in garments of the garment library, as one model
//!   ([`Loader::dressed`]); its clips from the body kit's own entries ([`Kit::clips`]).
//! - [`presets`] and [`surface`]: the treatments that need kit data (the trees' foliage and bark,
//!   the descriptor's surface detail, the `surface-detail` set). Those that need none are plain
//!   `StandardMaterial` constructors in the engine (`foliage_card`, `bark`, `baked_level`).
//!
//! three-lighting's `kits` module reads the same descriptors the same way; both are checked
//! against `kits/tests/fixtures/` (`kits/tests/fixture.rs`, `packages/three-lighting/kits.test.js`).

#[cfg(test)]
#[path = "../../tests/work/evidence.rs"]
mod evidence;

pub mod dress;
mod error;
mod files;
mod kit;
pub mod layered;
mod load;
pub mod lod;
pub mod presets;
pub mod scene;
mod skin;
pub mod surface;
pub mod texture;

pub use error::Error;
pub use files::{Dir, Files, FromFn};
pub use kit::{Crown, Kit, Piece};
pub use load::{Loader, LodModel, Model, ModelPart, ModelSkin};
pub use render_engine_animation::{Clip, Joint, Skeleton, Transform};
