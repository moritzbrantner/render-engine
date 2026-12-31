//! Materials as three-lighting's parameters: a [`StandardMaterial`] as `LitMaterialParameters`
//! and a [`WaterMaterial`] as `WaterParameters`, field for field (both mirror the engine's), with
//! each texture as `{"$texture": id}` for the page to resolve.

use super::json::{J, obj};
use crate::{
    impostor::ImpostorLayout,
    layered::{
        Aspect, Cavity, Cover, LayerChannel, LayerMasks, LayerProjection, LayeredSurface,
        SurfaceLayer,
    },
    material::{
        AlphaMode, BackFaceNormals, Channel, FlowSpace, HexRotation, HexWeight, MacroVariation,
        Mapping, NormalMapSpace, ParallaxMappingMethod, Sampler, StandardMaterial, Stochastic,
        SurfaceMask, TextureData, UvChannel, WaterMaterial, WearKind,
    },
    wind::WindWeights,
    world::TextureId,
};

/// A texture reference, resolved by the page to the texture it mirrors.
fn texture(id: Option<TextureId>, ids: &dyn Fn(TextureId) -> u32) -> J {
    id.map_or(J::Null, |id| obj! { "$texture" => ids(id) })
}

fn channel(c: UvChannel) -> &'static str {
    match c {
        UvChannel::Uv0 => "uv0",
        UvChannel::Uv1 => "uv1",
    }
}

fn rgba(c: Channel) -> &'static str {
    match c {
        Channel::R => "r",
        Channel::G => "g",
        Channel::B => "b",
        Channel::A => "a",
    }
}

fn surface_mask(m: SurfaceMask) -> J {
    match m {
        SurfaceMask::None => J::Null,
        SurfaceMask::Texture(c) => J::Str(format!("texture.{}", rgba(c))),
        SurfaceMask::VertexColor(c) => J::Str(format!("vertexColor.{}", rgba(c))),
    }
}

/// `LitMaterialParameters` for `m`. Parameters three-lighting would default to the same value
/// are written too, so the page builds exactly the material the engine draws.
pub(crate) fn lit(m: &StandardMaterial, ids: &dyn Fn(TextureId) -> u32) -> J {
    let tex = |id| texture(id, ids);
    let J::Obj(mut fields) = (obj! {
        "baseColor" => m.base_color.truncate(),
        "alpha" => m.base_color.w,
        "metallic" => m.metallic,
        "perceptualRoughness" => m.perceptual_roughness,
        "reflectance" => m.reflectance,
        "emissive" => m.emissive,
        "baseColorTexture" => tex(m.base_color_texture),
        "emissiveTexture" => tex(m.emissive_texture),
        "metallicRoughnessTexture" => tex(m.metallic_roughness_texture),
        "normalMapTexture" => tex(m.normal_map_texture),
        "occlusionTexture" => tex(m.occlusion_texture),
        "baseColorChannel" => channel(m.base_color_channel),
        "emissiveChannel" => channel(m.emissive_channel),
        "metallicRoughnessChannel" => channel(m.metallic_roughness_channel),
        "normalMapChannel" => channel(m.normal_map_channel),
        "occlusionChannel" => channel(m.occlusion_channel),
        "normalMapSpace" => match m.normal_map_space {
            NormalMapSpace::Tangent => "tangent",
            NormalMapSpace::Object => "object",
        },
        "bakedOcclusion" => m.baked_occlusion.map(|b| obj! {
            "microShadowing" => b.micro_shadowing,
            "specularOcclusion" => b.specular_occlusion,
        }),
        "depthMap" => tex(m.depth_map),
        "depthMapChannel" => channel(m.depth_map_channel),
        "parallaxDepthScale" => m.parallax_depth_scale,
        "parallaxMappingMethod" => match m.parallax_mapping_method {
            ParallaxMappingMethod::Occlusion => "occlusion",
            ParallaxMappingMethod::Relief { .. } => "relief",
        },
        "maxParallaxLayerCount" => m.max_parallax_layer_count,
        "parallaxFade" => m.parallax_fade.map(|f| obj! { "start" => f.start, "end" => f.end }),
        "parallaxDepthOffset" => m.parallax_depth_offset,
        "alphaMode" => match m.alpha_mode {
            AlphaMode::Opaque => "opaque",
            AlphaMode::Mask(_) => "mask",
            AlphaMode::Blend => "blend",
            AlphaMode::AlphaToCoverage => "alphaToCoverage",
        },
        "alphaCutoff" => match m.alpha_mode {
            AlphaMode::Mask(cutoff) => cutoff,
            _ => 0.5,
        },
        "blendShadowAlphaCutoff" => m.blend_shadow_alpha_cutoff,
        "depthBias" => obj! {
            // Exact up to 2^24 steps.
            "constant" => m.depth_bias.constant as f32,
            "slopeScale" => m.depth_bias.slope_scale,
        },
        "doubleSided" => m.double_sided,
        "backFaceNormals" => match m.back_face_normals {
            BackFaceNormals::Flip => "flip",
            BackFaceNormals::Keep => "keep",
            BackFaceNormals::Mirror => "mirror",
        },
        "unlit" => m.unlit,
        "wear" => m.wear.map(|w| obj! {
            "mask" => tex(Some(w.mask)),
            "kind" => match w.kind {
                WearKind::Plaster => "plaster",
                WearKind::Wood => "wood",
                WearKind::Stone => "stone",
                WearKind::Roof => "roof",
            },
            "amount" => w.amount,
        }),
        "sampling" => m.sampling.map(|s| sampling(&s)),
        "specularAntiAliasing" => m.specular_anti_aliasing.map(|s| obj! {
            "variance" => s.variance,
            "threshold" => s.threshold,
        }),
        "wind" => m.wind.map(|w| obj! {
            "sway" => w.sway,
            "height" => w.height,
            "branch" => w.branch,
            "flutter" => w.flutter,
            "weights" => match w.weights {
                WindWeights::Height => "height",
                WindWeights::VertexColor => "vertexColor",
                WindWeights::Attribute => "attribute",
            },
        }),
        "translucency" => m.translucency.map(|t| obj! {
            "diffuseTransmission" => t.diffuse_transmission,
            "thickness" => t.thickness,
            "forwardScatter" => t.forward_scatter,
            "forwardScatterExponent" => t.forward_scatter_exponent,
        }),
        "cardFade" => m.card_fade.map(|f| obj! { "start" => f.start, "end" => f.end }),
        "detailNormal" => m.detail_normal.map(|d| obj! {
            "texture" => tex(Some(d.texture)),
            "uvScale" => d.uv_scale,
            "strength" => d.strength,
            "fadeStart" => d.fade_start,
            "fadeEnd" => d.fade_end,
        }),
        "moss" => m.moss.map(|s| obj! {
            "color" => s.color,
            "perceptualRoughness" => s.perceptual_roughness,
            "amount" => s.amount,
            "facing" => s.facing,
            "softness" => s.softness,
            "flatten" => s.flatten,
            "mask" => surface_mask(s.mask),
        }),
        "wetness" => m.wetness.map(|w| obj! {
            "amount" => w.amount,
            "darkening" => w.darkening,
            "perceptualRoughness" => w.perceptual_roughness,
            "mask" => surface_mask(w.mask),
            "height" => w.height.map(|h| obj! { "level" => h.level, "fade" => h.fade }),
        }),
        "surfaceMaskTexture" => tex(m.surface_mask_texture),
        "surfaceMaskChannel" => channel(m.surface_mask_channel),
        "foliageVolume" => m.foliage_volume.map(|v| obj! {
            "centre" => v.centre,
            "radii" => v.radii,
            "nearShare" => v.near_share,
            "farShare" => v.far_share,
            "far" => v.far,
            "interiorShade" => v.interior_shade,
            "density" => v.density,
            "selfShadow" => v.self_shadow,
            "sheen" => v.sheen,
            "sheenRoughness" => v.sheen_roughness,
        }),
        "impostor" => m.impostor.map(|i| obj! {
            "layout" => match i.layout {
                ImpostorLayout::HemiOctahedral => "hemi-octahedral",
                ImpostorLayout::Octahedral => "octahedral",
            },
            "frames" => i.frames,
            "center" => i.center,
            "radius" => i.radius,
            "depthRange" => i.depth_range,
        }),
        "layered" => m.layered.as_ref().map(|l| layered(l, ids)),
    }) else {
        unreachable!("obj! writes an object")
    };
    if let ParallaxMappingMethod::Relief { max_steps } = m.parallax_mapping_method {
        fields.push(("maxReliefMappingSearchSteps", max_steps.into()));
    }
    J::Obj(fields)
}

/// Hex tiling as three-lighting's `hex` (`null` without), a sampling's or a layer's (#550).
fn hex(s: Stochastic) -> J {
    match s {
        Stochastic::None => J::Null,
        Stochastic::Hex(h) => obj! {
            "scale" => h.scale,
            "rotation" => match h.rotation {
                HexRotation::Free => "free",
                HexRotation::Flip => "flip",
                HexRotation::None => "none",
            },
            "weight" => match h.weight {
                HexWeight::Luminance => "luminance",
                HexWeight::HeightAlpha => "heightAlpha",
            },
            "exponent" => h.exponent,
            "contrast" => h.contrast,
            "skipBelow" => h.skip_below,
            "seed" => h.seed,
        },
    }
}

fn sampling(s: &crate::material::Sampling) -> J {
    let axis = |a: crate::material::Axis| match a {
        crate::material::Axis::X => "x",
        crate::material::Axis::Y => "y",
        crate::material::Axis::Z => "z",
    };
    let J::Obj(mut fields) = (match s.mapping {
        Mapping::Uv0 => obj! { "mapping" => "uv0" },
        Mapping::WorldPlanar {
            up,
            metres_per_tile,
        } => {
            obj! { "mapping" => "worldPlanar", "up" => axis(up), "metresPerTile" => metres_per_tile }
        }
        Mapping::Triplanar {
            metres_per_tile,
            sharpness,
            skip_below,
        } => obj! {
            "mapping" => "triplanar",
            "metresPerTile" => metres_per_tile,
            "sharpness" => sharpness,
            "skipBelow" => skip_below,
        },
    }) else {
        unreachable!("obj! writes an object")
    };
    fields.push(("hex", hex(s.stochastic)));
    fields.push((
        "macro",
        match s.macro_variation {
            MacroVariation::None => J::Null,
            MacroVariation::Noise { scale_m, strength } => {
                obj! { "scaleM" => scale_m, "strength" => strength }
            }
        },
    ));
    J::Obj(fields)
}

fn layer_channel(c: LayerChannel) -> &'static str {
    match c {
        LayerChannel::R => "r",
        LayerChannel::G => "g",
        LayerChannel::B => "b",
        LayerChannel::A => "a",
        LayerChannel::R1 => "r1",
        LayerChannel::G1 => "g1",
        LayerChannel::B1 => "b1",
        LayerChannel::A1 => "a1",
    }
}

fn layered(l: &LayeredSurface, ids: &dyn Fn(TextureId) -> u32) -> J {
    // A layer names its colour and normal map by their layers in the library's arrays.
    let layer = |s: &SurfaceLayer| {
        obj! {
            "color" => s.color,
            "normal" => s.normal,
            "metresPerTile" => s.metres_per_tile,
            "perceptualRoughness" => s.perceptual_roughness,
            "normalStrength" => s.normal_strength,
            "hex" => hex(s.stochastic),
        }
    };
    let cover = |c: &Cover| {
        obj! {
            "mask" => c.mask.map(layer_channel),
            "threshold" => c.threshold.map(|t| obj! { "start" => t.start, "width" => t.width }),
            "amount" => c.amount,
            "slope" => c.slope.map(|s| obj! { "facing" => s.facing, "softness" => s.softness }),
            "aspect" => c.aspect.map(|a: Aspect| obj! {
                "direction" => a.direction,
                "facing" => a.facing,
                "softness" => a.softness,
            }),
        }
    };
    obj! {
        "library" => obj! {
            "colors" => texture(Some(l.library.colors), ids),
            "normals" => texture(l.library.normals, ids),
        },
        "base" => layer(&l.base),
        "overlays" => l
            .overlays
            .iter()
            .map(|o| o.as_ref().map_or(J::Null, |o| obj! { "layer" => layer(&o.layer), "cover" => cover(&o.cover) }))
            .collect::<Vec<_>>(),
        "masks" => match l.masks {
            LayerMasks::Attribute => "attribute",
            LayerMasks::Texture { .. } => "texture",
        },
        "secondMask" => match l.masks {
            LayerMasks::Texture { second } => texture(second, ids),
            LayerMasks::Attribute => J::Null,
        },
        "cavity" => l.cavity.map(|c: Cavity| obj! {
            "mask" => layer_channel(c.mask),
            "strength" => c.strength,
            "color" => c.color,
        }),
        "projection" => match l.projection {
            LayerProjection::Object => "object",
            LayerProjection::World => "world",
        },
        "sharpness" => l.sharpness,
        "skipBelow" => l.skip_below,
    }
}

/// `WaterParameters` for `w`.
pub(crate) fn water(w: &WaterMaterial) -> J {
    obj! {
        "absorption" => w.absorption,
        "scattering" => w.scattering,
        "flow" => w.flow,
        "flowSpace" => match w.flow_space {
            FlowSpace::World => "world",
            FlowSpace::Uv => "uv",
        },
        "rippleScale" => w.ripple_scale,
        "rippleStrength" => w.ripple_strength,
        "rippleDrift" => w.ripple_drift,
        "perceptualRoughness" => w.perceptual_roughness,
        "refraction" => w.refraction,
        "fallbackDepth" => w.fallback_depth,
        "waves" => w.waves,
        "waveLength" => w.wave_length,
        "waveDirection" => w.wave_direction,
        "foam" => w.foam,
        "foamDepth" => w.foam_depth,
        "foamWidth" => w.foam_width,
        "caustics" => w.caustics,
        "causticScale" => w.caustic_scale,
        "vertexInputs" => w.vertex_inputs,
        "glow" => w.glow,
        "vertexThickness" => w.vertex_thickness,
        "bubbles" => w.bubbles,
        "bubbleSize" => w.bubble_size,
        "marbling" => w.marbling,
        "sheen" => w.sheen,
        "doubleSided" => w.double_sided,
    }
}

/// A sampler as three-lighting's `Sampler`.
pub(crate) fn sampler(s: &Sampler) -> J {
    let address = |a: wgpu::AddressMode| match a {
        wgpu::AddressMode::Repeat => "repeat",
        wgpu::AddressMode::MirrorRepeat => "mirrorRepeat",
        _ => "clampToEdge",
    };
    let filter = |f: wgpu::FilterMode| match f {
        wgpu::FilterMode::Nearest => "nearest",
        wgpu::FilterMode::Linear => "linear",
    };
    obj! {
        "addressModeU" => address(s.address_mode_u),
        "addressModeV" => address(s.address_mode_v),
        "magFilter" => filter(s.mag_filter),
        "minFilter" => filter(s.min_filter),
        "mipmapFilter" => match s.mipmap_filter {
            wgpu::MipmapFilterMode::Nearest => "nearest",
            wgpu::MipmapFilterMode::Linear => "linear",
        },
        "anisotropyClamp" => s.anisotropy_clamp,
    }
}

/// A texture's format as the page names it: `rgba8unorm`, `rgba8unorm-srgb`, `bc7-rgba-unorm`,
/// `bc7-rgba-unorm-srgb` (WebGPU's names), or wgpu's for others, which the page refuses.
pub(crate) fn format(t: &TextureData) -> String {
    match t.format {
        wgpu::TextureFormat::Rgba8Unorm => "rgba8unorm".into(),
        wgpu::TextureFormat::Rgba8UnormSrgb => "rgba8unorm-srgb".into(),
        wgpu::TextureFormat::Bc7RgbaUnorm => "bc7-rgba-unorm".into(),
        wgpu::TextureFormat::Bc7RgbaUnormSrgb => "bc7-rgba-unorm-srgb".into(),
        other => format!("{other:?}"),
    }
}
