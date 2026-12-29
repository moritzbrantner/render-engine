use crate::scenarios::{self, Scenario};

/// A lighting scenario of `scenarios::all()` by name, built on demand (`scenarios::all()` would
/// build every one, glTF content included).
pub fn find(name: &str) -> Option<Scenario> {
    match name {
        "sun_shadows" => return Some(scenarios::sun_shadows()),
        "camera_roll" => return Some(scenarios::camera_roll()),
        "sun_cascades" => return Some(scenarios::sun_cascades()),
        "many_instances" => return Some(scenarios::many_instances()),
        "many_lights" => return Some(scenarios::many_lights()),
        "textured_props" => return Some(scenarios::textured_props()),
        // Both load the material board, which only they get from the page.
        "procedural_materials" | "procedural_materials_low_sun" => {
            return scenarios::procedural_materials()
                .into_iter()
                .find(|s| s.name == name);
        }
        "anisotropic_ground" => return Some(scenarios::anisotropic_ground()),
        "baked_maps_uv1" => return Some(scenarios::baked_maps_uv1()),
        "tangent_handedness" => return Some(scenarios::tangent_handedness()),
        "parallax_mapping" | "parallax_occlusion" => {
            return scenarios::parallax_mapping()
                .into_iter()
                .find(|s| s.name == name);
        }
        "skinned_figure" => return Some(scenarios::skinned_figure()),
        "hud_overlay" => return Some(scenarios::hud_overlay()),
        "hud_overlay_shapes" => return Some(scenarios::hud_overlay_shapes()),
        "alpha_to_coverage_grass" => return Some(scenarios::alpha_to_coverage_grass()),
        "decal_road" => return Some(scenarios::decal_road()),
        "irradiance_room" => return Some(scenarios::irradiance_room()),
        "taa_tufts" => return Some(scenarios::taa_tufts()),
        _ => {}
    }
    let mut all = Vec::new();
    all.extend(scenarios::tonemap_range());
    all.extend(scenarios::color_grading());
    all.extend(scenarios::ibl_materials());
    all.extend(scenarios::fog_modes());
    all.extend(scenarios::point_spot());
    all.extend(scenarios::sky_day_cycle());
    all.extend(scenarios::bloom());
    all.extend(scenarios::ssao());
    all.extend(scenarios::foliage_cards());
    all.push(scenarios::foliage_translucency());
    all.into_iter().find(|s| s.name == name)
}

/// The quaternius props of `textured_props` (`assets/props/`).
const PROPS: &[&str] = &[
    "props/Anvil.gltf",
    "props/Anvil.bin",
    "props/Cauldron.gltf",
    "props/Cauldron.bin",
    "props/FarmCrate_Empty.gltf",
    "props/FarmCrate_Empty.bin",
    "props/Bush_Common.gltf",
    "props/Bush_Common.bin",
    "props/textures/Leaves_TwistedTree_C.png",
    "props/textures/T_Trim_Furniture_BaseColor.png",
    "props/textures/T_Trim_Furniture_Normal.png",
    "props/textures/T_Trim_Furniture_ORM.png",
    "props/textures/T_Trim_Metal_BaseColor.png",
    "props/textures/T_Trim_Metal_Normal.png",
    "props/textures/T_Trim_Metal_ORM.png",
];

/// The rigged figure of `skinned_figure` (`assets/figure/`).
const FIGURE: &[&str] = &[
    "figure/Superhero_Male.gltf",
    "figure/Superhero_Male.bin",
    "figure/textures/T_Superhero_Male_Dark.png",
    "figure/textures/T_Superhero_Male_Normal.png",
    "figure/textures/T_Superhero_Male_Roughness.png",
];

/// The procedural material board of `procedural_materials` (`assets/materials/`).
const MATERIALS: &[&str] = &[
    "materials/showcase.gltf",
    "materials/showcase.bin",
    "materials/textures/cloth.linen.baseColor.png",
    "materials/textures/cloth.linen.normal.png",
    "materials/textures/cloth.linen.orm.png",
    "materials/textures/cloth.wool.baseColor.png",
    "materials/textures/cloth.wool.normal.png",
    "materials/textures/cloth.wool.orm.png",
    "materials/textures/stone.cobble.baseColor.png",
    "materials/textures/stone.cobble.normal.png",
    "materials/textures/stone.cobble.orm.png",
    "materials/textures/stone.rock.baseColor.png",
    "materials/textures/stone.rock.normal.png",
    "materials/textures/stone.rock.orm.png",
    "materials/textures/wood.bark.oak.baseColor.png",
    "materials/textures/wood.bark.oak.normal.png",
    "materials/textures/wood.bark.oak.orm.png",
    "materials/textures/wood.planks.oak.baseColor.png",
    "materials/textures/wood.planks.oak.normal.png",
    "materials/textures/wood.planks.oak.orm.png",
];

/// The bricks of `parallax_mapping` and `parallax_occlusion` (`assets/parallax/`, #362).
const PARALLAX: &[&str] = &[
    "parallax/bricks.baseColor.png",
    "parallax/bricks.orm.png",
    "parallax/bricks.normal.png",
    "parallax/bricks.depth.png",
];

/// The files under `assets/` a scenario reads (`content::asset`): the page fetches them and
/// hands them to the wasm before building it, since the engine and the wasm read no files.
pub fn files(name: &str) -> Vec<&'static str> {
    match name {
        "textured_props" => PROPS.to_vec(),
        // It reuses `textured_props`' scene, which loads the props.
        "skinned_figure" => [PROPS, FIGURE].concat(),
        "procedural_materials" | "procedural_materials_low_sun" => MATERIALS.to_vec(),
        "anisotropic_ground" => vec![
            "materials/textures/stone.cobble.baseColor.png",
            "materials/textures/stone.cobble.normal.png",
        ],
        "baked_maps_uv1" => vec![
            "materials/textures/stone.rock.baseColor.png",
            "materials/textures/stone.rock.orm.png",
        ],
        "parallax_mapping" | "parallax_occlusion" => PARALLAX.to_vec(),
        _ => Vec::new(),
    }
}
