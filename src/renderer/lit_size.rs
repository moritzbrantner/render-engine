//! How much of the lit shader a driver compiles per pipeline (#563). Every lit pipeline's
//! fragment stage carries every material path of `lit.wgsl`, branched on the material's uniform,
//! and drivers inline each call whole: a function called from eight sites is compiled eight
//! times. Hex tiling per layer (#550) called the layer read, and with it the hex read's copies,
//! from eight sites, and NVIDIA compiled each lit pipeline 40–50 % longer, whether or not a
//! material used it. These tests count what the stages inline, as the driver would, and keep the
//! layered blend's share of it small, and the lighting at one copy.

use super::pipelines::lit_source;
use naga::{Block, Function, Handle, Module, Statement};
use std::collections::HashMap;

/// The lit module as the pipelines compile it.
fn lit_module() -> Module {
    let source = lit_source(include_str!("../shaders/lit.wgsl"));
    naga::front::wgsl::parse_str(&source).expect("lit.wgsl parses")
}

/// The calls a block makes, nested blocks included.
fn calls(block: &Block, out: &mut Vec<Handle<Function>>) {
    for statement in block.iter() {
        match statement {
            Statement::Call { function, .. } => out.push(*function),
            Statement::Block(b) => calls(b, out),
            Statement::If { accept, reject, .. } => {
                calls(accept, out);
                calls(reject, out);
            }
            Statement::Switch { cases, .. } => cases.iter().for_each(|c| calls(&c.body, out)),
            Statement::Loop {
                body, continuing, ..
            } => {
                calls(body, out);
                calls(continuing, out);
            }
            _ => {}
        }
    }
}

/// Inlined sizes: a function's expressions, plus its callees' inlined sizes once per call site.
struct Sizes<'m> {
    module: &'m Module,
    memo: HashMap<Handle<Function>, usize>,
}

impl Sizes<'_> {
    fn of(&mut self, function: &Function) -> usize {
        let mut sites = Vec::new();
        calls(&function.body, &mut sites);
        function.expressions.len() + sites.into_iter().map(|f| self.handle(f)).sum::<usize>()
    }

    fn handle(&mut self, handle: Handle<Function>) -> usize {
        if let Some(&size) = self.memo.get(&handle) {
            return size;
        }
        let size = self.of(&self.module.functions[handle]);
        self.memo.insert(handle, size);
        size
    }

    fn named(&mut self, name: &str) -> usize {
        let (handle, _) = self
            .module
            .functions
            .iter()
            .find(|(_, f)| f.name.as_deref() == Some(name))
            .unwrap_or_else(|| panic!("lit.wgsl has no `{name}`"));
        self.handle(handle)
    }

    fn entry(&mut self, name: &str) -> usize {
        let entry = self
            .module
            .entry_points
            .iter()
            .find(|e| e.name == name)
            .unwrap_or_else(|| panic!("lit.wgsl has no entry point `{name}`"));
        self.of(&entry.function)
    }
}

/// Call sites of the function named `name` in the whole module.
fn sites_of(module: &Module, name: &str) -> usize {
    let mut all = Vec::new();
    for (_, f) in module.functions.iter() {
        calls(&f.body, &mut all);
    }
    for e in &module.entry_points {
        calls(&e.function.body, &mut all);
    }
    all.into_iter()
        .filter(|h| module.functions[*h].name.as_deref() == Some(name))
        .count()
}

/// The layered blend reads each layer from one site, a loop on the layer count (#563), so the
/// plain and hex reads are compiled once per pipeline, not once per layer.
#[test]
fn layered_blend_reads_layers_from_one_site() {
    let module = lit_module();
    assert_eq!(sites_of(&module, "add_layer"), 1);
    assert_eq!(sites_of(&module, "layer_hex"), 1);
    assert_eq!(sites_of(&module, "layer_color"), 1);
    assert_eq!(sites_of(&module, "layer_normal"), 1);
}

/// The layered blend, hex tiling included, stays a small part of what each main-pass lit stage
/// inlines: before #563 it was a third of `lit_fs` (11 056 of 32 177 expressions), after it an
/// eighth, and a fifth since the lighting around it is compiled once (2 987 of 16 029). The SSAO prepass's stage (#232) shades no light, so the blend is most of
/// what it does; it is printed, not bounded.
#[test]
fn layered_blend_is_a_small_part_of_each_lit_stage() {
    let module = lit_module();
    let mut sizes = Sizes {
        module: &module,
        memo: HashMap::new(),
    };
    let layered = sizes.named("sample_material_layered");
    for (entry, bounded) in [
        ("lit_fs", true),
        ("lit_depth_offset_fs", true),
        ("lit_masked_fs", true),
        ("lit_coverage_fs", true),
        ("prepass_fs", false),
    ] {
        let total = sizes.entry(entry);
        let share = layered as f64 / total as f64;
        println!("{entry}: {total} inlined expressions, the layered blend {layered} ({share:.2})");
        assert!(
            !bounded || share < 0.2,
            "{entry}: the layered blend is {share:.2} of what it inlines ({layered} of {total})"
        );
    }
}

/// How often each function is inlined into `entry`: once per path of calls that reaches it.
fn copies(module: &Module, entry: &str) -> HashMap<String, usize> {
    fn walk(module: &Module, function: &Function, out: &mut HashMap<String, usize>) {
        let mut sites = Vec::new();
        calls(&function.body, &mut sites);
        for site in sites {
            let callee = &module.functions[site];
            *out.entry(callee.name.clone().unwrap_or_default())
                .or_default() += 1;
            walk(module, callee, out);
        }
    }
    let entry = module
        .entry_points
        .iter()
        .find(|e| e.name == entry)
        .unwrap_or_else(|| panic!("no entry point `{entry}`"));
    let mut out = HashMap::new();
    walk(module, &entry.function, &mut out);
    out
}

/// A lit stage compiles its lighting once: every light, lobe, shadow filter and fog comes from
/// one site, a loop where there are several. Before, a terrain pipeline held 9 copies of the
/// directional light and 10 of the shadow filter, and a masked one the whole lighting twice
/// (impostors and cards), which NVIDIA took 4.4 s and 9.7 s to compile instead of 2.9 s and
/// 3.1 s (`docs/consumer-integration.md`, "What a lit pipeline costs to compile").
#[test]
fn each_lit_stage_compiles_its_lighting_once() {
    let clustered = super::clustered::clustered_shader(false, false);
    for (path, lit) in [
        ("per fragment", include_str!("../shaders/lit.wgsl")),
        ("clustered", clustered.as_str()),
    ] {
        let source = super::taa::motion_source(&lit_source(lit));
        let module = naga::front::wgsl::parse_str(&source).expect("the motion module parses");
        for entry in ["lit_motion_fs", "lit_masked_fs", "lit_coverage_fs"] {
            let copies = copies(&module, entry);
            let masked = usize::from(entry != "lit_motion_fs");
            for (name, most) in [
                ("shade", 1),
                ("lit_radiance", 1),
                ("point_light", 1),
                ("fetch_point_shadow", 1),
                ("fetch_spot_shadow", 1),
                // The light loop's, and the sun and moon scattered in by water (blended pipelines alone).
                ("directional_light", 3),
                // The light loop's and the fog's glow; impostors look theirs up before.
                ("sun_shadow", 2 + masked),
                ("sample_cascade", 2 + masked),
                ("environment_map_light", 1),
                ("apply_fog_over", 1),
                ("height_fog_depth_along", 1),
                ("apply_wear", 1),
            ] {
                let n = copies.get(name).copied().unwrap_or(0);
                assert!(n > 0, "{path} {entry}: no `{name}`; rename it here too");
                assert!(
                    n <= most,
                    "{path} {entry}: {n} copies of `{name}`, at most {most}"
                );
            }
        }
    }
}
