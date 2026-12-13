//! How much of the lit shader a driver compiles per pipeline (#563). Every lit pipeline's
//! fragment stage carries every material path of `lit.wgsl`, branched on the material's uniform,
//! and drivers inline each call whole: a function called from eight sites is compiled eight
//! times. Hex tiling per layer (#550) called the layer read, and with it the hex read's copies,
//! from eight sites, and NVIDIA compiled each lit pipeline 40–50 % longer, whether or not a
//! material used it. These tests count what the stages inline, as the driver would, and keep the
//! layered blend's share of it small.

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
/// inlines: before #563 it was a third of `lit_fs` (11 056 of 32 177 expressions), now an eighth
/// (2 987 of 24 108). The SSAO prepass's stage (#232) shades no light, so the blend is most of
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
