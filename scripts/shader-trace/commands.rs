//! Read a single device's wgpu command trace and report submitted shader entry points.
use std::{
    collections::{BTreeMap, HashMap},
    path::Path,
};
use wgpu_core::{
    command::{Command, ComputeCommand, PointerReferences, RenderCommand},
    device::trace::{Action, Data},
    pipeline::RenderPipelineVertexProcessor,
};

type Stage = (String, &'static str, Option<String>);

fn collect_calls(
    block: &naga::Block,
    module: &naga::Module,
    found: &mut std::collections::BTreeSet<naga::Handle<naga::Function>>,
) {
    use naga::Statement;
    for statement in block.iter() {
        match statement {
            Statement::Call { function, .. } if found.insert(*function) => {
                collect_calls(&module.functions[*function].body, module, found);
            }
            Statement::Block(body) => collect_calls(body, module, found),
            Statement::If { accept, reject, .. } => {
                collect_calls(accept, module, found);
                collect_calls(reject, module, found);
            }
            Statement::Switch { cases, .. } => {
                for case in cases {
                    collect_calls(&case.body, module, found);
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                collect_calls(body, module, found);
                collect_calls(continuing, module, found);
            }
            _ => (),
        }
    }
}

fn draw_kind(command: &RenderCommand<PointerReferences>) -> Option<&'static str> {
    match command {
        RenderCommand::Draw {
            vertex_count,
            instance_count,
            ..
        } if *vertex_count > 0 && *instance_count > 0 => Some("draw"),
        RenderCommand::DrawIndexed {
            index_count,
            instance_count,
            ..
        } if *index_count > 0 && *instance_count > 0 => Some("draw-indexed"),
        RenderCommand::DrawIndirect { count, .. } if *count > 0 => Some("draw-indirect"),
        RenderCommand::MultiDrawIndirectCount { max_count, .. } if *max_count > 0 => {
            Some("draw-indirect")
        }
        _ => None,
    }
}

type Observations = BTreeMap<(Stage, &'static str), usize>;

fn submitted_stages(
    actions: Vec<Action<'_, PointerReferences>>,
) -> Result<Observations, Box<dyn std::error::Error>> {
    let mut modules = HashMap::new();
    let mut render = HashMap::new();
    let mut compute = HashMap::new();
    let mut observations = Observations::new();
    for action in actions {
        match action {
            Action::CreateShaderModule {
                id,
                data: Data::File(file),
                ..
            } => {
                modules.insert(id, file);
            }
            Action::CreateGeneralRenderPipeline { id, desc } => {
                let RenderPipelineVertexProcessor::Vertex(vertex) = desc.vertex else {
                    return Err("unsupported mesh shader pipeline".into());
                };
                let mut stages = vec![(
                    modules
                        .get(&vertex.stage.module)
                        .ok_or("missing vertex shader source")?
                        .clone(),
                    "vertex",
                    vertex.stage.entry_point.map(|s| s.into_owned()),
                )];
                if let Some(fragment) = desc.fragment {
                    stages.push((
                        modules
                            .get(&fragment.stage.module)
                            .ok_or("missing fragment shader source")?
                            .clone(),
                        "fragment",
                        fragment.stage.entry_point.map(|s| s.into_owned()),
                    ));
                }
                render.insert(id, stages);
            }
            Action::CreateComputePipeline { id, desc } => {
                compute.insert(
                    id,
                    (
                        modules
                            .get(&desc.stage.module)
                            .ok_or("missing compute shader source")?
                            .clone(),
                        "compute",
                        desc.stage.entry_point.map(|s| s.into_owned()),
                    ),
                );
            }
            Action::Submit(_, commands) => {
                for command in commands {
                    match command {
                        Command::RunRenderPass { pass, .. } => {
                            let mut active = None;
                            for c in pass.commands {
                                match c {
                                    RenderCommand::SetPipeline(id) => {
                                        active = Some(id);
                                        continue;
                                    }
                                    RenderCommand::ExecuteBundle(_) => {
                                        return Err("unsupported render bundle".into());
                                    }
                                    _ => (),
                                }
                                let Some(kind) = draw_kind(&c) else { continue };
                                for stage in render
                                    .get(&active.ok_or("draw without a pipeline")?)
                                    .ok_or("missing render pipeline")?
                                {
                                    *observations.entry((stage.clone(), kind)).or_default() += 1;
                                }
                            }
                        }
                        Command::RunComputePass { pass, .. } => {
                            let mut active = None;
                            for c in pass.commands {
                                let kind = match c {
                                    ComputeCommand::SetPipeline(id) => {
                                        active = Some(id);
                                        continue;
                                    }
                                    ComputeCommand::DispatchWorkgroups(groups)
                                        if !groups.contains(&0) =>
                                    {
                                        "dispatch"
                                    }
                                    ComputeCommand::DispatchWorkgroupsIndirect { .. } => {
                                        "dispatch-indirect"
                                    }
                                    _ => continue,
                                };
                                let stage = compute
                                    .get(&active.ok_or("dispatch without a pipeline")?)
                                    .ok_or("missing compute pipeline")?;
                                *observations.entry((stage.clone(), kind)).or_default() += 1;
                            }
                        }
                        _ => (),
                    }
                }
            }
            _ => (),
        }
    }
    Ok(observations)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args_os()
        .nth(1)
        .ok_or("expected device trace directory")?;
    let text = std::fs::read_to_string(Path::new(&dir).join("trace.ron"))?;
    let actions: Vec<Action<'_, PointerReferences>> = ron::from_str(&text)?;
    let mut parsed = HashMap::new();
    for (((file, stage, entry), kind), count) in submitted_stages(actions)? {
        if let std::collections::hash_map::Entry::Vacant(slot) = parsed.entry(file.clone()) {
            let code = std::fs::read_to_string(Path::new(&dir).join(&file))?;
            slot.insert(naga::front::wgsl::parse_str(&code).map_err(|e| e.emit_to_string(&code))?);
        }
        let module = &parsed[&file];
        let shader_stage = match stage {
            "compute" => naga::ShaderStage::Compute,
            "vertex" => naga::ShaderStage::Vertex,
            "fragment" => naga::ShaderStage::Fragment,
            _ => unreachable!(),
        };
        let mut candidates = module.entry_points.iter().filter(|p| {
            p.stage == shader_stage && entry.as_ref().is_none_or(|name| name == &p.name)
        });
        let ep = candidates
            .next()
            .ok_or("pipeline entry point missing from module")?;
        if candidates.next().is_some() {
            return Err("ambiguous implicit pipeline entry point".into());
        }
        let mut called = std::collections::BTreeSet::new();
        collect_calls(&ep.function.body, module, &mut called);
        let mut reachable = vec![ep.name.as_str()];
        for f in called {
            reachable.push(
                module.functions[f]
                    .name
                    .as_deref()
                    .ok_or("unnamed WGSL helper")?,
            );
        }
        println!(
            "{}",
            serde_json::json!({"module":file,"stage":stage,"entry":ep.name,"command":kind,"count":count,"reachable":reachable})
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_sized_direct_draws_do_not_observe_a_stage() {
        let draw = |vertex_count, instance_count| RenderCommand::Draw {
            vertex_count,
            instance_count,
            first_vertex: 0,
            first_instance: 0,
        };
        assert_eq!(draw_kind(&draw(3, 0)), None);
        assert_eq!(draw_kind(&draw(0, 2)), None);
        assert_eq!(draw_kind(&draw(3, 1)), Some("draw"));
    }

    #[test]
    fn submissions_follow_the_pipeline_bound_at_each_nonempty_dispatch() {
        let actions = ron::from_str(r#"[
            CreateShaderModule(id: PointerId(1), desc: (label: None, runtime_checks: (
                bounds_checks: true, force_loop_bounding: true, ray_query_initialization_tracking: true,
                task_shader_dispatch_tracking: true, mesh_shader_primitive_indices_clamp: true, int_div_checks: true
            )), data: File("compute.wgsl")),
            CreateComputePipeline(id: PointerId(2), desc: (label: None, layout: None, stage: (
                module: PointerId(1), entry_point: Some("first"), constants: {}, zero_initialize_workgroup_memory: true
            ), cache: None)),
            CreateComputePipeline(id: PointerId(3), desc: (label: None, layout: None, stage: (
                module: PointerId(1), entry_point: Some("second"), constants: {}, zero_initialize_workgroup_memory: true
            ), cache: None)),
            Submit(1, [RunComputePass(pass: (label: None, commands: [
                SetPipeline(PointerId(2)), DispatchWorkgroups((3, 0, 1)),
                SetPipeline(PointerId(3)), DispatchWorkgroups((1, 1, 1)), DispatchWorkgroups((2, 1, 1)),
                SetPipeline(PointerId(2))
            ], dynamic_offsets: [], string_data: [], immediates_data: []), timestamp_writes: None)])
        ]"#).unwrap();
        let observed = submitted_stages(actions).unwrap();
        let stage = ("compute.wgsl".into(), "compute", Some("second".into()));
        assert_eq!(observed, BTreeMap::from([((stage, "dispatch"), 2)]));
    }

    #[test]
    fn reachability_follows_nested_calls_and_leaves_uncalled_helpers_out() {
        let module = naga::front::wgsl::parse_str(
            "
            fn leaf() -> u32 { return 1u; }
            fn left() -> u32 { return leaf(); }
            fn right() -> u32 { return leaf(); }
            fn unused() -> u32 { return 2u; }
            @compute @workgroup_size(1) fn cs(@builtin(local_invocation_index) id: u32) {
                loop {
                    switch id { case 0u: { _ = left(); } default: { _ = right(); } }
                    break;
                }
            }",
        )
        .unwrap();
        let mut calls = Default::default();
        collect_calls(&module.entry_points[0].function.body, &module, &mut calls);
        let names: std::collections::BTreeSet<_> = calls
            .iter()
            .map(|&f| module.functions[f].name.as_deref().unwrap())
            .collect();
        assert_eq!(names, ["leaf", "left", "right"].into_iter().collect());
    }
}
