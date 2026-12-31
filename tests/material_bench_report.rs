//! The committed procedural material benchmark (#213, `docs/material-bench.json`, recorded by
//! `scripts/material-bench.sh`) against its schema (`docs/material-bench.schema.json`), which the
//! report site publishes for asset-tooling's Material Studio: the report validates, covers the
//! pinned kit on the backends the issue asks for (or says why one was not measured), and names the
//! build `assets/kits/procedural-materials.pin.json` pins. No GPU.

use serde_json::Value as Json;
use std::path::Path;

fn load(path: &str) -> Json {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(path);
    serde_json::from_slice(&std::fs::read(&path).expect("committed")).expect("JSON")
}

/// The part of JSON Schema the schema uses: `type` (one or a list), `const`, `enum`, `required`,
/// `properties`, `items`, `minItems`, `minimum`, `minLength` and local `$ref`s.
fn validate(root: &Json, schema: &Json, value: &Json, at: &str, errors: &mut Vec<String>) {
    if let Some(r) = schema["$ref"].as_str() {
        let mut target = root;
        for part in r.trim_start_matches("#/").split('/') {
            target = &target[part];
        }
        assert!(!target.is_null(), "{r} resolves");
        return validate(root, target, value, at, errors);
    }
    let type_of = |v: &Json| match v {
        Json::Null => "null",
        Json::Bool(_) => "boolean",
        Json::Number(n) if n.is_i64() || n.is_u64() => "integer",
        Json::Number(_) => "number",
        Json::String(_) => "string",
        Json::Array(_) => "array",
        Json::Object(_) => "object",
    };
    let types: Vec<&str> = match &schema["type"] {
        Json::String(t) => vec![t.as_str()],
        Json::Array(ts) => ts.iter().filter_map(Json::as_str).collect(),
        _ => Vec::new(),
    };
    let actual = type_of(value);
    if !types.is_empty()
        && !types
            .iter()
            .any(|t| *t == actual || (*t == "number" && actual == "integer"))
    {
        errors.push(format!("{at}: {actual}, expected {types:?}"));
        return;
    }
    if let Some(c) = schema.get("const")
        && c != value
    {
        errors.push(format!("{at}: {value}, expected {c}"));
    }
    if let Some(options) = schema["enum"].as_array()
        && !options.contains(value)
    {
        errors.push(format!("{at}: {value} is not one of {options:?}"));
    }
    if let (Some(min), Some(v)) = (schema["minimum"].as_f64(), value.as_f64())
        && v < min
    {
        errors.push(format!("{at}: {v} < {min}"));
    }
    if let (Some(min), Some(s)) = (schema["minLength"].as_u64(), value.as_str())
        && (s.chars().count() as u64) < min
    {
        errors.push(format!("{at}: shorter than {min}"));
    }
    if let Some(object) = value.as_object() {
        for key in schema["required"].as_array().into_iter().flatten() {
            let key = key.as_str().unwrap();
            if !object.contains_key(key) {
                errors.push(format!("{at}: missing {key}"));
            }
        }
        for (key, sub) in schema["properties"].as_object().into_iter().flatten() {
            if let Some(v) = object.get(key) {
                validate(root, sub, v, &format!("{at}.{key}"), errors);
            }
        }
    }
    if let Some(items) = value.as_array() {
        if let Some(min) = schema["minItems"].as_u64()
            && (items.len() as u64) < min
        {
            errors.push(format!("{at}: fewer than {min} items"));
        }
        if schema.get("items").is_some() {
            for (i, v) in items.iter().enumerate() {
                validate(root, &schema["items"], v, &format!("{at}[{i}]"), errors);
            }
        }
    }
}

fn errors(schema: &Json, report: &Json) -> Vec<String> {
    let mut errors = Vec::new();
    validate(schema, schema, report, "$", &mut errors);
    errors
}

#[test]
fn the_committed_report_matches_its_schema() {
    let (schema, report) = (
        load("docs/material-bench.schema.json"),
        load("docs/material-bench.json"),
    );
    assert_eq!(errors(&schema, &report), Vec::<String>::new());
}

#[test]
fn the_schema_rejects_what_it_should() {
    let (schema, report) = (
        load("docs/material-bench.schema.json"),
        load("docs/material-bench.json"),
    );
    let broken = |change: &dyn Fn(&mut Json)| {
        let mut r = report.clone();
        change(&mut r);
        errors(&schema, &r)
    };
    let e = broken(&|r| {
        r.as_object_mut().unwrap().remove("kit");
    });
    assert!(e.iter().any(|e| e.contains("missing kit")), "{e:?}");
    let e = broken(&|r| r["runs"][0]["results"][0]["variant"] = "4096".into());
    assert!(e.iter().any(|e| e.contains("is not one of")), "{e:?}");
    let e = broken(&|r| r["runs"][0]["results"][0]["gpu_ms"] = "fast".into());
    assert!(e.iter().any(|e| e.contains("gpu_ms: string")), "{e:?}");
    let e = broken(&|r| r["schema"] = "render-engine-material-bench-v0".into());
    assert!(e.iter().any(|e| e.starts_with("$.schema")), "{e:?}");
    let e = broken(&|r| {
        r["runs"][0]["results"][0]
            .as_object_mut()
            .unwrap()
            .remove("texture_bytes");
    });
    assert!(
        e.iter().any(|e| e.contains("missing texture_bytes")),
        "{e:?}"
    );
}

#[test]
fn the_report_names_the_pinned_kit() {
    let report = load("docs/material-bench.json");
    // Renovate moves the pin to each new build; its pull request is where both are measured again.
    let pin = load("assets/kits/procedural-materials.pin.json");
    let kit = &report["kit"];
    let text = |v: &Json| v.as_str().expect("a string").to_owned();
    assert_eq!(kit["release"], pin["release"]);
    assert_eq!(
        format!(
            "https://github.com/{}/releases/download/{}/{}",
            text(&kit["repository"]),
            text(&kit["build"]),
            text(&kit["tar"])
        ),
        text(&pin["tarUrl"])
    );
    for kit in [kit, report["gpu_generation"].get("kit").unwrap_or(kit)] {
        assert!(text(&pin["tarUrl"]).contains(&format!("/{}/", text(&kit["build"]))));
        assert_eq!(kit["tar_sha256"], pin["tarSha256"]);
    }
    let variants: Vec<&str> = report["kit"]["variants"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v["variant"].as_str().unwrap())
        .collect();
    assert_eq!(variants, ["default", "2048-normal", "1024"]);
    assert_eq!(report["kit"]["materials"].as_array().unwrap().len(), 6);
}

/// Each run that measured a variant and encoding measured every workload of it, each material's
/// swatch included; every combination a run did not measure is listed with its reason.
#[test]
fn runs_are_complete_or_say_what_is_missing() {
    let report = load("docs/material-bench.json");
    let materials: Vec<&str> = report["kit"]["materials"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["key"].as_str().unwrap())
        .collect();
    for run in report["runs"].as_array().unwrap() {
        let id = run["id"].as_str().unwrap();
        for variant in ["default", "2048-normal", "1024"] {
            for encoding in ["rgba8", "bc7"] {
                let results: Vec<&Json> = run["results"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .filter(|r| r["variant"] == variant && r["encoding"] == encoding)
                    .collect();
                let skipped = run["skipped"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|s| s["variant"] == variant && s["encoding"] == encoding);
                let narrowed = run["platform"] == "native" && run["fallback"] == true;
                if results.is_empty() {
                    assert!(
                        skipped || narrowed,
                        "{id}: {variant} {encoding} neither measured nor skipped"
                    );
                    continue;
                }
                let has = |workload: &str, material: Option<&str>| {
                    results
                        .iter()
                        .any(|r| r["workload"] == workload && r["material"].as_str() == material)
                };
                assert!(
                    has("grid", None) && has("field", None),
                    "{id}: {variant} {encoding}"
                );
                for m in &materials {
                    assert!(has("swatch", Some(m)), "{id}: {variant} {encoding} {m}");
                }
            }
        }
    }
}

/// The issue's acceptance: matched native and WebGPU runs on a hardware adapter, and the
/// supported fallbacks (wgpu's fallback adapter natively, three-lighting's WebGL 2), each
/// measured or listed as unmeasured with its reason.
#[test]
fn native_webgpu_and_fallbacks_are_covered() {
    let report = load("docs/material-bench.json");
    let runs = report["runs"].as_array().unwrap();
    let unmeasured: Vec<&str> = report["unmeasured"]
        .as_array()
        .unwrap()
        .iter()
        .map(|u| u["id"].as_str().unwrap())
        .collect();
    for id in [
        "native",
        "native-fallback-adapter",
        "webgpu-chromium",
        "webgpu-firefox",
        "webgl2-chromium",
    ] {
        assert!(
            runs.iter().any(|r| r["id"] == id) || unmeasured.contains(&id),
            "{id} neither measured nor listed as unmeasured"
        );
    }
    let hardware = |platform: &str| {
        runs.iter()
            .any(|r| r["platform"] == platform && r["fallback"] == false && r["timestamps"] == true)
    };
    assert!(
        hardware("native"),
        "a native run on a hardware adapter with GPU timestamps"
    );
    assert!(
        hardware("webgpu"),
        "a WebGPU run on a hardware adapter with GPU timestamps"
    );
}

/// The GPU generation evaluation (#214, `gpu_generation`): rejected where the schema says so.
#[test]
fn the_schema_checks_the_gpu_generation_section() {
    let (schema, report) = (
        load("docs/material-bench.schema.json"),
        load("docs/material-bench.json"),
    );
    let broken = |change: &dyn Fn(&mut Json)| {
        let mut r = report.clone();
        change(&mut r);
        errors(&schema, &r)
    };
    let e = broken(&|r| r["gpu_generation"]["decision"]["verdict"] = "maybe".into());
    assert!(e.iter().any(|e| e.contains("verdict")), "{e:?}");
    let e = broken(&|r| {
        r["gpu_generation"]["runs"][0]["results"][0]["equivalence"]
            .as_object_mut()
            .unwrap()
            .remove("normal");
    });
    assert!(e.iter().any(|e| e.contains("missing normal")), "{e:?}");
    let e =
        broken(&|r| r["gpu_generation"]["cpu"]["results"][0]["matches_descriptor"] = false.into());
    assert!(e.iter().any(|e| e.contains("matches_descriptor")), "{e:?}");
    let e = broken(&|r| {
        r["gpu_generation"]["runs"][0]["results"][0]["generated"]["gpu_ms"] = "fast".into();
    });
    assert!(e.iter().any(|e| e.contains("gpu_ms: string")), "{e:?}");
}

/// The issue's acceptance: the evaluation measured every evaluated material and size on native,
/// WebGPU and the WebGL 2 fallback (or says why a backend was not measured), against the CPU
/// reference the kit pins, the prebuilt KTX2 path natively, and records its decision.
#[test]
fn gpu_generation_covers_the_backends_and_records_a_decision() {
    let report = load("docs/material-bench.json");
    let g = &report["gpu_generation"];
    assert!(g.is_object(), "docs/material-bench.json has gpu_generation");
    let keys: Vec<&str> = report["kit"]["materials"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["key"].as_str().unwrap())
        .collect();
    let materials: Vec<&str> = g["materials"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m.as_str().unwrap())
        .collect();
    assert!(materials.iter().all(|m| keys.contains(m)), "{materials:?}");
    let kit = g.get("kit").unwrap_or(&report["kit"]);
    for key in ["name", "version"] {
        assert_eq!(g["cpu"]["generator"][key], kit["generator"][key]);
    }
    if let Some(hash) = kit["generator"].get("sourceSha256") {
        assert_eq!(&g["cpu"]["generator"]["sourceSha256"], hash);
    }
    let sizes: Vec<u64> = g["sizes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["size"].as_u64().unwrap())
        .collect();
    let cases = materials.len() * sizes.len();
    let cpu = g["cpu"]["results"].as_array().unwrap();
    assert_eq!(cpu.len(), cases);
    for material in &materials {
        for size in &sizes {
            assert!(
                cpu.iter().any(|r| r["material"] == *material
                    && r["size"] == *size
                    && r["matches_descriptor"] == true),
                "{material} {size} matches the kit descriptor"
            );
        }
    }

    let runs = g["runs"].as_array().unwrap();
    let unmeasured: Vec<&str> = g["unmeasured"]
        .as_array()
        .unwrap()
        .iter()
        .map(|u| u["id"].as_str().unwrap())
        .collect();
    for id in [
        "native",
        "native-fallback-adapter",
        "webgpu-chromium",
        "webgpu-firefox",
        "webgl2-chromium",
    ] {
        assert!(
            runs.iter().any(|r| r["id"] == id) || unmeasured.contains(&id),
            "{id} neither measured nor listed as unmeasured"
        );
    }
    for platform in ["native", "webgpu", "webgl2"] {
        assert!(
            runs.iter().any(|r| r["platform"] == platform),
            "a {platform} run"
        );
    }
    for run in runs {
        let id = run["id"].as_str().unwrap();
        let results = run["results"].as_array().unwrap();
        assert_eq!(results.len(), cases, "{id}: every material and size");
        for r in results {
            for map in ["baseColor", "normal", "orm"] {
                assert!(
                    r["generated"]["fnv1a64"][map].is_string(),
                    "{id}: {map} hash"
                );
                let diff = &r["equivalence"][map]["generated"];
                assert!(diff["max_abs"].is_u64(), "{id}: {map} RGB comparison");
                if kit["generator"]["version"] == 2 {
                    assert!(
                        diff["alpha_max_abs"].is_u64() && diff["alpha_mean_abs"].is_number(),
                        "{id}: {map} alpha comparison"
                    );
                }
            }
            if run["platform"] == "native" {
                assert!(r["ktx2"].is_object() && r["frame"].is_object(), "{id}");
                assert!(r["equivalence"]["baseColor"]["ktx2"].is_object(), "{id}");
            }
        }
    }
    assert!(!g["decision"]["reasons"].as_array().unwrap().is_empty());
}
