//! Emit the same observations the integration tests check for the shared complexity runner.

use serde_json::{Value, json};
use std::io::Write;

pub(super) fn record(operation: &str, dimensions: Value, metrics: Value) {
    let Some(dir) = std::env::var_os("RENDER_WORK_DIR") else {
        return;
    };
    // A single test owns each operation's file.
    let mut file = std::fs::OpenOptions::new()
        .append(true)
        .create(true)
        .open(std::path::Path::new(&dir).join(format!("{operation}.jsonl")))
        .unwrap();
    writeln!(
        file,
        "{}",
        json!({ "dimensions": dimensions, "metrics": metrics })
    )
    .unwrap();
}
