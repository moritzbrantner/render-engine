"""Collect observed counters from the renderer's integration tests for coding-tooling."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def evidence(directory, contract):
    operations = [
        {"id": path.stem, "samples": [json.loads(row) for row in path.read_text().splitlines()]}
        for path in sorted(directory.glob("*.jsonl"))
    ]
    return {
        "schemaVersion": "coding-tooling/work-evidence/v1",
        "suite": json.loads(contract)["suite"],
        "contractSha256": hashlib.sha256(contract).hexdigest(),
        "operations": operations,
    }


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--samples", type=Path, help="use observations from this run's test jobs")
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
contract = (root / ".performance/contract.json").read_bytes()
if args.samples:
    print(json.dumps(evidence(args.samples, contract)))
else:
    with tempfile.TemporaryDirectory() as output:
        for command in [
            ["bash", "scripts/web-pipeline-work.sh"],
            ["cargo", "test", "--locked", "-p", "render-engine", "--lib", "bloom_update_work"],
            ["cargo", "test", "--locked", "-p", "render-engine", "--lib", "ssao_update_work"],
            ["cargo", "test", "--locked", "--test", "work", "--test", "calibration_schedule", "--test", "day_cycle", "--test", "particle_emitters", "--", "--test-threads=1"],
            ["cargo", "test", "--locked", "--test", "shadow_controls", "emulated_shadow_work"],
            ["cargo", "test", "--locked", "-p", "render-engine", "--lib", "mist_grid_resize_work"],
            ["cargo", "test", "--locked", "-p", "render-engine", "--lib", "grass::placement_work::native_placement_work"],
            ["cargo", "test", "--locked", "-p", "render-engine", "--lib", "stagger::work_tests::cascade_work"],
            ["cargo", "test", "--locked", "-p", "render-engine-kits", "--lib", "model_assembly_work_follows_parts_and_placements"],
            ["cargo", "test", "--locked", "-p", "render-engine-kits", "--lib", "lod_links_match"],
            ["cargo", "test", "--locked", "-p", "render-engine-kits", "--lib", "lod_chain_work_follows_levels"],
            ["cargo", "test", "--locked", "-p", "render-engine-kits", "--test", "layered", "warm_weathering_work"],
            ["cargo", "test", "--locked", "-p", "render-engine-kits", "--test", "scene_buffers"],
            ["cargo", "test", "--locked", "-p", "render-engine-kits", "--lib", "kit::tests::individual_lookup_work"],
            ["cargo", "test", "--locked", "-p", "render-engine-kits", "--lib", "kit::tests::species_"],
            ["cargo", "test", "--locked", "-p", "render-engine", "--lib", "compact_quantization_follows_vertices"],
            ["cargo", "test", "--locked", "--test", "compact_vertices", "upload::"],
            ["cargo", "test", "--locked", "--test", "scenarios"],
            ["cargo", "test", "--locked", "--test", "retained_instances", "a_materials_look"],
            ["cargo", "test", "--locked", "--test", "mirror", "a_mesh_edits_work"],
            ["cargo", "test", "--locked", "--test", "mirror", "mirrored_pose_work"],
            ["cargo", "test", "--locked", "--test", "mirror", "a_loads_staging"],
            ["cargo", "test", "--locked", "-p", "render-engine", "--lib", "proxy_group_work"],
            ["cargo", "test", "--locked", "-p", "render-engine-kits", "--test", "mirrored", "supplied_maps"],
            ["cargo", "test", "--locked", "-p", "render-engine", "--lib", "mesh_upload_tests::upload_work"],
            ["cargo", "test", "--locked", "--test", "parallax_depth_offset", "covered_depth_offset_fragment_work"],
            ["cargo", "test", "--locked", "-p", "render-engine", "--lib", "impostor::tests::parallax_work"],
            ["cargo", "test", "--locked", "-p", "render-engine", "--lib", "timer_readback_work"],
            ["cargo", "test", "--locked", "-p", "render-engine", "--lib", "render_scale::tests::quantization_work"],
            ["cargo", "test", "--locked", "-p", "render-engine", "--lib", "layered::work::layered_work"],
            ["bun", "test", "packages/three-lighting/mirror-stream.test.js"],
            ["bun", "test", "packages/three-lighting/day-cycle.test.js"],
            ["bun", "test", "packages/three-lighting/cascades.test.js", "-t", "cascade split work"],
            ["bun", "test", "packages/three-lighting/particles.test.js", "-t", "particle simulation visits live slots"],
            ["bun", "test", "packages/three-lighting/distance-fog.test.js"],
            ["bun", "test", "packages/three-lighting/taa.test.js", "-t", "temporal matrix history copies"],
            ["bun", "test", "packages/three-lighting/sampling.test.js", "-t", "GLSL hex projection"],
            ["bun", "test", "packages/three-lighting/impostor.test.js", "-t", "prepares one frame"],
            ["cargo", "test", "--locked", "-p", "render-engine-kits", "--lib", "mip_filter_work"],
            ["cargo", "test", "--locked", "-p", "render-engine", "--lib", "single_source_sky_work"],
            ["cargo", "test", "--locked", "-p", "render-engine", "--lib", "grass::storage_work::streaming_storage_work"],
            ["bun", "test", "packages/three-lighting/grass.test.js", "-t", "grass ground colour"],
            ["bun", "test", "packages/three-lighting/layered.test.js", "-t", "GLSL layered texture"],
            ["bun", "test", "packages/three-lighting/foliage-volume.test.js", "-t", "each crown query"],
            ["bun", "test", "packages/three-lighting/wind.test.js", "-t", "GLSL foliage gust work"],
            ["bun", "test", "packages/three-lighting/cloud-shadows.test.js", "-t", "GLSL cloud noise work"],
            ["bun", "test", "packages/three-lighting/frame-work.test.js", "packages/three-lighting/kits.test.js",
             "packages/three-lighting/parallax.test.js", "packages/three-lighting/height-fog.test.js"],
        ]:
            subprocess.run(command, cwd=root, env={**os.environ, "RENDER_WORK_DIR": output},
                           stdout=sys.stderr, check=True)
        print(json.dumps(evidence(Path(output), contract)))
