# Irradiance volumes

Baked indirect light of the oracle's `irradiance_room` scenario (#669), as ambient cubes in the 3D
texture layout of Bevy's `IrradianceVolume`: `E5B9G9R9_UFLOAT_PACK32`, zstd, in cd/m².

| File | What |
| --- | --- |
| `room_hall.ktx2` | The hall, 18×10×24 voxels |
| `room_chamber.ktx2` | The chamber behind the archway, 10×8×13 voxels |

`oracle/src/bin/bake_irradiance.rs` path traces the rooms of `oracle/src/irradiance_room.rs` on the
CPU: 4096 paths a voxel side, up to 12 diffuse bounces, lit by the scenario's sun and, through the
window, by the diffuse cube of the CC0 Tiergarten environment map ([ibl](../ibl/README.md)). The
rooms are this repository's own; the files are CC0 like the map.

Bake them again after changing the rooms, the sun or the volumes (needs KTX-Software ≥ 4.3 `ktx` on
`PATH`; the result is deterministic):

```sh
cargo run --release --locked --manifest-path oracle/Cargo.toml --bin bake_irradiance -- assets/irradiance
```
