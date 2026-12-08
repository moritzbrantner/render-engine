// The mist grid (#301, `renderer/mist_grid.rs`), appended to `lit.wgsl`: the height fog's mist
// volumes integrated once per frame for every tile of an even split of the view, as their
// optical depth from the eye along the tile's centre ray at `MIST_SLICES` distances
// (`mist_slice_distance`), with `lit.wgsl`'s own `mist_depth`. Fogged fragments of the main view
// interpolate it (`mist_grid_depth`) instead of integrating every volume themselves.

@group(1) @binding(20) var mist_grid_out: texture_storage_2d<rgba16float, write>;

var<workgroup> mist_slices: array<f32, 64>;

// One workgroup per tile, one invocation per slice; the first 16 write the tile's 4 slices a
// texel (`mist_grid_texel`).
@compute
@workgroup_size(64, 1, 1)
fn mist_grid_main(
    @builtin(workgroup_id) tile: vec3<u32>,
    @builtin(local_invocation_index) k: u32,
) {
    // The tile's centre, unprojected onto the near plane (reverse Z).
    let at = (vec2<f32>(tile.xy) + 0.5) / frame.mist_grid.zw;
    let near = frame.world_from_clip * vec4(at.x * 2.0 - 1.0, 1.0 - at.y * 2.0, 1.0, 1.0);
    let eye = frame.eye.xyz;
    let dir = normalize(near.xyz / near.w - eye);
    let length = mist_slice_distance(k);
    var depth = 0.0;
    for (var i = 0u; i < frame.mist_count.x; i++) {
        depth += mist_depth(i, eye, dir, length);
    }
    mist_slices[k] = depth;
    workgroupBarrier();
    if (k < MIST_SLICES / 4u) {
        let texel = vec4(
            mist_slices[4u * k],
            mist_slices[4u * k + 1u],
            mist_slices[4u * k + 2u],
            mist_slices[4u * k + 3u],
        );
        textureStore(mist_grid_out, mist_grid_texel(tile.xy, k), texel);
    }
}
