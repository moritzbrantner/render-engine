use super::*;
use std::cell::Cell;

thread_local! {
    pub(super) static TRANSFER_ENTRIES: Cell<usize> = const { Cell::new(0) };
    pub(super) static FILTERED_TEXELS: Cell<usize> = const { Cell::new(0) };
}

#[path = "../../tests/work/evidence.rs"]
mod evidence;

#[test]
fn mip_filter_work_follows_output_texels() {
    // All subsequent images share the initialized sRGB transfer table.
    box_mips(vec![128; 16], 2, 2, true);
    for side in [2, 8, 32] {
        let output_texels = (side * side - 1) / 3;
        let pixels: Vec<_> = (0..side * side * 4).map(|i| (i ^ (i >> 7)) as u8).collect();
        for maps in [1, 8, 32] {
            TRANSFER_ENTRIES.set(0);
            FILTERED_TEXELS.set(0);
            for _ in 0..maps {
                for srgb in [false, true] {
                    let levels = box_mips(pixels.clone(), side, side, srgb);
                    assert_eq!(
                        levels[1..].iter().map(|l| l.len() / 4).sum::<usize>(),
                        output_texels as usize
                    );
                }
            }
            evidence::record(
                "kit-texture-mips",
                serde_json::json!({"map_pairs": maps, "output_texels": output_texels}),
                serde_json::json!({"transfer_entries":TRANSFER_ENTRIES.get(), "filtered_texels":FILTERED_TEXELS.get()}),
            );
            assert_eq!(FILTERED_TEXELS.get(), 2 * maps * output_texels as usize);
            assert_eq!(
                TRANSFER_ENTRIES.get(),
                0,
                "rebuilt the transfer table after warm-up"
            );
        }
    }
}
