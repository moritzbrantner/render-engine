# Kit review in render-engine (#348)

asset-tooling judges a kit's levels in Blender: EEVEE sheets and Cycles error numbers
(`scripts/review-triptych.py`, `scripts/lod-bake-review.py`). Nothing showed them in the
renderer the games use until a consumer adopted the kit. `examples/kit_review` draws any kit's
levels in render-engine, read through the shared kit reader (`render-engine-kits`,
[#347](consumer-integration.md#asset-toolings-kits-347)), so a kit PR can attach the engine's view
next to the EEVEE review.

```sh
cargo run --release --example kit_review -- <kit dir> [<key> …] [--out <dir>]
cargo run --release --example kit_review -- target/kits/crag-kit crag.kit.face-climb-2
```

Without keys or a level filter it reviews every piece whose chain ships a baked level (asset-tooling#1024). If no
piece has one, it reviews every piece with a declared chain (`lodChain`, else `lods`). Each
level after full detail is shown, and so is its `.baked` variant where the kit ships one. The
lights are fixed: a sun 40° up from the camera's upper left, and Bevy's sky.

- **Triptych.** Full detail, the level, and the level with its baked maps. Two cameras:
  - the Greyhaven game camera: 12 m away, pitched down 0.42 rad, a 50° vertical field of view,
    a 1920 × 1080 frame cropped to the piece, so each tile holds the pixels a player gets;
  - eye level: 1.7 m above the ground, moved until the piece fills 86 % of a 640 × 480 frame.

  Both frame the piece as asset-tooling's triptych does.
- **Switch distances.** The level against full detail at the descriptor's 60° reference:
  - where the high tier switches to it (1920 × 1080);
  - where the low tier does (1280 × 720);
  - a quarter of the high tier's distance (`x4`), nearer than any tier draws the level, where its
    maps' texel density shows.

  Each view is taken 15° above the horizon from three sides (azimuths 20°, 140° and 260° from
  the kit's +Z front). The report gives the views averaged over the sides, the front side alone
  (`…Front`), and each side (`…Sides`).
- **Measures.** Each view, against full detail, gets:
  - FLIP (the oracle's `nv-flip`);
  - the mean 8-bit difference over the pixels either image covers (`diff`, as asset-tooling's
    review states it);
  - the silhouettes' intersection over union (`iou`; coverage is where a black and a white
    background leave a pixel alike);
  - how many pixels either covers (`covered`).

  A piece under a pixel or two covers none, and its `diff` and `iou` are `null`.
- **Output.**
  - `<out>/<key>.png`: per level, the game triptych, the eye triptych, and the switch views
    enlarged pixel for pixel.
  - `<out>/<key>/<level>.{game,eye,switch}.png`: the same parts on their own.
  - `<out>/sheet.png`: one row per piece at the game camera: full detail, each level, then each
    baked level.
  - `<out>/report.json`: everything per level and variant, and a summary per view and level of
    the levels shipped beside a baked variant, with how often the baked one is the nearer.

The materials are drawn as the glTF states them. The descriptor's surface detail (moss, detail
normals) and the crag's macro texture are not applied. Evidence, not a gate.

An octahedral impostor level (#388) is drawn on its card and measured beside the level it
replaces at the same views; `report.json`'s `impostors` sums them up per view. `--level <level>`
reviews that level on every matching piece, or only on the supplied keys. It loads full detail,
the requested level, its shipped bake and, for an impostor, the mesh it replaces.
`--coverage` draws cut-outs with alpha to coverage (as the games draw
foliage) and `--supersample <n>` renders every frame `n` times larger each way and box-filters it
down in linear light, so full detail is as antialiased as an offline reference. The impostors'
review: [impostors](impostors.md#at-the-kits-switch-kit_review).

## asset-tooling#1034's baked far levels

The monuments and the crag kit, built locally from the PR's head (`343a39e7`, managed Blender
5.2.2), reviewed on an RTX 3060 Ti on 2026-12-08. Every number below is the mean 8-bit difference
from full detail: the level as it ships → its baked variant, with how many of the levels the baked
variant is nearer.

| Levels | n | Game camera | Eye level | `x4`, front | High-tier switch, front | Low-tier switch, front |
| --- | ---: | --- | --- | --- | --- | --- |
| monuments `lod2` | 9 | 12.5 → 9.3 (8) | 12.5 → 9.8 (7) | 10.1 → 8.7 (8) | 13.9 → 15.2 (4)¹ | 13.8 → 10.8 (4)¹ |
| monuments `lod3` | 9 | 13.8 → 12.5 (7) | 14.0 → 13.1 (6) | 12.1 → 11.4 (4) | 25.1 → 23.0 (2)¹ | 12.6 → 15.5 (3)¹ |
| crag modules `lod2`, `lod3` | 25 | 9.7 → 7.0 (25) | 10.1 → 7.3 (25) | 7.8 → 4.3 (25) | 7.3 → 5.6 (17) | 7.4 → 5.3 (19) |
| crag outcrops `lod2`, `lod3` | 10 | 15.8 → 14.5 (8) | 15.1 → 14.9 (6) | 13.5 → 12.6 (6) | 11.3 → 10.4 (7) | 11.7 → 10.6 (7) |

¹ The monuments switch to `lod2` at 180–720 m and to `lod3` at 400–1600 m (60° reference), where
they cover 0–50 pixels (`lod3`: 0–7). Their differences there are a pixel or two's worth. That
holds for both variants, and for EEVEE's numbers at the same distances.

**The baked levels hold up in render-engine where they can be seen.** At the game camera the
baked variant is nearer to full detail on 15 of 18 monuments levels and 33 of 35 crag levels (at
eye level on 13 and 31). It brings back what the collapsed levels lost: the statue's face and hands, the
plinth's chips and moss, the crag faces' relief.

![The statue at the game camera: full detail, lod2, lod2 baked](kit-review/statue-lod2.jpg)
![A climbable crag face at the game camera: full detail, lod2, lod2 baked](kit-review/face-climb-2-lod2.jpg)

**From behind, the crag modules' baked levels vanish.** The shipped levels' materials
(`crag-rock`, `outcrop-rock`, `monument-ruin`) are double-sided. The baked material
(`crag-baked`, `monument-baked`) is single-sided. A face module is an open relief shell, so from
behind the shipped level shows its back while the baked one is culled to a sliver. Over all three
sides the baked modules are therefore much worse: `x4` 7.1 → 26.4 (1 of 25), high-tier switch
7.5 → 23.5 (0 of 25). asset-tooling's bake review found all 25 better from the same three sides. It renders with
Cycles, which ignores back-face culling (its `docs/levels-of-detail.md`). In a game a module's back faces its rock box, but corners,
caps and any module seen past an edge show the hole.

The fix belongs to asset-tooling: give the baked material the level's `doubleSided`, or bake the
modules' backs. **Fixed by asset-tooling#1054** (high to low, slice 2), which makes `crag-baked` and
`monument-baked` double-sided wherever the levels they replace are; its engine review found the
baked level the closer one from behind on 25 of 25 crag levels (close-up from behind 38.0 → 4.1,
silhouette overlap 0.445 → 0.987). `scripts/fetch-kits.sh` pinned that crag kit from 2026-12-09:
`face-sheer-1`'s baked `lod2` now overlaps full detail's silhouette 0.996–1.0 from all three sides
at both tiers' switches. The walk-in mausoleum is the one monument whose baked levels are both worse at the game camera
(`lod2` 11.0 → 11.4, `lod3` 11.6 → 14.3). Its interior, seen through the door, may meet the same
single-sidedness; not checked. asset-tooling's review flagged its roof's `lod3` instead, which render-engine finds
about even (17.9 → 17.5).

![crag face-sheer-1 lod2, x4 and switches from three sides: high-tier switch, x4 and low-tier switch side by side, a row per side (full detail, lod2, lod2 baked); the second and third rows look from behind and from the side](kit-review/face-sheer-1-lod2-switch.jpg)

**No pixelation in render-engine.** EEVEE's sheets show the coarse levels' 64 and 128 px maps as
blocks where they are seen large. render-engine samples them trilinearly with the kit's own mip
chains, so magnified they read soft rather than blocky. The worst is a large monument's `lod3`
(64 px over 8 m: the memorial wall, the walk-in mausoleum's roof), which smears its masonry into
blotches at 12 m. Those levels start beyond 1.5 km (790 m on the low tier), where they cover a handful
of pixels.

![The memorial wall at the game camera: full detail, lod3, lod3 baked](kit-review/memorial-wall-lod3.jpg)

Sheets at the game camera, one row per piece (full detail, each level, then each baked level):

![monuments](kit-review/monuments.jpg)
![crag kit](kit-review/crag.jpg)
