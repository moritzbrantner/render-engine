# Foliage

Rendering features for grass, bushes and tree canopies, part of the owner's render plan for
mmorpg's Greyhaven (testbed: mmorpg's forest ruins showcase, mmorpg#1693; budget: the whole frame
within 16.7 ms at 1080p on an RTX 3060 Ti on the high profile, medium and low at their 60/30 fps
targets). Each one is opt-in per material; off, frames are unchanged.

## Back-face normals (#278)

A double-sided material's back faces shade with `StandardMaterial::back_face_normals`:

| Mode | Back face | Bevy |
| --- | --- | --- |
| `Flip` (default) | vertex normal negated, or with a normal map its tangent-space normal | `double_sided: true` |
| `Keep` | the authored normal and normal map as on the front | `double_sided: false`, `cull_mode: None` |
| `Mirror` | the vertex normal reflected through the face's plane (geometric normal from screen derivatives); a normal map applies unchanged around it | none |

Grass and leaf cards from asset kits point their normals up or out of the plant so they shade
like the ground or a rounded canopy. Flipped, those normals point down or inwards on half the
faces, which then render nearly black (worldgen#125 drew both windings with single-sided
materials to avoid it). `Keep` shades both faces alike; `Mirror` keeps a bent normal's lean but
turns its part across the card towards each face's viewer, for cards with normals partly along
the face. Front faces and single-sided materials are never changed. Water materials ignore it.

Parity: the oracle's `foliage_cards_keep` and `foliage_cards_flip` (backlit grass tufts with
upward normals) against Bevy and three-lighting (`LitMaterial({ doubleSided: true,
backFaceNormals: 'keep' })`); `Mirror` has no Bevy counterpart and is checked in
`tests/back_face_normals.rs` and `packages/three-lighting/back-face.test.js`.

Cost: none measurable. `Keep` removes a branch; `Mirror` adds two derivatives, a cross and a dot
per fragment on double-sided materials only. Every quality profile shades it the same.
