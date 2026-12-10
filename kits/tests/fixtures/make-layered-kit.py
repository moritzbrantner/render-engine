# Writes render-engine-kits' layered fixture kit (kits/tests/fixtures/layered-kit/, render-engine
# #393): a stone piece with `_SURFACE_MASK` and asset-tooling's untextured layered material, the
# shared surface library (limestone colour and normal, moss, soil) and a descriptor with the
# layered `surface` block, as `scripts/baked-rock-kit.ts`' `layerRockSurface` writes them.
#   python3 kits/tests/fixtures/make-layered-kit.py kits/tests/fixtures/layered-kit
import json, os, struct, sys, zlib
root = sys.argv[1]
def write(rel, data):
    p = os.path.join(root, rel); os.makedirs(os.path.dirname(p), exist_ok=True)
    mode = 'wb' if isinstance(data, bytes) else 'w'
    with open(p, mode) as f: f.write(data)

def dump(obj): return json.dumps(obj, indent=1, sort_keys=False) + "\n"

# A 2x2 PNG of one RGBA colour.
def png(rgba):
    raw = b''.join(b'\x00' + bytes(rgba) * 2 for _ in range(2))
    def chunk(t, d): return struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d) & 0xffffffff)
    return b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', 2, 2, 8, 6, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(raw, 9)) + chunk(b'IEND', b'')
images = {"limestone": (178, 172, 160, 255), "limestone-normal": (160, 128, 235, 255), "moss": (70, 96, 38, 255), "soil": (110, 84, 60, 255)}
for name, rgba in images.items():
    write(f'resources/{name}.png', png(rgba))

# One quad in the XZ plane facing +Y: positions, normals, a white COLOR_0 and `_SURFACE_MASK`
# (u8 x4, normalized: R soil, G moss, B grass, A cavity), indices (u16); no UVs, no tangents.
pos = [(-0.5, 0, 0.5), (0.5, 0, 0.5), (0.5, 0, -0.5), (-0.5, 0, -0.5)]
nrm = [(0, 1, 0)] * 4
col = [(255, 255, 255, 255)] * 4
mask = [(0, 0, 0, 0), (255, 0, 0, 64), (0, 200, 0, 128), (0, 0, 160, 255)]
idx = [0, 1, 2, 0, 2, 3]
blob = b''.join(struct.pack('<3f', *p) for p in pos) + b''.join(struct.pack('<3f', *n) for n in nrm) \
    + b''.join(struct.pack('<4B', *c) for c in col) + b''.join(struct.pack('<4B', *m) for m in mask) \
    + b''.join(struct.pack('<H', i) for i in idx)
write('resources/stone.bin', blob)
piece = {
    "asset": {"version": "2.0", "generator": "render-engine-kits layered fixture"},
    "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
    "meshes": [{"name": "stone", "primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "COLOR_0": 2, "_SURFACE_MASK": 3}, "indices": 4, "material": 0, "mode": 4}]}],
    "materials": [{"doubleSided": True, "name": "fixture-rock-layered", "pbrMetallicRoughness": {"metallicFactor": 0, "roughnessFactor": 0.95}}],
    "buffers": [{"uri": "../../resources/stone.bin", "byteLength": len(blob)}],
    "bufferViews": [{"buffer": 0, "byteOffset": o, "byteLength": l} for o, l in [(0, 48), (48, 48), (96, 16), (112, 16), (128, 12)]],
    "accessors": [
        {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [-0.5, 0, -0.5], "max": [0.5, 0, 0.5]},
        {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3"},
        {"bufferView": 2, "componentType": 5121, "normalized": True, "count": 4, "type": "VEC4"},
        {"bufferView": 3, "componentType": 5121, "normalized": True, "count": 4, "type": "VEC4"},
        {"bufferView": 4, "componentType": 5123, "count": 6, "type": "SCALAR"},
    ],
}
write('scenes/fixture.kit.stone/default.gltf', dump(piece))

# The library: one quad per material, its textures repeating (as the library's sampler).
quad = b''.join(struct.pack('<3f', *p) for p in pos) + b''.join(struct.pack('<2f', *u) for u in [(0, 1), (1, 1), (1, 0), (0, 0)]) \
    + b''.join(struct.pack('<H', i) for i in idx)
write('resources/library.bin', quad)
def material(name, color, normal=None, roughness=0.95):
    m = {"doubleSided": True, "name": name, "pbrMetallicRoughness": {"baseColorTexture": {"index": color}, "metallicFactor": 0, "roughnessFactor": roughness}}
    if normal is not None: m["normalTexture"] = {"index": normal}
    return m
library = {
    "asset": {"version": "2.0", "generator": "render-engine-kits layered fixture"},
    "scene": 0, "scenes": [{"nodes": [0, 1, 2]}],
    "nodes": [{"mesh": i, "translation": [i * 1.2, 0, 0]} for i in range(3)],
    "meshes": [{"name": f"surface-{n}", "primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2, "material": i, "mode": 4}]}
               for i, n in enumerate(["limestone", "moss", "soil"])],
    "materials": [material("surface.limestone", 0, 1), material("surface.moss", 2, roughness=0.9), material("surface.soil", 3)],
    "textures": [{"source": i, "sampler": 0} for i in range(4)],
    "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}],
    "images": [{"uri": f"../../resources/{n}.png", "mimeType": "image/png"} for n in ["limestone", "limestone-normal", "moss", "soil"]],
    "buffers": [{"uri": "../../resources/library.bin", "byteLength": len(quad)}],
    "bufferViews": [{"buffer": 0, "byteOffset": o, "byteLength": l} for o, l in [(0, 48), (48, 32), (80, 12)]],
    "accessors": [
        {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [-0.5, 0, -0.5], "max": [0.5, 0, 0.5]},
        {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC2"},
        {"bufferView": 2, "componentType": 5123, "count": 6, "type": "SCALAR"},
    ],
}
write('scenes/fixture.kit.surface-library/default.gltf', dump(library))

descriptor_attachment = {"name": "fixture-descriptor", "mediaType": "application/json", "path": "attachments/descriptor.json"}
def asset(key, resources, attachments=()):
    return {"key": key, "variant": "default", "path": f"scenes/{key}/default.gltf", "attachments": list(attachments),
            "resources": [{"path": f"resources/{r}"} for r in resources]}
write('manifest.json', dump({"schemaVersion": 1, "profile": "gltf-resources-v1", "assets": [
    asset("fixture.kit.stone", ["stone.bin"], [descriptor_attachment]),
    asset("fixture.kit.surface-library", ["library.bin"] + [f"{n}.png" for n in images]),
]}))
write('attachments/descriptor.json', dump({
    "schema": "fixture-descriptor-v1", "units": "metre", "up": "+Y",
    "assets": [{"key": "fixture.kit.stone", "kind": "block", "bounds": {"min": [-0.5, 0, -0.5], "max": [0.5, 0, 0.5]}}],
    "surface": {
        "mode": "layered", "material": "fixture-rock-layered", "maskAttribute": "_SURFACE_MASK",
        "channels": {"r": "soil", "g": "moss", "b": "grass", "a": "cavity"},
        "library": {"key": "fixture.kit.surface-library", "edge": 2, "projection": "triplanar in object space, metres per repeat as tileMetres",
                    "layers": {"limestone": {"material": "surface.limestone", "tileMetres": 2.7},
                               "moss": {"material": "surface.moss", "tileMetres": 1.6},
                               "soil": {"material": "surface.soil", "tileMetres": 2}}},
        "blend": "Start from limestone; mix in moss by the weathering's moss factor of G, soil by R and moss by B (grass), then darken toward (0.18, 0.17, 0.16) by the weathering's cavity factor times A, the order of the baked kit's bake source.",
        "weathering": {"heavy": {"cavity": 1.4, "moss": 0}, "light": {"cavity": 0.6, "moss": 0.6}, "medium": {"cavity": 1, "moss": 0.25}},
    },
}))
