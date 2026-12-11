# Writes render-engine-kits' shared fixture kit (kits/tests/fixtures/kit/): a manifest, a
# descriptor and three small glTF scenes with the kits' conventions.
import json, os, struct, sys, zlib
root = sys.argv[1]
def write(rel, data):
    p = os.path.join(root, rel); os.makedirs(os.path.dirname(p), exist_ok=True)
    mode = 'wb' if isinstance(data, bytes) else 'w'
    with open(p, mode) as f: f.write(data)

def dump(obj): return json.dumps(obj, indent=1, sort_keys=False) + "\n"

# A 2x2 white PNG.
def png():
    raw = b''.join(b'\x00' + b'\xff\xff\xff\xff' * 2 for _ in range(2))
    def chunk(t, d): return struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d) & 0xffffffff)
    return b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', 2, 2, 8, 6, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(raw, 9)) + chunk(b'IEND', b'')
write('resources/white.png', png())

# One quad (two triangles) in the XY plane, facing +Z: positions, normals, uv0, uv1, _WIND (u8 x4),
# indices (u16).
pos = [(-0.5, 0, 0), (0.5, 0, 0), (0.5, 1, 0), (-0.5, 1, 0)]
nrm = [(0, 0, 1)] * 4
uv0 = [(0, 1), (1, 1), (1, 0), (0, 0)]
uv1 = [(0.25, 0.75), (0.75, 0.75), (0.75, 0.25), (0.25, 0.25)]
wind = [(0, 0, 0, 0), (0, 0, 0, 0), (255, 255, 128, 0), (128, 255, 64, 0)]
idx = [0, 1, 2, 0, 2, 3]
blob = b''.join(struct.pack('<3f', *p) for p in pos) + b''.join(struct.pack('<3f', *n) for n in nrm) \
    + b''.join(struct.pack('<2f', *u) for u in uv0) + b''.join(struct.pack('<2f', *u) for u in uv1) \
    + b''.join(struct.pack('<4B', *w) for w in wind) + b''.join(struct.pack('<H', i) for i in idx)
write('resources/quad.bin', blob)
views = [(0, 48), (48, 48), (96, 32), (128, 32), (160, 16), (176, 12)]
def gltf(primitives, materials, extra_attrs=()):
    accessors = [
        {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [-0.5, 0, 0], "max": [0.5, 1, 0]},
        {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3"},
        {"bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC2"},
        {"bufferView": 3, "componentType": 5126, "count": 4, "type": "VEC2"},
        {"bufferView": 4, "componentType": 5121, "normalized": True, "count": 4, "type": "VEC4"},
        {"bufferView": 5, "componentType": 5123, "count": 6, "type": "SCALAR"},
    ]
    return {
        "asset": {"version": "2.0", "generator": "render-engine-kits fixture"},
        "scene": 0, "scenes": [{"nodes": list(range(len(primitives)))}],
        "nodes": [{"mesh": i, "translation": [i * 2.0, 0, 0]} for i in range(len(primitives))],
        "meshes": [{"primitives": [p]} for p in primitives],
        "materials": materials,
        "textures": [{"source": 0, "sampler": 0}],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 10497}],
        "images": [{"uri": "../../resources/white.png", "mimeType": "image/png"}],
        "buffers": [{"uri": "../../resources/quad.bin", "byteLength": len(blob)}],
        "bufferViews": [{"buffer": 0, "byteOffset": o, "byteLength": l} for o, l in views],
        "accessors": accessors,
    }
def prim(material, attrs):
    a = {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}
    a.update(attrs)
    return {"attributes": a, "indices": 5, "material": material, "mode": 4}
bark = {"name": "fixture-bark", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0, "roughnessFactor": 0.9}}
leaves = {"name": "fixture-leaves", "alphaMode": "MASK", "alphaCutoff": 0.4, "doubleSided": True,
          "pbrMetallicRoughness": {"baseColorFactor": [0.5, 0.8, 0.4, 1], "baseColorTexture": {"index": 0}, "metallicFactor": 0, "roughnessFactor": 0.8}}
write('scenes/fixture.kit.tree/default.gltf', dump(gltf([prim(0, {"_WIND": 4}), prim(1, {"_WIND": 4})], [bark, leaves])))
write('scenes/fixture.kit.tree/lod2.gltf', dump(gltf([prim(0, {"_WIND": 4})], [bark])))
baked = {"name": "fixture-baked", "extras": {"normalMapSpace": "object"},
         "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicRoughnessTexture": {"index": 0, "texCoord": 1}},
         "normalTexture": {"index": 0, "texCoord": 1}, "occlusionTexture": {"index": 0, "texCoord": 1},
         "emissiveFactor": [1, 0.5, 0], "emissiveTexture": {"index": 0},
         "extensions": {"KHR_materials_emissive_strength": {"emissiveStrength": 4}}}
write('scenes/fixture.kit.rock/lod2.baked.gltf', dump(gltf([prim(0, {"TEXCOORD_1": 3})], [baked])))
# An octahedral impostor (asset-tooling#1060): the layout in the material's extras, repeated as the
# piece's `impostor` in the descriptor; its quad stands in for the fallback quads.
impostor_layout = {"schema": "octahedral-impostor-v1", "layout": "hemi-octahedral", "frames": 4, "frameSize": 16,
                   "atlasSize": 64, "center": [0, 5.5, 0.25], "radius": 6.5, "depthRange": [-6.5, 6.5]}
impostor = {"name": "fixture-impostor", "alphaMode": "MASK", "alphaCutoff": 0.5,
            "extras": {"normalMapSpace": "object", "octahedralImpostor": impostor_layout},
            "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicRoughnessTexture": {"index": 0}, "roughnessFactor": 0.9},
            "normalTexture": {"index": 0}}
write('scenes/fixture.kit.tree/impostor.gltf', dump(gltf([prim(0, {})], [impostor])))

def asset(key, variant, scene=None, attachments=()):
    scene = scene or f"scenes/{key}/{variant}.gltf"
    return {"key": key, "variant": variant, "path": scene, "attachments": list(attachments),
            "resources": [{"path": "resources/quad.bin"}, {"path": "resources/white.png"}]}
descriptor_attachment = {"name": "fixture-descriptor", "mediaType": "application/json", "path": "attachments/descriptor.json"}
manifest = {"schemaVersion": 1, "profile": "gltf-resources-v1", "assets": [
    asset("fixture.kit.tree", "default", attachments=[descriptor_attachment]),
    asset("fixture.kit.tree", "lod1", "scenes/fixture.kit.tree/default.gltf"),
    asset("fixture.kit.tree", "lod2"),
    asset("fixture.kit.tree", "impostor"),
    asset("fixture.kit.tree-2", "default", "scenes/fixture.kit.tree/default.gltf"),
    asset("fixture.kit.tree-3", "default", "scenes/fixture.kit.tree/default.gltf"),
    asset("fixture.kit.tree-young", "default", "scenes/fixture.kit.tree/default.gltf"),
    asset("fixture.kit.rock", "default", "scenes/fixture.kit.rock/lod2.baked.gltf"),
    asset("fixture.kit.rock", "lod1", "scenes/fixture.kit.rock/lod2.baked.gltf"),
    asset("fixture.kit.rock", "lod2", "scenes/fixture.kit.rock/lod2.baked.gltf"),
    asset("fixture.kit.rock", "lod3", "scenes/fixture.kit.rock/lod2.baked.gltf"),
    asset("fixture.kit.rock", "lod2.baked"),
    asset("fixture.kit.rock", "lod3.baked", "scenes/fixture.kit.rock/lod2.baked.gltf"),
    asset("fixture.kit.rock", "impostor", "scenes/fixture.kit.rock/lod2.baked.gltf"),
    asset("fixture.kit.grass", "default", "scenes/fixture.kit.tree/default.gltf"),
    asset("fixture.kit.grass", "lod1", "scenes/fixture.kit.tree/lod2.gltf"),
    asset("fixture.kit.outcrop", "default", "scenes/fixture.kit.rock/lod2.baked.gltf"),
]}
write('manifest.json', dump(manifest))
descriptor = {
    "schema": "fixture-descriptor-v1",
    "units": "metre", "up": "+Y",
    "lodPolicy": {"schema": "kit-lod-chain-v1", "metric": "projected-bounding-sphere-height-fraction", "referenceFovYDegrees": 60,
                  "tiers": {"high": {"minScreenSizeScale": 1, "resolution": [1920, 1080]},
                            "mid": {"minScreenSizeScale": 1.5, "resolution": [1920, 1080]},
                            "low": {"minScreenSizeScale": 2, "resolution": [1280, 720]}}},
    "lodBake": {"recipe": "lod-bake-v1", "pages": [{"material": "fixture-baked", "edge": 512, "used": 0.5}]},
    "surfaceDetail": {"schema": "surface-detail-fields-v1", "release": "surface-detail", "materials": {
        "fixture-rock": {"detailNormal": {"map": "stone-rough", "key": "surface-detail.stone-rough", "tileMetres": 0.8, "uvScale": 4.5,
                                          "strength": 0.85, "fadeStart": 8, "fadeEnd": 24},
                         "moss": {"color": [0.07, 0.1, 0.035], "perceptualRoughness": 0.9, "amount": 1, "facing": 0.35,
                                  "softness": 0.25, "flatten": 0.6, "mask": "vertexColor.a"},
                         "wetness": {"amount": 1, "darkening": 0.45, "perceptualRoughness": 0.15, "mask": "texture.g"}}}},
    "assets": [
        {"key": "fixture.kit.tree", "kind": "oak", "individual": 1,
         "bounds": {"min": [-4, -0.3, -4], "max": [4, 10, 4]},
         "crown": {"center": [0, 6.5, 0.2], "radii": [3.5, 3, 3.75]},
         "lods": {"boundingSphere": {"center": [0, 5, 0], "radius": 8},
                  "levels": [{"variant": "default", "minScreenSize": 0.2309, "referenceMaxDistance": 60, "triangles": 4},
                             {"variant": "lod1", "minScreenSize": 0.0770, "referenceMaxDistance": 180, "triangles": 4},
                             {"variant": "lod2", "minScreenSize": 0.0513, "referenceMaxDistance": 270, "triangles": 2},
                             {"variant": "impostor", "minScreenSize": 0, "referenceMaxDistance": None, "triangles": 2}]},
         "impostor": impostor_layout},
        {"key": "fixture.kit.tree-2", "kind": "oak", "individual": 2},
        {"key": "fixture.kit.tree-3", "kind": "oak", "individual": 3},
        {"key": "fixture.kit.tree-young", "kind": "oak-young", "individual": 1},
        {"key": "fixture.kit.rock", "kind": "boulder",
         "bounds": {"min": [-1.5, 0, -1.5], "max": [1.5, 2, 1.5]},
         "lods": {"boundingSphere": {"center": [0, 1, 0], "radius": 2},
                  "levels": [{"variant": "default", "minScreenSize": 0.0577, "referenceMaxDistance": 60, "triangles": 2000},
                             {"variant": "lod1", "minScreenSize": 0, "referenceMaxDistance": None, "triangles": 1000}]},
         "lodChain": {"boundingSphere": {"center": [0, 1, 0], "radius": 2}, "coverage": "solid", "levels": [
             {"level": "lod0", "variant": "default", "triangles": 2000, "share": 1, "minScreenSize": 0.0577, "referenceMaxDistance": 60, "tiers": ["high", "mid"]},
             {"level": "lod1", "variant": "lod1", "triangles": 1000, "share": 0.5, "minScreenSize": 0.0192, "referenceMaxDistance": 180, "tiers": ["high", "mid", "low"], "silhouette": {"iou": 0.97, "pixels": 63}},
             {"level": "lod2", "variant": "lod2", "triangles": 400, "share": 0.2, "minScreenSize": 0.0087, "referenceMaxDistance": 400, "tiers": ["high", "mid", "low"], "silhouette": {"iou": 0.93, "pixels": 42}},
             {"level": "lod3", "variant": "lod3", "triangles": 120, "share": 0.06, "minScreenSize": 0, "referenceMaxDistance": None, "tiers": ["low"], "silhouette": {"iou": 0.9, "pixels": 24}},
             {"level": "impostor", "variant": "impostor", "triangles": 8, "share": 0.004, "minScreenSize": 0, "referenceMaxDistance": None, "tiers": ["high"]}]},
         # Only some of the descriptor's baked variants ship in this manifest.
         "lodBake": {"levels": [{"level": "lod1", "variant": "lod1.baked"},
                                {"level": "lod2", "variant": "lod2.baked", "triangles": 400, "texels": 128, "material": "fixture-baked"},
                                {"level": "lod3", "variant": "lod3.atlas"}]},
         "surfaceDetail": {"fixture-rock": {"uvScale": 6.25}}},
        {"key": "fixture.kit.grass", "kind": "grass-short", "collision": "none", "maxDistance": 60,
         "lods": {"boundingSphere": {"center": [0, 0.2, 0], "radius": 1.2},
                  "levels": [{"variant": "default", "minScreenSize": 0.0520, "referenceMaxDistance": 40, "triangles": 4},
                             {"variant": "lod1", "minScreenSize": 0, "referenceMaxDistance": 60, "triangles": 2}]}},
    ],
    "outcrops": {"frame": "the rock's foot on the ground", "entries": [
        {"key": "fixture.kit.outcrop", "kind": "outcrop", "bounds": {"min": [-6, -1, -6], "max": [6, 14, 6]}}]},
}
write('attachments/descriptor.json', dump(descriptor))
