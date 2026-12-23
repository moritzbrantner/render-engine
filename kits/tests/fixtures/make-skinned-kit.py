# Writes render-engine-kits' skinned fixture kit (kits/tests/fixtures/skinned-kit/, render-engine
# #667): a figure of boxes, a torso and two arms held out, on four joints, standing on a plate that
# is not skinned. Authored here, vertex by vertex, and CC0-1.0: no other asset is in it.
#   python3 kits/tests/fixtures/make-skinned-kit.py kits/tests/fixtures/skinned-kit
#
# What a reader can get wrong is in it on purpose:
# - an `armature` node above the root joint scales centimetres to metres, and a `shoulder` node
#   that is no joint hangs between `spine` and `arm.left`;
# - the skin lists its joints with children before parents;
# - `arm.left` rests turned (its bone runs along its own +Y);
# - the skinned mesh's node is moved, which glTF says not to apply.
import json, os, struct, sys
root = sys.argv[1]
def write(rel, data):
    p = os.path.join(root, rel); os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'wb' if isinstance(data, bytes) else 'w') as f: f.write(data)
def dump(obj): return json.dumps(obj, indent=1, sort_keys=False) + "\n"

# Where the joints are bound, in the mesh's own space (centimetres, up +Y, facing +Z). `hips`,
# `spine` and `arm.right` stand upright; `arm.left` is turned -90 degrees about Z.
QUARTER = 0.7071067811865476
JOINTS = ["arm.left", "arm.right", "spine", "hips"]
BOUND = {"hips": (0, 40, 0), "spine": (0, 80, 0), "arm.left": (30, 120, 0), "arm.right": (-30, 120, 0)}
def inverse_bind(name):  # column-major
    x, y, z = BOUND[name]
    if name == "arm.left":  # the inverse turn, +90 degrees: x' = -y, y' = x
        return [0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0, y, -x, -z, 1]
    return [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -x, -y, -z, 1]

pos, nrm, joints, weights, idx = [], [], [], [], []
def box(lo, hi, influence):
    """A box with flat faces; `influence(point)` is {joint: weight of 255}."""
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        for side in (0, 1):
            base = len(pos)
            corners = [(0, 0), (1, 0), (1, 1), (0, 1)]
            for a, b in (corners if side else corners[::-1]):
                p = [0, 0, 0]
                p[axis] = (lo, hi)[side][axis]; p[u] = (lo, hi)[a][u]; p[v] = (lo, hi)[b][v]
                n = [0, 0, 0]; n[axis] = 1 if side else -1
                pairs = [(JOINTS.index(j), w) for j, w in influence(p).items()]
                pairs += [(0, 0)] * (4 - len(pairs))
                pos.append(p); nrm.append(n)
                joints.append([j for j, _ in pairs]); weights.append([w for _, w in pairs])
            idx.extend(base + i for i in (0, 1, 2, 0, 2, 3))
box((-20, 0, -10), (20, 80, 10), lambda p: {"hips": 255} if p[1] == 0 else {"hips": 128, "spine": 127})
box((-20, 80, -10), (20, 130, 10), lambda p: {"hips": 128, "spine": 127} if p[1] == 80 else {"spine": 255})
box((-12, 135, -12), (12, 160, 12), lambda p: {"spine": 255})
box((22, 112, -8), (90, 128, 8), lambda p: {"arm.left": 255})
box((-90, 112, -8), (-22, 128, 8), lambda p: {"arm.right": 255})
figure = len(pos), len(idx)

# The plate: metres, in its own node's frame.
plate_pos, plate_idx = [(-0.5, 0, -0.5), (-0.5, 0, 0.5), (0.5, 0, 0.5), (0.5, 0, -0.5)], [0, 1, 2, 0, 2, 3]

views, blob = [], b''
def view(data):
    global blob
    blob += b'\0' * (-len(blob) % 4)
    views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)}); blob += data
    return len(views) - 1
def floats(rows): return b''.join(struct.pack(f'<{len(r)}f', *r) for r in rows)
def accessor(data, component, count, kind, **more):
    accessors.append({"bufferView": view(data), "componentType": component, "count": count, "type": kind, **more})
    return len(accessors) - 1
def bounds(points): return {"min": [min(c) for c in zip(*points)], "max": [max(c) for c in zip(*points)]}
accessors = []
vertices, indices = figure
figure_primitive = {"attributes": {
    "POSITION": accessor(floats(pos), 5126, vertices, "VEC3", **bounds(pos)),
    "NORMAL": accessor(floats(nrm), 5126, vertices, "VEC3"),
    "JOINTS_0": accessor(b''.join(struct.pack('<4B', *j) for j in joints), 5121, vertices, "VEC4"),
    "WEIGHTS_0": accessor(b''.join(struct.pack('<4B', *w) for w in weights), 5121, vertices, "VEC4", normalized=True)},
    "indices": accessor(struct.pack(f'<{indices}H', *idx), 5123, indices, "SCALAR"), "material": 0}
inverse_binds = accessor(floats(inverse_bind(j) for j in JOINTS), 5126, len(JOINTS), "MAT4")
plate_primitive = {"attributes": {
    "POSITION": accessor(floats(plate_pos), 5126, 4, "VEC3", **bounds(plate_pos)),
    "NORMAL": accessor(floats([(0, 1, 0)] * 4), 5126, 4, "VEC3")},
    "indices": accessor(struct.pack('<6H', *plate_idx), 5123, 6, "SCALAR"), "material": 1}

# Two clips (#668), between them every channel and interpolation. `wave` raises the left arm and
# lowers it again; `bow` bends at the spine to the figure's right, a quarter turn at 0.5 s, while
# the spine sinks 10 cm at that key and the trunk stretches.
def times(*keys): return accessor(floats([(k,) for k in keys]), 5126, len(keys), "SCALAR", min=[keys[0]], max=[keys[-1]])
def shorts(rows): return b''.join(struct.pack('<4h', *(round(c * 32767) for c in r)) for r in rows)
arm_down, upright, quarter = (0, 0, -QUARTER, QUARTER), (0, 0, 0, 1), (0, 0, QUARTER, QUARTER)
still, rate = (0, 0, 0, 0), (0, 0, 1.5, 0)
TARGETS = {"arm.left": 4, "spine": 2, "plate": 7}
def animation(name, *channels):
    samplers = [{"input": i, "output": o, "interpolation": mode} for _, _, i, o, mode in channels]
    targets = [{"sampler": s, "target": {"node": TARGETS[n], "path": p}} for s, (n, p, *_) in enumerate(channels)]
    return {"name": name, "samplers": samplers, "channels": targets}
three = times(0, 0.5, 1)
animations = [
    animation("wave",
        # Normalized shorts, as compressed kits have them.
        ("arm.left", "rotation", three, accessor(shorts([arm_down, upright, arm_down]), 5122, 3, "VEC4", normalized=True), "LINEAR"),
        # The plate is no joint: no skin's clip has this channel.
        ("plate", "translation", three, accessor(floats([(0, -0.05, 0), (0, 5, 0), (0, -0.05, 0)]), 5126, 3, "VEC3"), "LINEAR")),
    animation("bow",
        # Per key the tangent in, the rotation, the tangent out.
        ("spine", "rotation", three, accessor(floats([still, upright, rate, still, quarter, still, still, upright, still]), 5126, 9, "VEC4"), "CUBICSPLINE"),
        ("spine", "translation", three, accessor(floats([(0, 40, 0), (0, 30, 0), (0, 40, 0)]), 5126, 3, "VEC3"), "STEP"),
        ("spine", "scale", times(0, 1), accessor(floats([(1, 1, 1), (1, 1.2, 1)]), 5126, 2, "VEC3"), "LINEAR")),
]
write('resources/figure.bin', blob)

nodes = [
    {"name": "armature", "scale": [0.01, 0.01, 0.01], "children": [1]},
    {"name": "hips", "translation": [0, 40, 0], "children": [2]},
    {"name": "spine", "translation": [0, 40, 0], "children": [3, 5]},
    {"name": "shoulder", "translation": [10, 40, 0], "children": [4]},
    {"name": "arm.left", "translation": [20, 0, 0], "rotation": [0, 0, -QUARTER, QUARTER]},
    {"name": "arm.right", "translation": [-30, 40, 0]},
    {"name": "figure", "mesh": 0, "skin": 0, "translation": [7, 0, 0]},
    {"name": "plate", "mesh": 1, "translation": [0, -0.05, 0], "scale": [2, 1, 2]},
]
by_name = {n["name"]: i for i, n in enumerate(nodes)}
def matte(name, color): return {"name": name, "pbrMetallicRoughness": {"baseColorFactor": color, "metallicFactor": 0, "roughnessFactor": 0.9}}
write('scenes/fixture.kit.figure/default.gltf', dump({
    "asset": {"version": "2.0", "generator": "render-engine-kits make-skinned-kit.py",
              "copyright": "CC0-1.0, authored for render-engine"},
    "scene": 0, "scenes": [{"nodes": [0, 6, 7]}], "nodes": nodes,
    "meshes": [{"primitives": [figure_primitive]}, {"primitives": [plate_primitive]}],
    "skins": [{"joints": [by_name[j] for j in JOINTS], "inverseBindMatrices": inverse_binds, "skeleton": 1}],
    "animations": animations,
    "materials": [matte("fixture-figure", [0.8, 0.3, 0.2, 1]), matte("fixture-plate", [0.1, 0.1, 0.12, 1])],
    "buffers": [{"uri": "../../resources/figure.bin", "byteLength": len(blob)}],
    "bufferViews": views, "accessors": accessors}))
write('manifest.json', dump({"schemaVersion": 1, "profile": "gltf-resources-v1", "assets": [
    {"key": "fixture.kit.figure", "variant": "default", "path": "scenes/fixture.kit.figure/default.gltf",
     "attachments": [], "resources": [{"path": "resources/figure.bin"}]}]}))
