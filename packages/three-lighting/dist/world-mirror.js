// One World for both browser lanes (render-engine#551): a consumer compiled to wasm builds its
// render-engine `World` once. On WebGPU the engine draws it; on WebGL 2 the world is mirrored
// (`World::mirrored`) and this module keeps three.js objects in step with it: each frame the page
// applies the world's `mirror_changes` to a `WorldMirror` and renders `root` with `Lighting`.
//
// The world's bookkeeping stays in Rust (`src/mirror.rs`): handles and their lifetimes, which
// batch each instance draws in (per mesh, material, fade, shadow casting and 64 m cell), dense
// rows and bounding spheres. Here a batch is an InstancedMesh (a blended or skinned instance a
// Mesh of its own), its rows are written where they are sent, and three.js culls it by the sphere
// it is sent; `Lighting`'s `ShadowCulling` culls its instances per shadow view.
//
// Commands (`src/mirror.rs` documents each): mesh, setMesh, positionsNormals, texture,
// writeTexture, anisotropy, material, skin, batch, rows, count, the grass (grassSpecies,
// grassScatter, grassTile; #551 slice 2: a `GrassField` places and draws it, #304), the drops,
// and with `World::mirror_frame` the scene's environment and the frame (scene and view settings,
// slice 4), which `prepare` sets on `Lighting` and the grass field.
import { Bone, BufferAttribute, BufferGeometry, CompressedTexture, DataArrayTexture, DetachedBindMode, Group, InstancedBufferAttribute, InstancedMesh, Matrix4, RGBA_BPTC_Format, RGBAFormat, Skeleton, SkinnedMesh, Sphere, UnsignedByteType, Vector3, } from 'three';
import { GrassField, LitMaterial, WaterMaterial, applySampler, cubemapFromImage, samplerAnisotropy, textureFromData, } from './index.js';
const ROW_WORDS = 22;
/** render-engine's `MAX_CASCADES`. */
const MAX_CASCADES = 4;
/** Frees the GPU buffers only `geometry` holds: the attributes it shares are taken off first. */
function disposeWrapper(geometry, own) {
    for (const name of Object.keys(geometry.attributes))
        if (!own.includes(name))
            geometry.deleteAttribute(name);
    geometry.setIndex(null);
    geometry.dispose();
}
/**
 * The three.js side of a mirrored render-engine `World` (#551). Add `root` to the scene that
 * `Lighting.render` draws, and `apply` the world's changes before each frame's render.
 */
export class WorldMirror {
    /** Every batch of the world, as three.js objects. */
    root = new Group();
    #meshes = new Map();
    #textures = new Map();
    #materials = new Map();
    #skins = new Map();
    #batches = new Map();
    #anisotropy = 1;
    #data = new Uint8Array(0);
    // The grass (slice 2): the field, made with the first grass command; the page's tile handles by
    // the world's ids; the scatter as it crossed, set again when a mesh or material it draws is.
    #grassOptions;
    #grass = null;
    #tiles = new Map();
    #scatter = null;
    #scatterStale = false;
    // The frame (slice 4): the scene's environment maps, the last scene and view settings.
    #environment = null;
    #scene = null;
    #view = null;
    constructor({ grass = {} } = {}) {
        this.root.name = 'WorldMirror';
        this.root.matrixAutoUpdate = false;
        this.#grassOptions = grass;
    }
    /** The world's grass field, once it has grass (species or tiles). */
    get grass() {
        return this.#grass;
    }
    /** The last frame's scene (`World::mirror_frame`), as `applyScene` takes it. */
    get scene() {
        return this.#scene;
    }
    /** The view settings the frames last carried. */
    get view() {
        return this.#view;
    }
    /** The scene's environment cube maps, when the frames carried them. */
    get environment() {
        return this.#environment;
    }
    /**
     * Sets `lighting` to the last frame (`World::mirror_frame`): the scene (`applyScene`), its
     * environment cube maps at the scene's intensity, and the view settings (`applyView`: wind,
     * water effects, height fog, cloud shadows, colour grading and dither); then updates the grass
     * field for `camera` drawing `height` pixels high, at the view's `GrassView` (hidden when it
     * has none). The WebGL 2 lane's `Renderer::prepare`: call it after `apply`, with the camera the
     * frame renders with (`sceneCamera` or the page's own), then `lighting.render`.
     */
    prepare(lighting, camera, height) {
        const s = this.#scene;
        if (s) {
            applyScene(lighting, s);
            if (s.environment && this.#environment)
                lighting.environment = { ...this.#environment, intensity: s.environment.intensity };
        }
        if (this.#view)
            applyView(lighting, this.#view);
        const field = this.#grass;
        if (!field)
            return;
        if (this.#view) {
            field.visible = this.#view.grass !== null;
            if (this.#view.grass)
                field.view = this.#view.grass;
        }
        if (field.visible)
            field.update(camera, height);
    }
    /** Batches drawn now. */
    get batchCount() {
        return this.#batches.size;
    }
    /** The geometry of mesh `id`, the texture or material of `id` (for tests and tools). */
    geometry(id) {
        return this.#meshes.get(id)?.geometry;
    }
    texture(id) {
        return this.#textures.get(id)?.texture;
    }
    material(id) {
        return this.#materials.get(id)?.base;
    }
    /** Batch `id`'s object. */
    batch(id) {
        return this.#batches.get(id)?.object;
    }
    /** Every texture still alive, for `applyTextureQuality`. */
    textures() {
        return [...this.#textures.values()].map((t) => t.texture);
    }
    /** Applies one `World::mirror_changes`, in order. */
    apply(changes) {
        const start = performance.now();
        const commands = typeof changes.commands === 'string' ? JSON.parse(changes.commands) : changes.commands;
        // Typed views need 4-byte alignment; a Node Buffer or a wasm view may not have it.
        this.#data = changes.data.byteOffset % 4 === 0 ? changes.data : changes.data.slice();
        const work = { commands: commands.length, rows: 0, uploadBytes: 0, batches: 0, drops: 0, ms: 0 };
        for (const c of commands) {
            switch (c.op) {
                case 'mesh':
                case 'setMesh':
                    work.uploadBytes += this.#mesh(c);
                    break;
                case 'positionsNormals':
                    work.uploadBytes += this.#positionsNormals(c);
                    break;
                case 'texture':
                    work.uploadBytes += this.#texture(c);
                    break;
                case 'writeTexture':
                    work.uploadBytes += this.#writeTexture(c);
                    break;
                case 'anisotropy':
                    this.#setAnisotropy(c.level);
                    break;
                case 'material':
                    this.#material(c);
                    break;
                case 'skin':
                    this.#skin(c);
                    break;
                case 'batch':
                    this.#batch(c);
                    work.batches++;
                    break;
                case 'rows':
                    work.rows += this.#rows(c.rows);
                    break;
                case 'count':
                    this.#count(c);
                    break;
                case 'dropBatch':
                    this.#dropBatch(c.id);
                    work.drops++;
                    break;
                case 'dropMesh':
                    this.#dropMesh(c.id);
                    break;
                case 'dropTexture':
                    this.#dropTexture(c.id);
                    break;
                case 'dropMaterial':
                    this.#dropMaterial(c.id);
                    break;
                case 'dropSkin':
                    this.#skins.delete(c.id);
                    break;
                case 'grassSpecies':
                    this.#field().setSpecies(c.species);
                    break;
                case 'grassScatter':
                    // Its meshes and materials came before it.
                    this.#scatter = c.species;
                    this.#setScatter();
                    break;
                case 'grassTile':
                    work.uploadBytes += this.#grassTile(c);
                    break;
                case 'dropGrassTile': {
                    const handle = this.#tiles.get(c.id);
                    if (handle !== undefined)
                        this.#grass?.removeTile(handle);
                    this.#tiles.delete(c.id);
                    break;
                }
                case 'environment':
                    work.uploadBytes += this.#setEnvironment(c);
                    break;
                case 'frame':
                    this.#scene = c.scene;
                    if (c.view)
                        this.#view = c.view;
                    break;
                default:
                    throw new Error(`WorldMirror: unknown command ${c.op}`);
            }
        }
        if (this.#scatterStale)
            this.#setScatter();
        this.#data = new Uint8Array(0);
        work.ms = performance.now() - start;
        return work;
    }
    /** Every batch, mesh, texture and material, freed. */
    dispose() {
        for (const id of [...this.#batches.keys()])
            this.#dropBatch(id);
        for (const m of this.#materials.values()) {
            m.base.dispose();
            m.fading?.dispose();
        }
        for (const m of this.#meshes.values())
            m.geometry.dispose();
        for (const t of this.#textures.values())
            t.texture.dispose();
        this.#materials.clear();
        this.#meshes.clear();
        this.#textures.clear();
        this.#skins.clear();
        this.#grass?.removeFromParent();
        this.#grass?.dispose();
        this.#grass = null;
        this.#tiles.clear();
        this.#scatter = null;
        this.#environment?.diffuse.dispose();
        this.#environment?.specular.dispose();
        this.#environment = null;
    }
    // Grass.
    /** The grass field, made on first use. */
    #field() {
        if (!this.#grass) {
            this.#grass = new GrassField(this.#grassOptions);
            this.#grass.name = 'grass';
            this.root.add(this.#grass);
        }
        return this.#grass;
    }
    #grassTile(c) {
        const heights = this.#floats(c.heights, 1);
        const coverage = this.#bytes(c.coverage, 4);
        const scatter = c.scatter ? this.#bytes(c.scatter, 4) : null;
        const handle = this.#field().addTile({ origin: c.origin, size: c.size, samples: c.samples, heights, coverage, scatter, split: c.split });
        this.#tiles.set(c.id, handle);
        return heights.byteLength + coverage.byteLength + (scatter?.byteLength ?? 0);
    }
    /** The scatter with its parts' geometries and fading materials (as the engine draws every placement dithering). */
    #setScatter() {
        this.#scatterStale = false;
        const species = this.#scatter ?? [];
        const resolved = species.map((s) => ({
            ...s,
            levels: s.levels.map((l) => ({
                distance: l.distance,
                parts: l.parts.map(([mesh, material]) => {
                    const geometry = this.#meshes.get(mesh)?.geometry;
                    const m = this.#materials.get(material);
                    if (!geometry || !m)
                        throw new Error(`WorldMirror: the scatter draws mesh ${mesh} with material ${material}, which are not in the world`);
                    return { geometry, material: this.#fading(m) };
                }),
            })),
        }));
        if (resolved.length > 0 || this.#grass)
            this.#field().setScatter(resolved);
    }
    /** Whether the scatter draws mesh or material `id`. */
    #scatterUses(key, id) {
        return this.#scatter?.some((s) => s.levels.some((l) => l.parts.some((p) => p[key] === id))) ?? false;
    }
    // The frame.
    #setEnvironment(c) {
        this.#environment?.diffuse.dispose();
        this.#environment?.specular.dispose();
        this.#environment = null;
        if (!c.diffuse || !c.specular)
            return 0;
        let bytes = 0;
        const cube = (m) => {
            const rgb9e5 = m.format === 'rgb9e5ufloat';
            const levels = m.levels.map((span, i) => {
                const data = this.#bytes(span);
                bytes += data.byteLength;
                const side = Math.max(1, m.size >> i);
                const face = data.byteLength / 6;
                const faces = Array.from({ length: 6 }, (_, f) => {
                    const slice = data.slice(f * face, (f + 1) * face);
                    return rgb9e5 ? new Uint32Array(slice.buffer) : new Uint16Array(slice.buffer);
                });
                return { width: side, height: side, depth: 1, faces };
            });
            return cubemapFromImage({ vkFormat: rgb9e5 ? 123 : 97, faceCount: 6, levels });
        };
        this.#environment = { diffuse: cube(c.diffuse), specular: cube(c.specular) };
        return bytes;
    }
    // Data views (copied: the changes' bytes are not kept).
    /** `count` elements of `width` floats each. */
    #floats([offset, count], width) {
        return new Float32Array(this.#data.buffer, this.#data.byteOffset + offset, count * width).slice();
    }
    #u32([offset, count]) {
        return new Uint32Array(this.#data.buffer, this.#data.byteOffset + offset, count);
    }
    #bytes([offset, count], width = 1) {
        return this.#data.slice(offset, offset + count * width);
    }
    // Meshes.
    #mesh(c) {
        const g = new BufferGeometry();
        g.setAttribute('position', new BufferAttribute(this.#floats(c.positions, 3), 3));
        if (c.normals)
            g.setAttribute('normal', new BufferAttribute(this.#floats(c.normals, 3), 3));
        if (c.uvs)
            g.setAttribute('uv', new BufferAttribute(this.#floats(c.uvs, 2), 2));
        if (c.uvs1)
            g.setAttribute('uv1', new BufferAttribute(this.#floats(c.uvs1, 2), 2));
        if (c.tangents)
            g.setAttribute('tangent', new BufferAttribute(this.#floats(c.tangents, 4), 4));
        if (c.colors)
            g.setAttribute('color', new BufferAttribute(this.#floats(c.colors, 4), 4));
        if (c.joints) {
            const [offset, count] = c.joints;
            const joints = new Uint16Array(this.#data.buffer, this.#data.byteOffset + offset, count * 4).slice();
            g.setAttribute('skinIndex', new BufferAttribute(joints, 4));
        }
        if (c.weights)
            g.setAttribute('skinWeight', new BufferAttribute(this.#floats(c.weights, 4), 4));
        if (c.wind)
            g.setAttribute('_wind', new BufferAttribute(this.#bytes(c.wind, 4), 4, true));
        if (c.surfaceMask)
            g.setAttribute('_surface_mask', new BufferAttribute(this.#bytes(c.surfaceMask, 4), 4, true));
        if (c.surfaceMask1)
            g.setAttribute('_surface_mask_1', new BufferAttribute(this.#bytes(c.surfaceMask1, 4), 4, true));
        g.setIndex(new BufferAttribute(this.#u32(c.indices).slice(), 1));
        g.boundingSphere = new Sphere(new Vector3(c.sphere[0], c.sphere[1], c.sphere[2]), c.sphere[3]);
        const old = this.#meshes.get(c.id);
        if (!old) {
            this.#meshes.set(c.id, { geometry: g, batches: new Set() });
        }
        else {
            // Same handle, new data: every batch drawing or casting with it takes the new geometry.
            const previous = old.geometry;
            old.geometry = g;
            for (const b of old.batches)
                this.#fit(b);
            previous.dispose();
            if (this.#scatterUses(0, c.id))
                this.#scatterStale = true;
        }
        let bytes = 0;
        for (const a of Object.values(g.attributes))
            bytes += a.array.byteLength;
        return bytes + g.index.array.byteLength;
    }
    #positionsNormals(c) {
        const g = this.#meshes.get(c.id).geometry;
        const positions = g.getAttribute('position');
        const normals = g.getAttribute('normal');
        positions.array.set(this.#floats(c.positions, 3));
        positions.needsUpdate = true;
        if (normals) {
            normals.array.set(this.#floats(c.normals, 3));
            normals.needsUpdate = true;
        }
        g.boundingSphere = new Sphere(new Vector3(c.sphere[0], c.sphere[1], c.sphere[2]), c.sphere[3]);
        return positions.array.byteLength * 2;
    }
    #dropMesh(id) {
        this.#meshes.get(id)?.geometry.dispose();
        this.#meshes.delete(id);
    }
    // Textures.
    #texture(c) {
        const levels = c.levels.map((l) => this.#bytes(l));
        let texture;
        if (c.layers > 1) {
            // A layered surface's library array (render-engine#549): level 0 of every layer; WebGL 2
            // builds the mips, as three-lighting's `layerArray` does.
            if (!c.format.startsWith('rgba8unorm'))
                throw new Error(`WorldMirror: a ${c.format} texture array is not drawn on WebGL 2 (RGBA8)`);
            const array = new DataArrayTexture(levels[0], c.width, c.height, c.layers);
            array.format = RGBAFormat;
            array.type = UnsignedByteType;
            texture = applySampler(array, { srgb: c.format.endsWith('srgb'), sampler: c.sampler, mipmapped: c.mipmapped, anisotropy: this.#anisotropy });
            texture.generateMipmaps = c.mipmapped;
        }
        else if (c.format === 'rgba8unorm' || c.format === 'rgba8unorm-srgb') {
            texture = textureFromData({
                width: c.width,
                height: c.height,
                srgb: c.format === 'rgba8unorm-srgb',
                levels,
                sampler: c.sampler,
                anisotropy: this.#anisotropy,
            });
        }
        else if (c.format === 'bc7-rgba-unorm' || c.format === 'bc7-rgba-unorm-srgb') {
            // BC7 needs EXT_texture_compression_bptc, as the engine needs BC on the device.
            const mipmaps = levels.map((data, i) => ({ data, width: Math.max(1, c.width >> i), height: Math.max(1, c.height >> i) }));
            texture = applySampler(new CompressedTexture(mipmaps, c.width, c.height, RGBA_BPTC_Format), {
                srgb: c.format.endsWith('srgb'),
                sampler: c.sampler,
                mipmapped: levels.length > 1,
                anisotropy: this.#anisotropy,
            });
        }
        else {
            throw new Error(`WorldMirror: texture format ${c.format} is not drawn on WebGL 2 (RGBA8 or BC7)`);
        }
        this.#textures.set(c.id, { texture, live: true, users: 0 });
        return levels.reduce((n, l) => n + l.byteLength, 0);
    }
    #writeTexture(c) {
        const t = this.#textures.get(c.id).texture;
        const pixels = this.#bytes(c.pixels);
        const [x0, y0] = c.origin;
        const [w, h] = c.size;
        const level0 = t.image.data;
        for (let y = 0; y < h; y++)
            level0.set(pixels.subarray(y * w * 4, (y + 1) * w * 4), ((y0 + y) * t.image.width + x0) * 4);
        t.needsUpdate = true;
        return pixels.byteLength;
    }
    #setAnisotropy(level) {
        this.#anisotropy = level;
        for (const { texture } of this.#textures.values()) {
            const sampler = texture.userData.sampler;
            if (!sampler || sampler.anisotropyClamp != null)
                continue;
            const anisotropy = samplerAnisotropy(sampler, level);
            if (texture.anisotropy !== anisotropy) {
                texture.anisotropy = anisotropy;
                texture.needsUpdate = true;
            }
        }
    }
    #dropTexture(id) {
        const t = this.#textures.get(id);
        if (!t)
            return;
        t.live = false;
        this.#release(id);
    }
    #release(id) {
        const t = this.#textures.get(id);
        if (t && !t.live && t.users === 0) {
            t.texture.dispose();
            this.#textures.delete(id);
        }
    }
    // Materials.
    /** `params` with each `{ $texture: id }` the texture it names, and the ids it named. */
    #resolve(value, ids) {
        if (Array.isArray(value))
            return value.map((v) => this.#resolve(v, ids));
        if (value === null || typeof value !== 'object')
            return value;
        const record = value;
        if (typeof record.$texture === 'number') {
            const t = this.#textures.get(record.$texture);
            if (!t)
                throw new Error(`WorldMirror: a material binds texture ${record.$texture}, which is not in the world`);
            ids.push(record.$texture);
            return t.texture;
        }
        return Object.fromEntries(Object.entries(record).map(([k, v]) => [k, this.#resolve(v, ids)]));
    }
    #material(c) {
        const textures = [];
        let entry;
        if (c.water) {
            entry = { base: new WaterMaterial(c.water), fading: null, params: null, water: true, textures, batches: new Set() };
        }
        else {
            const params = this.#resolve(c.lit, textures);
            entry = { base: new LitMaterial(params), fading: null, params, water: false, textures, batches: new Set() };
        }
        for (const id of textures)
            this.#textures.get(id).users++;
        const old = this.#materials.get(c.id);
        this.#materials.set(c.id, entry);
        if (old) {
            entry.batches = old.batches;
            for (const b of entry.batches)
                b.object.material = this.#batchMaterial(b);
            this.#freeMaterial(old);
            if (this.#scatterUses(1, c.id))
                this.#scatterStale = true;
        }
    }
    #batchMaterial(b) {
        const m = this.#materials.get(b.material);
        if (!b.fade || m.water)
            return m.base;
        return this.#fading(m);
    }
    /** The variant fading instances draw with (`instanceFade`). */
    #fading(m) {
        m.fading ??= new LitMaterial({ ...m.params, instanceFade: true });
        return m.fading;
    }
    #freeMaterial(m) {
        m.base.dispose();
        m.fading?.dispose();
        for (const id of m.textures) {
            const t = this.#textures.get(id);
            if (t)
                t.users--;
            this.#release(id);
        }
    }
    #dropMaterial(id) {
        const m = this.#materials.get(id);
        if (!m)
            return;
        this.#materials.delete(id);
        this.#freeMaterial(m);
    }
    // Skins: a three Skeleton whose bones' world matrices are the palette (kept outside the scene
    // graph, so nothing recomputes them) and inverses identity, so it skins with the palette.
    #skin(c) {
        const palette = this.#floats(c.joints, 1);
        const joints = palette.length / 16;
        const old = this.#skins.get(c.id);
        if (old && old.skeleton.bones.length === joints) {
            old.skeleton.bones.forEach((b, i) => b.matrixWorld.fromArray(palette, i * 16));
            return;
        }
        const bones = Array.from({ length: joints }, (_, i) => {
            const bone = new Bone();
            bone.matrixAutoUpdate = false;
            bone.matrixWorldAutoUpdate = false;
            bone.matrixWorld.fromArray(palette, i * 16);
            return bone;
        });
        const skeleton = new Skeleton(bones, bones.map(() => new Matrix4()));
        const batches = old?.batches ?? new Set();
        this.#skins.set(c.id, { skeleton, batches });
        for (const b of batches)
            b.object.bind(skeleton, new Matrix4());
    }
    // Batches.
    #batch(c) {
        const mesh = this.#meshes.get(c.mesh);
        if (!mesh)
            throw new Error(`WorldMirror: batch ${c.id} draws mesh ${c.mesh}, which is not in the world`);
        const b = {
            id: c.id,
            kind: c.kind,
            mesh: c.mesh,
            material: c.material,
            skin: c.skin,
            fade: c.fade,
            shadow: c.shadow,
            object: null,
            wrapper: null,
            uses: new Set(),
            capacity: 0,
        };
        this.#materials.get(c.material).batches.add(b);
        if (c.kind === 'skinned') {
            const skin = this.#skins.get(c.skin);
            const object = new SkinnedMesh(mesh.geometry, this.#batchMaterial(b));
            object.bindMode = DetachedBindMode;
            object.bind(skin.skeleton, new Matrix4());
            // A posed skin may leave its bind pose's sphere.
            object.frustumCulled = false;
            skin.batches.add(b);
            b.object = object;
            b.capacity = 1;
        }
        else {
            const object = new InstancedMesh(mesh.geometry, this.#batchMaterial(b), 1);
            object.instanceColor = new InstancedBufferAttribute(new Float32Array(3).fill(1), 3);
            object.count = 0;
            // Mirrored instances (a negative determinant): three.js turns the winding by the object's
            // matrix, so the object mirrors and the rows are sent in its frame.
            if (c.mirrored)
                object.matrix.makeScale(-1, 1, 1);
            b.object = object;
            b.capacity = 1;
        }
        b.object.matrixAutoUpdate = false;
        b.object.matrixWorldAutoUpdate = true;
        this.#batches.set(c.id, b);
        this.#fit(b);
        this.root.add(b.object);
    }
    /** The batch's geometry (its mesh's, or a fading wrapper of it) and shadow proxies. */
    #fit(b) {
        const mesh = this.#meshes.get(b.mesh);
        mesh.batches.add(b);
        b.uses.add(b.mesh);
        if (b.fade && b.kind !== 'skinned') {
            const fade = b.wrapper?.getAttribute('instanceFade') ??
                new InstancedBufferAttribute(new Float32Array(b.capacity).fill(1), 1);
            const wrapper = new BufferGeometry();
            for (const [name, a] of Object.entries(mesh.geometry.attributes))
                wrapper.setAttribute(name, a);
            wrapper.setIndex(mesh.geometry.index);
            wrapper.setAttribute('instanceFade', fade);
            wrapper.boundingSphere = mesh.geometry.boundingSphere;
            // The old wrapper's VAO goes; its attributes are shared or moved here.
            if (b.wrapper)
                disposeWrapper(b.wrapper, []);
            b.wrapper = wrapper;
            b.object.geometry = wrapper;
        }
        else {
            b.object.geometry = mesh.geometry;
        }
        const u = b.object.userData;
        u.notShadowCaster = !b.shadow.casts;
        if (b.shadow.cascades < MAX_CASCADES)
            u.shadowCascades = b.shadow.cascades;
        else
            delete u.shadowCascades;
        if (b.shadow.proxies.some((p) => p !== null)) {
            // A cascade without a proxy casts the batch's own geometry (`shadowGeometry`'s fallback).
            u.shadowGeometry = b.shadow.proxies.map((p) => {
                if (p === null)
                    return null;
                const proxy = this.#meshes.get(p);
                proxy.batches.add(b);
                b.uses.add(p);
                return proxy.geometry;
            });
        }
        else
            delete u.shadowGeometry;
    }
    /** Grows an instanced batch to hold `rows` rows (doubling). */
    #reserve(b, rows) {
        if (rows <= b.capacity || b.kind === 'skinned')
            return;
        const capacity = Math.max(rows, b.capacity * 2);
        const object = b.object;
        const matrices = new Float32Array(capacity * 16);
        matrices.set(object.instanceMatrix.array);
        const colors = new Float32Array(capacity * 3).fill(1);
        colors.set(object.instanceColor.array);
        // Frees the old per-instance buffers (three's InstancedMesh dispose), then swaps them.
        object.dispose();
        object.instanceMatrix = new InstancedBufferAttribute(matrices, 16);
        object.instanceColor = new InstancedBufferAttribute(colors, 3);
        if (b.wrapper) {
            const fades = new Float32Array(capacity).fill(1);
            fades.set(b.wrapper.getAttribute('instanceFade').array);
            const old = b.wrapper;
            const grown = new BufferGeometry();
            for (const [name, a] of Object.entries(old.attributes))
                if (name !== 'instanceFade')
                    grown.setAttribute(name, a);
            grown.setIndex(old.index);
            grown.setAttribute('instanceFade', new InstancedBufferAttribute(fades, 1));
            grown.boundingSphere = old.boundingSphere;
            disposeWrapper(old, ['instanceFade']);
            b.wrapper = grown;
            object.geometry = grown;
        }
        b.capacity = capacity;
        // Every row is uploaded with the new buffers.
        this.#dirty.delete(b);
    }
    /** Rows written per batch in this `apply`: the range its buffers upload. */
    #dirty = new Map();
    #rows(span) {
        const words = this.#u32([span[0], span[1]]);
        const floats = new Float32Array(words.buffer, words.byteOffset, words.length);
        const n = words.length / ROW_WORDS;
        for (let r = 0; r < n; r++) {
            const at = r * ROW_WORDS;
            const b = this.#batches.get(words[at]);
            const row = words[at + 1];
            if (b.kind !== 'instanced') {
                // One instance: its matrix is the object's, so three.js sorts and culls it there; the
                // instance stays at the identity.
                b.object.matrix.fromArray(floats, at + 2);
                if (b.kind === 'single')
                    this.#write(b, 0, floats, at, false);
                continue;
            }
            this.#reserve(b, row + 1);
            this.#write(b, row, floats, at, true);
        }
        for (const [b, [lo, hi]] of this.#dirty) {
            const object = b.object;
            const ranges = [
                [object.instanceMatrix, 16],
                [object.instanceColor, 3],
            ];
            if (b.wrapper)
                ranges.push([b.wrapper.getAttribute('instanceFade'), 1]);
            for (const [attribute, width] of ranges) {
                attribute.addUpdateRange(lo * width, (hi - lo + 1) * width);
                attribute.needsUpdate = true;
            }
        }
        this.#dirty.clear();
        return n;
    }
    /** Row `row`'s matrix (unless `matrix` is false: a batch of one), tint and fade. */
    #write(b, row, floats, at, matrix) {
        const object = b.object;
        if (matrix)
            object.instanceMatrix.array.set(floats.subarray(at + 2, at + 18), row * 16);
        object.instanceColor.array.set(floats.subarray(at + 18, at + 21), row * 3);
        if (b.wrapper)
            b.wrapper.getAttribute('instanceFade').array[row] = floats[at + 21];
        const range = this.#dirty.get(b);
        if (range) {
            range[0] = Math.min(range[0], row);
            range[1] = Math.max(range[1], row);
        }
        else
            this.#dirty.set(b, [row, row]);
    }
    #count(c) {
        const b = this.#batches.get(c.id);
        if (!(b.object instanceof InstancedMesh))
            return;
        this.#reserve(b, c.count);
        b.object.count = c.count;
        b.object.boundingSphere = new Sphere(new Vector3(c.sphere[0], c.sphere[1], c.sphere[2]), c.sphere[3]);
    }
    #dropBatch(id) {
        const b = this.#batches.get(id);
        if (!b)
            return;
        this.#batches.delete(id);
        b.object.removeFromParent();
        if (b.object instanceof InstancedMesh)
            b.object.dispose();
        if (b.wrapper)
            disposeWrapper(b.wrapper, ['instanceFade']);
        for (const m of b.uses)
            this.#meshes.get(m)?.batches.delete(b);
        this.#materials.get(b.material)?.batches.delete(b);
        if (b.skin !== null)
            this.#skins.get(b.skin)?.batches.delete(b);
    }
}
const IDENTITY = new Matrix4().elements;
/**
 * Sets `lighting` to render-engine's `scene` (`render_engine::mirror::scene_json`): exposure, tone
 * mapping, shadow filter, clear colour, sun and cascades, moon, sky, lights, ambient light, fog
 * and time. The shadow map sizes are `Lighting`'s constructor options (`sceneLightingOptions`);
 * the environment map's cube maps are the page's (`loadCubemap`): a scene with one keeps
 * `lighting.environment`'s maps at the scene's intensity, one without clears it.
 */
export function applyScene(lighting, scene) {
    const s = typeof scene === 'string' ? JSON.parse(scene) : scene;
    lighting.ev100 = s.ev100;
    lighting.shadowFilter = s.shadowFilter;
    lighting.tonemapping = s.tonemapping;
    lighting.clearColor = s.clearColor;
    lighting.sun = s.sun;
    lighting.minCasterTexels = s.minCasterTexels;
    lighting.cascadeUpdateIntervals = s.cascadeUpdateIntervals;
    lighting.moon = s.moon;
    lighting.sky = s.sky;
    lighting.pointLights = s.pointLights;
    lighting.spotLights = s.spotLights;
    lighting.ambient = s.ambient;
    lighting.fog = s.fog;
    lighting.time = s.time;
    if (!s.environment)
        lighting.environment = null;
    else if (lighting.environment)
        lighting.environment = { ...lighting.environment, intensity: s.environment.intensity };
    return s;
}
/**
 * Sets `lighting` to render-engine's view settings (`ViewSettings`, as `World::mirror_frame`
 * sends them): `wind`, `waterEffects`, `heightFog`, `cloudShadows`, `colorGrading` and
 * `debandDither`. The grass view is the grass field's (`WorldMirror.prepare`); a quality profile
 * resolved in Rust (`ResolvedQuality::apply_view`) has limited them already.
 */
export function applyView(lighting, view) {
    lighting.wind = view.wind;
    lighting.waterEffects = view.waterEffects;
    lighting.heightFog = view.heightFog;
    lighting.cloudShadows = view.cloudShadows;
    lighting.colorGrading = view.colorGrading;
    lighting.debandDither = view.debandDither;
}
/** `Lighting`'s constructor options for `scene`'s shadow maps. */
export function sceneLightingOptions(scene) {
    return { shadowMapSize: scene.shadowMapSize, pointShadowMapSize: scene.pointShadowMapSize };
}
/**
 * Points `camera` as `scene`'s camera looks (eye, target, vertical field of view, near plane), at
 * `aspect`. A page with its own camera skips it.
 */
export function sceneCamera(camera, scene, aspect = camera.aspect) {
    const c = scene.camera;
    camera.fov = (c.fovY * 180) / Math.PI;
    camera.near = c.near;
    camera.aspect = aspect;
    camera.position.set(...c.eye);
    camera.lookAt(...c.target);
    camera.updateProjectionMatrix();
    camera.updateMatrixWorld();
    return camera;
}
