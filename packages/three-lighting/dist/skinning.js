// Skinned instances in one draw: an `InstancedMesh` whose rows each have a pose of their own.
// Every palette is a range of one texture of joint matrices (`JointPalette`), and a row's first
// joint is the fourth value of its `instanceMatrix`, which an affine matrix leaves at 0
// (`skinnedModel` in shaders.ts reads it and puts the 0 back). The matrix is the one attribute
// every pass reads, so shadow proxies and the shadow views' stand-ins pose their rows with no
// buffer more.
import { DataTexture, FloatType, InstancedMesh, Matrix4, RGBAFormat } from 'three';
/** Joints a row of the texture holds, four texels each. */
const ROW_JOINTS = 64;
const ROW_FLOATS = ROW_JOINTS * 16;
/** Changed ranges between two uploads past which the whole texture goes up. */
const MAX_RANGES = 256;
/** Joint matrices of every skin, as three's renderer and `TemporalPass` read a `Skeleton`'s. */
export class JointPalette {
    boneMatrices = new Float32Array(ROW_FLOATS);
    boneTexture = this.#texture();
    /** The next upload is of the whole texture. */
    #whole = true;
    #texture() {
        const data = this.boneMatrices;
        const t = new DataTexture(data, ROW_JOINTS * 4, data.length / ROW_FLOATS, RGBAFormat, FloatType);
        t.onUpdate = () => {
            this.#whole = false;
        };
        t.needsUpdate = true;
        return t;
    }
    /** Sets the joints from `at` on (16 floats each), making room for them. */
    write(at, matrices) {
        const start = at * 16;
        const end = start + matrices.length;
        if (end > this.boneMatrices.length) {
            const rows = Math.max(Math.ceil(end / ROW_FLOATS), (2 * this.boneMatrices.length) / ROW_FLOATS);
            const grown = new Float32Array(rows * ROW_FLOATS);
            grown.set(this.boneMatrices);
            this.boneMatrices = grown;
            this.boneTexture.dispose();
            this.boneTexture = this.#texture();
            this.#whole = true;
        }
        this.boneMatrices.set(matrices, start);
        this.boneTexture.needsUpdate = true;
        // three takes ranges within a row, and none as all of it.
        for (let from = start; from < end && !this.#whole;) {
            const to = Math.min(end, (Math.floor(from / ROW_FLOATS) + 1) * ROW_FLOATS);
            this.boneTexture.addUpdateRange(from, to - from);
            this.#whole = this.boneTexture.updateRanges.length >= MAX_RANGES;
            from = to;
        }
        if (this.#whole)
            this.boneTexture.clearUpdateRanges();
    }
    /** The matrices are the palette: nothing to work out from bones. */
    update() { }
    dispose() {
        this.boneTexture.dispose();
    }
}
/** An `InstancedMesh` posed row by row from `skeleton` (see the top of this file). */
export class SkinnedInstances extends InstancedMesh {
    isSkinnedMesh = true;
    /** The palettes are in the mesh's own space. */
    bindMatrix = new Matrix4();
    bindMatrixInverse = new Matrix4();
    skeleton;
    constructor(geometry, material, count, skeleton) {
        super(geometry, material, count);
        this.skeleton = skeleton;
    }
}
/** An `InstancedMesh` for `count` rows of `mesh`'s, posed as they are. */
export function instancesLike(mesh, count) {
    return mesh instanceof SkinnedInstances
        ? new SkinnedInstances(mesh.geometry, mesh.material, count, mesh.skeleton)
        : new InstancedMesh(mesh.geometry, mesh.material, count);
}
