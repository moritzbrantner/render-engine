import { DataTexture, InstancedMesh, Matrix4 } from 'three';
import type { BufferGeometry, Material } from 'three';
/** Joint matrices of every skin, as three's renderer and `TemporalPass` read a `Skeleton`'s. */
export declare class JointPalette {
    #private;
    boneMatrices: Float32Array<ArrayBuffer>;
    boneTexture: DataTexture;
    /** Sets the joints from `at` on (16 floats each), making room for them. */
    write(at: number, matrices: ArrayLike<number>): void;
    /** The matrices are the palette: nothing to work out from bones. */
    update(): void;
    dispose(): void;
}
/** An `InstancedMesh` posed row by row from `skeleton` (see the top of this file). */
export declare class SkinnedInstances extends InstancedMesh {
    readonly isSkinnedMesh = true;
    /** The palettes are in the mesh's own space. */
    readonly bindMatrix: Matrix4;
    readonly bindMatrixInverse: Matrix4;
    readonly skeleton: JointPalette;
    constructor(geometry: BufferGeometry, material: Material | Material[], count: number, skeleton: JointPalette);
}
/** An `InstancedMesh` for `count` rows of `mesh`'s, posed as they are. */
export declare function instancesLike(mesh: InstancedMesh, count: number): InstancedMesh;
