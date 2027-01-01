import type { BatchedMesh, Camera, InstancedMesh, Material, Object3D } from 'three';
export declare class PassLists {
    #private;
    /** How many nodes the last `walk` visited (a hidden node counts, what is below it does not). */
    nodes: number;
    /** Every node with a material and that material, in walk order. */
    materials: [Object3D, Material | Material[]][];
    /** The visible InstancedMeshes that draw an instance and cast (`ShadowCulling`). */
    instanced: InstancedMesh[];
    /** The visible three.js lights the last `walk` listed: three counts them into the programs a pass draws. */
    get lights(): Object3D[];
    /** Whether the last `list` holds nothing that draws (three.js lights at most). */
    empty: boolean;
    /** The visible BatchedMeshes that cast (`ShadowCulling`). */
    batched: BatchedMesh[];
    /**
     * Walks `scene` once: `material(node, its material)` runs for each visited node that has one,
     * and the visible ones that draw are kept for `list`. A hidden node's subtree draws nothing and
     * is not visited (#177), except below an `LOD`, which shows and hides its levels per camera;
     * with `all` every node is (`Lighting.prepare` compiles hidden objects' materials too).
     * `notCaster(node)` says which InstancedMeshes and BatchedMeshes cast nothing.
     */
    walk(scene: Object3D, material: (node: Object3D, material: Material | Material[]) => void, notCaster: (node: Object3D) => boolean, all?: boolean): void;
    /** Before the frame's passes: the listed nodes give up their children, which are listed too. */
    enter(scene: Object3D): void;
    /** After the passes: the scene and every listed node have their children back. */
    leave(scene: Object3D): void;
    /**
     * The children `scene` takes for a pass through `camera` (its matrices set), between `enter`
     * and `leave`: the listed nodes that draw now and meet its frustum, then `extra`'s. A `shadow`
     * view takes no three.js lights (its materials read none) and tests no node drawn with a
     * shadow proxy, whose sphere may differ.
     */
    list(camera: Camera, shadow: boolean, extra?: Object3D | null): Object3D[];
}
