import { Group, InstancedMesh } from 'three';
import type { BatchedMesh, Camera, Material, Object3D, Scene, WebGLRenderer } from 'three';
/** Below this many instances a straddling InstancedMesh draws whole, not instance by instance. */
export declare const PER_INSTANCE_MIN = 64;
export declare class ShadowCulling {
    #private;
    /** The material a culled mesh with children takes. */
    hidden: Material;
    /** The material a stand-in draws with, for one its mesh has. */
    standInMaterial: (material: Material, standIn: InstancedMesh) => Material;
    /**
     * @param hidden the material a culled mesh with children takes
     * @param standInMaterial the material a stand-in draws with, for one its mesh has (default: the same)
     */
    constructor(hidden: Material, standInMaterial?: (material: Material, standIn: InstancedMesh) => Material);
    /**
     * How many instance bounding spheres the last `view` tested against its frustum: none where a
     * mesh's sphere around all its instances settled it, or its last result for that view holds.
     */
    tests: number;
    /** The group of the stand-ins the current view draws, for a caller that lists what it draws. */
    get standIns(): Group;
    /**
     * Starts this frame's shadow passes with the visible InstancedMeshes that draw any instance.
     * With `scene` the stand-ins join it until `end`; otherwise the caller draws `standIns`.
     * Supply the renderer to upload partial matrix edits to its buffers.
     */
    begin(instanced: InstancedMesh[], scene?: Scene | Object3D | null, batched?: BatchedMesh[], renderer?: WebGLRenderer | null): void;
    /** Ends the shadow passes: every mesh as it was, the stand-ins out of the scene. */
    end(): void;
    /**
     * Before shadow view `index` renders through `camera` (its culling camera, matrices set): each
     * InstancedMesh draws only what of it meets the camera's frustum, and of that only the instances
     * whose bounding sphere has at least radius `min` (projected-size culling; 0 keeps all).
     */
    view(index: number, camera: Camera, min?: number): void;
    /**
     * For `Lighting.prepare`, in place of `view`: one stand-in for each mesh a view may draw
     * through stand-ins whose program differs from the mesh's own (stand-ins carry no instance
     * colours or morphs), so compiling the view compiles that program too. Whatever its count now:
     * a mesh that grows past `PER_INSTANCE_MIN` later draws through one (#564). `reset` drops them.
     */
    standInVariants(): void;
    /** Gives every mesh back its visibility and material, and drops this view's stand-ins. */
    reset(): void;
}
