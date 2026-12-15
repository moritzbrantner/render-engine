import { BufferGeometry, InstancedMesh, Mesh, ShaderMaterial, Sphere, WebGLRenderTarget } from 'three';
import type { BufferAttribute, Camera, SkinnedMesh, WebGLRenderer } from 'three';
/** The material of a stand-in that uploads and never draws. */
export declare const UPLOAD_HIDDEN: ShaderMaterial;
/** The carriers' material: reads no attribute, so their one vertex array binds none. */
export declare const UPLOAD_MATERIAL: ShaderMaterial;
/** What a stand-in holds between uploads: nothing of the world. */
export declare const UPLOAD_EMPTY: BufferGeometry<import("three").NormalBufferAttributes, import("three").BufferGeometryEventMap>;
/** A stand-in's and a carrier's sphere, so three never computes one over a batch's vertices or instances. */
export declare const UPLOAD_SPHERE: Sphere;
/** One geometry to upload, with the object whose instance buffers go up with it. */
export interface UploadEntry {
    geometry: BufferGeometry;
    object: InstancedMesh | SkinnedMesh | Mesh | null;
    /** False leaves the index to go up elsewhere (the grass pages share one, #571). */
    index?: boolean;
}
/**
 * The stand-ins, carriers and one-pixel target geometry uploads render with, kept from upload to
 * upload (`upload`). Holds nothing of the world between uploads.
 */
export declare class BufferUploads {
    #private;
    /** The one-pixel target uploads render into. */
    get target(): WebGLRenderTarget;
    /**
     * Compiles the carriers' program into the upload target, as `upload` draws it (#575), once:
     * returns whether this call compiled it, so the first upload of an index links nothing.
     */
    compileCarrier(renderer: WebGLRenderer, camera: Camera): boolean;
    /**
     * Bytes of `entry`'s vertex, index and instance buffers that these uploads have not sent at
     * their current version: what uploading it costs, 0 once it went up here. Buffers a frame
     * uploaded count, as these uploads cannot see them; uploading them again sends nothing.
     */
    pendingBytes({ geometry, object, index }: UploadEntry): number;
    /**
     * Uploads each geometry's vertex and index buffers (and its instanced mesh's instance buffers)
     * in one render of the stage into the one-pixel target: the buffers on hidden stand-ins sharing
     * them, the indices on carriers; nothing sorted or culled, and nothing drawn but the carriers'
     * empty ranges. Returns the geometries uploaded.
     *
     * `retired` are instance buffers a batch grew out of: they go on a geometry of their own, which a
     * stand-in hands three and which is then disposed, so three deletes them without disposing their
     * batch's object (which walks every geometry's vertex arrays, #571).
     */
    upload(renderer: WebGLRenderer, list: readonly UploadEntry[], camera: Camera, retired?: BufferAttribute[]): number;
    /** Lets go of the target and the carriers' vertex array; the stand-ins own nothing. */
    dispose(): void;
}
