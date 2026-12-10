import { BufferGeometry, Vector4 } from 'three';
type Triple = readonly number[];
/** Which directions an atlas's frames cover: the upper hemisphere, or the whole sphere. */
export type ImpostorLayout = 'hemi-octahedral' | 'octahedral';
/** An octahedral impostor's atlas (render-engine `OctahedralImpostor`), in its mesh's frame. */
export interface OctahedralImpostor {
    layout: ImpostorLayout;
    /** Views per side of the atlas. */
    frames: number;
    /** The bounding sphere every frame covers (m, the mesh's frame). */
    center: Triple;
    radius: number;
    /** What the depth map's 0 and 1 stand for along a frame's view (m from the centre): `[−radius, radius]` by default. */
    depthRange?: readonly [number, number];
}
/** The unit direction (towards the viewer) frame `(col, row)` was baked from (`OctahedralImpostor::frame_direction`). */
export declare function impostorFrameDirection(impostor: OctahedralImpostor, col: number, row: number): number[];
/** Where `view` (towards the viewer, mesh frame) lies on the grid of frames (`OctahedralImpostor::grid`). */
export declare function impostorGrid(impostor: OctahedralImpostor, view: Triple): [number, number];
/** The three frames a view blends and their weights (`OctahedralImpostor::blend`): `[[col, row], weight]`. */
export declare function impostorBlend(impostor: OctahedralImpostor, view: Triple): [[number, number], number][];
/** A frame's right and up axes for its direction `view` (`OctahedralImpostor::frame_axes`). */
export declare function impostorFrameAxes(view: Triple): [number[], number[]];
/** Where `point` (mesh frame) lies in frame `(col, row)`, as atlas texture coordinates, half a texel inside the frame (`OctahedralImpostor::frame_uv`; v from the top, as glTF and render-engine read it). */
export declare function impostorFrameUv(impostor: OctahedralImpostor, col: number, row: number, point: Triple, texels: number): [number, number];
/**
 * Frame `(col, row)`'s texture coordinates on the ray from `origin` along `ray` (mesh frame) after
 * `steps` parallax steps, `depth(uv)` reading the depth map (`OctahedralImpostor::parallax_uv`).
 */
export declare function impostorParallaxUv(impostor: OctahedralImpostor, col: number, row: number, origin: Triple, ray: Triple, texels: number, steps: number, depth: (uv: [number, number]) => number): [number, number];
/**
 * The card an impostor LitMaterial draws (`OctahedralImpostor::card`): four corners whose UVs place
 * them on the camera-facing quad (the vertex shader ignores their positions), at corners of the
 * sphere's box, so culling and bounds see the whole sphere.
 */
export declare function impostorCard(impostor: OctahedralImpostor): BufferGeometry;
/** An impostor resolved for a LitMaterial (`resolveImpostor`). */
export interface ResolvedImpostor {
    impostor: Readonly<OctahedralImpostor> | null;
    defines: Record<string, string>;
    uniforms: {
        impostor?: {
            value: Vector4;
        };
        impostorGrid?: {
            value: Vector4;
        };
    };
}
/** A LitMaterial's `impostor` (#388): its defines and uniforms; the depth parallax needs the normal map. */
export declare function resolveImpostor(impostor: OctahedralImpostor | null | undefined, normalMap: boolean): ResolvedImpostor;
/** The lit vertex stage's impostor declarations (LIT_IMPOSTOR). */
export declare const impostorVertexDeclarations: string;
/**
 * The lit vertex stage's impostor main part: the card's corner facing the camera replaces the
 * vertex (before the wind bends it), its normal the camera's way.
 */
export declare const impostorVertexMain: string;
/** The lit fragment stage's impostor shading: the material sample its atlas gives (LIT_IMPOSTOR). */
export declare const impostorShading: string;
/** The shadow vertex stage's impostor part: the card faces the shadow view's viewer (LIT_IMPOSTOR; `clip` its clip-from-world). */
export declare const impostorShadowVertex: string;
/** The shadow fragment stage's impostor cut-out (LIT_IMPOSTOR; `clip` its clip-from-world). */
export declare const impostorShadowFragment: string;
/**
 * An `octahedral-impostor-v1` layout (a material's `extras.octahedralImpostor`, a descriptor
 * piece's `impostor`, asset-tooling#1060) as LitMaterial's `impostor` (render-engine-kits
 * `scene::impostor`), or null for anything else.
 */
export declare function impostorLayout(layout: unknown): OctahedralImpostor | null;
export {};
