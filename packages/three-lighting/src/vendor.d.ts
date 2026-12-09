// Types for the three.js addons three-lighting imports that @types/three does not cover.
declare module 'three/addons/libs/ktx-parse.module.js' {
  export interface KTX2Level {
    levelData: Uint8Array;
    uncompressedByteLength: number;
  }
  export interface KTX2Container {
    vkFormat: number;
    pixelWidth: number;
    pixelHeight: number;
    pixelDepth: number;
    faceCount: number;
    supercompressionScheme: number;
    levels: KTX2Level[];
  }
  export function read(data: Uint8Array): KTX2Container;
}
