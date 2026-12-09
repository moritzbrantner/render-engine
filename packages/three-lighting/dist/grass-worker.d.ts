import type { GrassSpeciesParams, PlacedBand, ResolvedTile } from './grass-place.js';
import type { PlacedPlants, ScatterSpeciesParams } from './scatter-place.js';
/** A square of a job: blades or plants, its tile and part, its key in the memo, and the band of shares to place. */
export interface PlaceSquare {
    kind: 'blades' | 'plants';
    tile: number;
    part: number;
    square: number;
    from: number;
    to: number;
}
/** A job of squares (`GrassField` → worker). */
export interface PlaceJob {
    type: 'place';
    job: number;
    squares: PlaceSquare[];
}
/** What a field sends its workers. */
export type GrassWorkerRequest = {
    type: 'species';
    species: readonly Partial<GrassSpeciesParams>[];
} | {
    type: 'scatter';
    species: readonly ScatterSpeciesParams<number>[];
} | {
    type: 'tile';
    id: number;
    tile: ResolvedTile;
} | {
    type: 'removeTile';
    id: number;
} | PlaceJob | {
    type: 'cancel';
    job: number;
};
/** What a worker answers: a job's bands placed (one per square, in order) or the job cancelled. */
export type GrassWorkerReply = {
    type: 'placed';
    job: number;
    ms: number;
    bands: (PlacedBand | PlacedPlants)[];
} | {
    type: 'cancelled';
    job: number;
};
