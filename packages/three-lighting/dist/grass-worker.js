// A placement worker of three-lighting's `GrassField` (#333): it keeps the field's species, its
// scatter species (#369) and tiles and places the bands the field asks for, a band of each of a
// job's 8 m squares, of blades with `placeBand` or of the scatter's plants with `placePlantBand`,
// sending them back packed in transferable arrays. Jobs wait in its own queue, one run at a time,
// so a job cancelled before it starts never runs. Only relative imports: a module worker sees no
// import map.
import { Candidates, keyTile, partKey, placeBand, speciesParams, tileParts } from './grass-place.js';
import { lushGrass, placePlantBand, Plants, scatterParams } from './scatter-place.js';
/** How many squares' lattices (noise and clump grids per species, up to about 60 kB a square) a
 * worker keeps: a square's next band reuses them; they cost tens of microseconds to make again. */
const MEMOS = 64;
let species = [];
let grass = [];
let rawScatter = [];
let scatter = [];
const tiles = new Map();
// Per square (`partKey`), its lattices by species index; oldest first.
const memos = new Map();
const queue = [];
const out = new Candidates();
const plants = new Plants();
// Runs the next job in a task of its own, after the messages already waiting (cancels among them).
const tick = new MessageChannel();
let scheduled = false;
function schedule() {
    if (scheduled || queue.length === 0)
        return;
    scheduled = true;
    tick.port2.postMessage(null);
}
tick.port1.onmessage = () => {
    scheduled = false;
    const job = queue.shift();
    if (job)
        run(job);
    schedule();
};
function memo(key) {
    let m = memos.get(key);
    if (m) {
        memos.delete(key);
    }
    else {
        m = [];
        if (memos.size >= MEMOS)
            memos.delete(memos.keys().next().value);
    }
    memos.set(key, m);
    return m;
}
function run(job) {
    // A tile removed meanwhile: the field drops the job.
    if (!job.squares.every((s) => tiles.has(s.tile))) {
        self.postMessage({ type: 'cancelled', job: job.job });
        return;
    }
    const start = performance.now();
    const bands = job.squares.map((s) => {
        const tile = tiles.get(s.tile);
        if (s.kind === 'plants')
            return placePlantBand(tile.t, tile.parts[s.part], scatter, grass, s.from, s.to, plants);
        return placeBand(tile.t, tile.parts[s.part], species, memo(partKey(s.tile, s.part)), s.from, s.to, out);
    });
    const ms = performance.now() - start;
    const buffers = bands.flatMap((b) => ('root' in b ? [b.root.buffer, b.data.buffer, b.wind.buffer] : [b.data.buffer]));
    self.postMessage({ type: 'placed', job: job.job, ms, bands }, buffers);
}
self.onmessage = ({ data: m }) => {
    switch (m.type) {
        case 'species':
            species = m.species.map((s, i) => speciesParams(s, i));
            grass = lushGrass(m.species);
            scatter = rawScatter.map((s, i) => scatterParams(s, i, grass.length));
            memos.clear();
            break;
        case 'scatter':
            rawScatter = m.species;
            scatter = rawScatter.map((s, i) => scatterParams(s, i, grass.length));
            break;
        case 'tile':
            tiles.set(m.id, { t: m.tile, parts: tileParts(m.tile) });
            break;
        case 'removeTile':
            tiles.delete(m.id);
            for (const key of memos.keys())
                if (keyTile(key) === m.id)
                    memos.delete(key);
            break;
        case 'place':
            queue.push(m);
            schedule();
            break;
        case 'cancel': {
            const i = queue.findIndex((j) => j.job === m.job);
            if (i >= 0) {
                queue.splice(i, 1);
                self.postMessage({ type: 'cancelled', job: m.job });
            }
            break;
        }
    }
};
