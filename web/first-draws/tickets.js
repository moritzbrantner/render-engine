// Observe real WebGPU calls. The renderer can only receive their promise outcomes between tasks.
import { PipelineTickets } from './pkg/first_draws.js';

// A fresh staging buffer is completely overwritten. Count the bytes crossing
// its real WebGPU mapping in both directions, outside the pipeline timings, and
// what goes through a queue write instead, which waits while the GPU process is
// busy. A new world's own small textures may.
function checkUpload(label, upload) {
  const buffers = new WeakSet();
  const range = GPUBuffer.prototype.getMappedRange;
  const set = Uint8Array.prototype.set;
  const inherited = !Object.hasOwn(Uint8Array.prototype, 'set');
  const queue = GPUQueue.prototype;
  const writes = { writeTexture: queue.writeTexture, writeBuffer: queue.writeBuffer };
  let mapped = 0, read = 0, written = 0, queued = 0;
  try {
    GPUBuffer.prototype.getMappedRange = function (...args) {
      const buffer = range.apply(this, args);
      if (this.label === label) {
        mapped += buffer.byteLength;
        buffers.add(buffer);
      }
      return buffer;
    };
    Uint8Array.prototype.set = function (src, ...args) {
      if (buffers.has(src.buffer)) read += src.byteLength;
      if (buffers.has(this.buffer)) written += src.byteLength;
      return set.call(this, src, ...args);
    };
    for (const [name, write] of Object.entries(writes)) {
      queue[name] = function (...args) {
        const data = name === 'writeTexture' ? args[1] : args[2];
        if (data.byteLength >= 8192) queued += data.byteLength;
        return write.apply(this, args);
      };
    }
    upload();
  } finally {
    Object.assign(queue, writes);
    GPUBuffer.prototype.getMappedRange = range;
    if (inherited) delete Uint8Array.prototype.set;
    else Uint8Array.prototype.set = set;
  }
  if (!mapped || read || written !== mapped || queued) {
    throw Error(`${label}: ${mapped} mapped, ${read} read, ${written} written, ${queued} through the queue`);
  }
}

// What a startup warm-up creates on the browser's GPU process, in order: every module and every
// pipeline made synchronously holds up what comes after it. `run` may go on in the background.
// `made.early` are the labels of the modules made before the pipeline they are for: they are
// parsed in one go with whatever else is made then, while the page waits.
async function creations(run) {
  const proto = GPUDevice.prototype;
  const names = ['createShaderModule', 'createRenderPipeline', 'createComputePipeline', 'createRenderPipelineAsync', 'createComputePipelineAsync'];
  const originals = names.map(name => proto[name]);
  const made = [];
  const unused = new Map();
  const early = new Map();
  names.forEach((name, i) => {
    proto[name] = function (descriptor) {
      made.push({ name, label: descriptor.label });
      const created = originals[i].call(this, descriptor);
      if (name === 'createShaderModule') {
        unused.set(created, descriptor.label);
      } else {
        for (const stage of ['vertex', 'fragment', 'compute']) unused.delete(descriptor[stage]?.module);
        for (const [module, label] of unused) early.set(module, label);
      }
      return created;
    };
  });
  try {
    await run();
  } finally {
    names.forEach((name, i) => { proto[name] = originals[i]; });
  }
  made.early = [...new Map([...early, ...unused]).values()];
  return made;
}

export async function pipelineWork() {
  const fixture = await PipelineTickets.create();
  const proto = GPUDevice.prototype;
  const sync = proto.createRenderPipeline;
  const asyncCreate = proto.createRenderPipelineAsync;
  let syncCalls = 0;
  let promises = [];
  let rejectNext = false;
  proto.createRenderPipeline = function (...args) {
    syncCalls++;
    return sync.apply(this, args);
  };
  const asyncCompute = proto.createComputePipelineAsync;
  // Not counted with the draws' compiles, only waited for.
  let computes = [];
  proto.createComputePipelineAsync = function (...args) {
    const promise = asyncCompute.apply(this, args);
    computes.push(promise);
    return promise;
  };
  let descriptors = [];
  proto.createRenderPipelineAsync = function (...args) {
    descriptors.push(args[0]);
    const compiled = asyncCreate.apply(this, args);
    const promise = rejectNext ? compiled.then(() => { throw Error('rejection fixture'); }) : compiled;
    rejectNext = false;
    promises.push(promise);
    return promise;
  };
  // Settling one batch issues the next. Yield a task so the Wasm futures consume the outcomes.
  const drain = async () => {
    let count;
    do {
      count = promises.length + computes.length;
      await Promise.allSettled([...promises, ...computes]);
      await new Promise(resolve => setTimeout(resolve, 0));
    } while (promises.length + computes.length !== count);
  };
  const require = (condition, message) => { if (!condition) throw Error(message); };
  const samples = [];
  const timings = [];
  let perRenderer;
  try {
    const limit = Math.max(1, Math.min(4, Math.floor((navigator.hardwareConcurrency ?? 4) / 4)));
    for (const renderers of [1, 2, 4]) {
      const metrics = {};
      for (const action of ['pending', 'settled', 'drop', 'rejected', 'draw']) {
        fixture.reset(renderers);
        if (renderers === 1 && action === 'pending') {
          checkUpload('staged buffer writes', () => fixture.upload_mesh());
          checkUpload('staged texture levels', () => fixture.upload_texture());
        }
        promises = [];
        syncCalls = 0;
        rejectNext = action === 'rejected';
        const start = performance.now();
        const queued = fixture.warm(true);
        const queueMs = performance.now() - start;
        perRenderer ??= queued;
        require(queued === perRenderer * renderers && fixture.pending() === queued, 'warm-up count');
        const issued = promises.length;
        require(issued === limit && issued < queued, 'warm-up must fill the concurrency limit and leave queued variants');
        if (action === 'settled' || action === 'rejected') await drain();
        const before = syncCalls;
        const transition = performance.now();
        if (action === 'drop') fixture.reset(0);
        else {
          if (action === 'draw') {
            require(fixture.draw() === 0, 'synchronous frame omitted a draw');
            require(fixture.pending() < queued, 'draw must consume queued variants');
          }
          fixture.warm(false);
        }
        const transitionMs = performance.now() - transition;
        const pending = fixture.pending();
        const created = syncCalls - before;
        await drain();
        require(pending === 0, action + ': ' + pending + ' stale tickets');
        if (action !== 'drop') {
          const previous = syncCalls;
          require(fixture.warm(false) === 0 && syncCalls === previous, 'repeated synchronous warm-up compiled again');
        }
        if (action === 'pending' || action === 'drop' || action === 'draw') {
          const late = promises.length - issued;
          require(late === 0, action + ': ' + late + ' superseded compiles reached WebGPU');
          if (action !== 'draw') require(created === (action === 'drop' ? 0 : queued), action + ': synchronous compile count ' + created);
          metrics[action + '_late_requests'] = late;
          if (action === 'pending') {
            metrics.initial_requests = issued;
            metrics.stale_tickets = pending;
            metrics.sync_compiles = created;
          }
        } else {
          require(promises.length === queued, 'all queued compiles must reach WebGPU');
          require(created === (action === 'rejected' ? 1 : 0), action + ': synchronous compile count ' + created);
          metrics[action + '_sync_compiles'] = created;
        }
        timings.push({ renderers, action, queued, issued, created, queueMs, transitionMs, elapsedMs: performance.now() - start });
      }
      {
        // A draw waiting for variants a warm-up queued last: they compile before its others.
        const kind = (d) => [d.label, d.fragment?.entryPoint, d.primitive?.cullMode, d.depthStencil?.depthCompare, d.fragment?.targets?.[0]?.blend != null].join();
        fixture.reset(1);
        promises = [];
        descriptors = [];
        require(fixture.draw_double_sided() > 0, 'a background frame must leave out draws it has no pipeline for');
        await drain();
        const drawn = new Set(descriptors.map(kind));
        fixture.reset(renderers);
        promises = [];
        descriptors = [];
        fixture.warm_crossed();
        const issued = promises.length;
        const start = performance.now();
        fixture.draw_double_sided();
        await drain();
        const later = descriptors.slice(issued).map(d => drawn.has(kind(d)));
        require(later.includes(true) && later.includes(false), 'the warm-up must queue both drawn and spare variants');
        metrics.requests_before_waiting_draws = later.slice(0, later.lastIndexOf(true)).filter(waited => !waited).length;
        require(metrics.requests_before_waiting_draws === 0, metrics.requests_before_waiting_draws + ' spare compiles went before a waiting draw');
        require(fixture.draw_double_sided() === 0, 'the settled frame omitted a draw');
        timings.push({ renderers, action: 'waiting', elapsedMs: performance.now() - start });
      }
      {
        // The first background compile waits for the main pass's own module and nothing else, and
        // nothing is created for the particles, the scatter and the 4× MSAA the game lacks.
        fixture.reset(0);
        promises = [];
        const made = await creations(async () => {
          fixture.reset(renderers);
          fixture.warm_startup();
          await drain();
        });
        // Each pipeline compiled on the GPU process's own thread holds a first visit's page up by
        // the whole compile, and what compiles in the background with it: 1.7 s of compute and
        // 0.7 s of render pipelines before they went there too. The renderer's own are the two
        // every frame ends with.
        const blocking = made.filter(({ name, label }) => /^create(Render|Compute)Pipeline$/.test(name) && !['blit', 'overlay'].includes(label));
        metrics.blocking_startup_compiles = blocking.length;
        require(blocking.length === 0, blocking.map(({ label }) => label).join() + ' compiled on the browser\'s GPU process at startup');
        // Nor does it parse a module, on that same thread, before the pipeline that needs it.
        metrics.modules_before_their_pipeline = made.early.length;
        require(made.early.length === 0, made.early.join() + ' parsed before a pipeline needed them');
        const spare = made.filter(({ label }) => ['init', 'prepare', 'update', 'scatter', 'grass scatter', 'shaders/particle_sim.wgsl'].includes(label));
        const skies = made.filter(({ name, label }) => name === 'createRenderPipelineAsync' && label === 'render sky');
        const modules = made.filter(({ name, label }) => name === 'createShaderModule' && label === 'lit clustered');
        metrics.unused_startup_creations = spare.length + skies.length - renderers + modules.length - renderers;
        require(skies.length >= renderers && modules.length >= renderers, 'the fixture must warm a sky and a main pass');
        require(metrics.unused_startup_creations === 0, metrics.unused_startup_creations + ' unused modules and pipelines at startup');
        const first = made.findIndex(({ name }) => name === 'createRenderPipelineAsync');
        const before = made.slice(0, first).filter(({ label }) => /sky|lut|environment|grass|reflection|taa/.test(label));
        metrics.creations_before_first_compile = before.length;
        require(first > 0 && before.length === 0, before.map(({ label }) => label).join() + ' came before the first background compile');
      }
      if (renderers > 1) {
        // Only the first renderer has work in flight. Its removal must leave every other
        // renderer's queued descriptor available for compilation.
        fixture.reset(renderers);
        promises = [];
        fixture.warm(true);
        const issued = promises.length;
        fixture.drop_first();
        const survivors = (renderers - 1) * perRenderer;
        require(fixture.pending() === survivors, 'dropping a renderer lost a surviving ticket');
        await drain();
        require(promises.length === issued + survivors, 'surviving descriptors must compile once');
        const before = syncCalls;
        fixture.warm(false);
        require(syncCalls === before && fixture.pending() === 0, 'survivors must adopt their pipelines');
      }
      samples.push({ dimensions: { renderers }, metrics });
    }
    require(fixture.errors() === 0, 'WebGPU validation errors');
    return { mode: 'tickets', samples, timings };
  } finally {
    proto.createRenderPipeline = sync;
    proto.createRenderPipelineAsync = asyncCreate;
    proto.createComputePipelineAsync = asyncCompute;
    fixture.free();
  }
}
