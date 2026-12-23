//! Pipelines the browser compiles in the background (#322): render and compute ones alike.
//!
//! wgpu's WebGPU backend creates every pipeline with the synchronous
//! `GPUDevice.createRenderPipeline` or `createComputePipeline`: the page's thread does not wait, but the browser's GPU process
//! compiles it before anything queued after it, so the frame that first draws with a new variant
//! is late by the whole compile (one fresh-Chromium run froze ~9.5 s, worldgen#154). WebGPU's
//! `createRenderPipelineAsync` and `createComputePipelineAsync` compile off that queue, but wgpu 30
//! neither calls them nor wraps a pipeline made outside it.
//!
//! So the engine calls wgpu as before and swaps the device's synchronous method ([`Kind`]) for the
//! length of that one call, through the `GPUDevice` wgpu exposes ([`wgpu::Device::as_webgpu`]):
//! [`start`] queues the call, and when its turn comes, a few compiling at once (`CONCURRENCY`,
//! #335), [`describe`] runs it for wgpu's own descriptor (its shader module, layout and states,
//! converted exactly as for a synchronous pipeline), hands that to the asynchronous method and
//! discards what wgpu returns; once the promise settles, [`finish`] runs the same wgpu call again
//! and answers it with the compiled pipeline. The pipeline a pass binds is that one, so frames
//! are unchanged once it is ready. Nothing stays patched between calls.
//!
//! The call waits rather than its descriptor because it creates the pipeline's shader module
//! ([`LazyModule`](super::LazyModule)), which the GPU process parses on the thread the page's
//! frames wait for: all at once at startup they held the page up for over a second.
//!
//! The promises' outcomes are JavaScript values, which are neither `Send` nor `Sync`; they wait in
//! this thread's registry under a [`Ticket`], so the renderer stays `Sync` as natively.

use std::{
    cell::RefCell,
    collections::{BTreeMap, VecDeque},
    rc::Rc,
};
use wasm_bindgen::{JsCast, JsValue, closure::Closure};

/// What `GPUDevice` creates a pipeline with: its synchronous method, which wgpu calls, and the one
/// that compiles in the background.
pub(crate) trait Kind {
    const CREATE: &'static str;
    const CREATE_ASYNC: &'static str;
    /// Its queue ([`QUEUES`]): compute passes are few and quick, and what they feed (the sky's
    /// light, the grass) waits for them, so they do not wait behind the draws' variants.
    const QUEUE: usize;
}

impl Kind for wgpu::RenderPipeline {
    const CREATE: &'static str = "createRenderPipeline";
    const CREATE_ASYNC: &'static str = "createRenderPipelineAsync";
    const QUEUE: usize = 0;
}

impl Kind for wgpu::ComputePipeline {
    const CREATE: &'static str = "createComputePipeline";
    const CREATE_ASYNC: &'static str = "createComputePipelineAsync";
    const QUEUE: usize = 1;
}

/// A pipeline compiling in the background, by its place in the registry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Ticket(u64);

/// A compile's outcome once its promise settles.
type Outcome = Rc<RefCell<Option<Result<JsValue, JsValue>>>>;

thread_local! {
    static PENDING: RefCell<(u64, BTreeMap<u64, Outcome>)> = RefCell::default();
}

/// Whether the browser has finished compiling `ticket`'s pipeline (or rejected it).
pub(super) fn settled(ticket: Ticket) -> bool {
    PENDING.with_borrow(|(_, pending)| pending.get(&ticket.0).is_some_and(|o| o.borrow().is_some()))
}

/// Releases a superseded compile's queued call and its registry entry.
pub(super) fn forget(ticket: Ticket) {
    // Dropped after the borrow: the call may hold the last of its family.
    let _calls = QUEUES.with_borrow_mut(|queues| {
        queues
            .each_mut()
            .map(|queue| queue.waiting.remove(&ticket.0))
    });
    PENDING.with_borrow_mut(|(_, pending)| pending.remove(&ticket.0));
}

/// Moves `ticket`'s compile, if it still waits for its turn, before those no frame has asked for:
/// a draw is left out until it is done, while a warm-up's others may never be drawn with.
pub(super) fn hurry(ticket: Ticket) {
    QUEUES.with_borrow_mut(|queues| {
        for queue in queues {
            if let Some(job) = queue.waiting.get_mut(&ticket.0)
                && !std::mem::replace(&mut job.wanted, true)
            {
                queue.wanted.push_back(ticket.0);
            }
        }
    });
}

/// Runs `create` (one wgpu call that creates a pipeline) with the device's synchronous method
/// answered by `replacement`, then puts the browser's own method back.
fn hooked<P: Kind>(gpu: &JsValue, replacement: &JsValue, create: impl FnOnce() -> P) -> P {
    let key = JsValue::from_str(P::CREATE);
    js_sys::Reflect::set(gpu, &key, replacement).expect("GPUDevice takes properties");
    let created = create();
    // An own property only: deleting it shows the prototype's method again.
    js_sys::Reflect::delete_property(gpu.unchecked_ref::<js_sys::Object>(), &key)
        .expect("own property");
    created
}

/// wgpu's descriptor of the pipeline `create` creates; the browser is asked for none.
fn describe<P: Kind>(gpu: &JsValue, create: impl FnOnce() -> P) -> Option<JsValue> {
    let descriptor = Rc::new(RefCell::new(None::<JsValue>));
    let slot = descriptor.clone();
    let replacement = Closure::<dyn FnMut(JsValue) -> JsValue>::new(move |descriptor| {
        *slot.borrow_mut() = Some(descriptor);
        // wgpu wraps this and the caller drops it unused.
        js_sys::Object::new().into()
    });
    drop(hooked(gpu, replacement.as_ref(), create));
    descriptor.borrow_mut().take()
}

/// Queues the pipeline `create` creates for a background compile, or returns `None`
/// where the device has no such path (wgpu's WebGL 2 backend, a browser without the method).
/// `create` runs, and creates its shader module, when its turn comes.
pub(super) fn start<P: Kind + 'static>(
    device: &wgpu::Device,
    create: impl FnOnce() -> P + 'static,
) -> Option<Ticket> {
    let gpu: JsValue = device.as_webgpu()?.clone().into();
    let create_async: js_sys::Function =
        js_sys::Reflect::get(&gpu, &JsValue::from_str(P::CREATE_ASYNC))
            .ok()?
            .dyn_into()
            .ok()?;
    let outcome = Outcome::default();
    let ticket = PENDING.with_borrow_mut(|(next, pending)| {
        *next += 1;
        pending.insert(*next, outcome.clone());
        *next
    });
    QUEUES.with_borrow_mut(|queues| {
        queues[P::QUEUE].waiting.insert(
            ticket,
            Waiting {
                describe: Box::new({
                    let gpu = gpu.clone();
                    move || describe(&gpu, create)
                }),
                gpu,
                create_async,
                outcome,
                wanted: false,
            },
        );
    });
    issue(P::QUEUE);
    Some(Ticket(ticket))
}

/// A compile waiting for its turn: the device, its asynchronous method and [`describe`]'s call.
struct Waiting {
    gpu: JsValue,
    create_async: js_sys::Function,
    describe: Box<dyn FnOnce() -> Option<JsValue>>,
    outcome: Outcome,
    /// A frame asked for it ([`hurry`]).
    wanted: bool,
}

/// The compiles of one [`Kind`] waiting for their turn.
#[derive(Default)]
struct Queue {
    /// By ticket: they increase in submission order, so the oldest live call issues first.
    waiting: BTreeMap<u64, Waiting>,
    /// The tickets frames asked for ([`hurry`]), oldest first; some may be forgotten since.
    wanted: VecDeque<u64>,
    /// Compiles handed to the browser and not settled.
    in_flight: usize,
}

impl Queue {
    /// The next compile to issue: the oldest a frame waits for, else the oldest.
    fn next(&mut self) -> Option<Waiting> {
        std::iter::from_fn(|| self.wanted.pop_front())
            .find_map(|t| self.waiting.remove(&t))
            .or_else(|| self.waiting.pop_first().map(|(_, job)| job))
    }
}

thread_local! {
    /// The render and the compute pipelines' queues, by [`Kind::QUEUE`].
    static QUEUES: RefCell<[Queue; 2]> = RefCell::default();
    /// How many of each compile at once: render pipelines a quarter of
    /// `navigator.hardwareConcurrency`, 1 to 4 (#335): handed every variant at once, Chromium's
    /// GPU process held a frame up for 0.3–0.4 s when a kit's variants all started together; four
    /// at a time kept it to 0.1 s (`docs/consumer-integration.md`). Compute ones half of it, 1 to
    /// 8: a tenth of a draw's compile each, and at startup a finished one is handed over, and the
    /// next started, only once the GPU process has worked through what the page created. Two at a
    /// time, the sky's eight waited for that and then for each other.
    static CONCURRENCY: [usize; 2] = {
        let threads = js_sys::Reflect::get(&js_sys::global(), &JsValue::from_str("navigator"))
            .and_then(|n| js_sys::Reflect::get(&n, &JsValue::from_str("hardwareConcurrency")))
            .ok()
            .and_then(|t| t.as_f64())
            .unwrap_or(4.0);
        [4.0, 2.0].map(|share| ((threads / share) as usize).clamp(1, (16.0 / share) as usize))
    };
}

/// Hands `queue`'s waiting compiles to the browser while fewer than its [`CONCURRENCY`] are in
/// flight, in [`Queue::next`]'s order; one forgotten meanwhile is never compiled.
fn issue(queue: usize) {
    let limit = CONCURRENCY.with(|c| c[queue]);
    while let Some(job) = QUEUES.with_borrow_mut(|queues| {
        let queue = &mut queues[queue];
        (queue.in_flight < limit).then(|| queue.next()).flatten()
    }) {
        // No borrow is held here: describing it calls wgpu.
        let promise = (job.describe)()
            .ok_or(JsValue::UNDEFINED)
            .and_then(|descriptor| job.create_async.call1(&job.gpu, &descriptor));
        let promise = match promise {
            Ok(promise) => promise.unchecked_into::<js_sys::Promise>(),
            Err(error) => {
                *job.outcome.borrow_mut() = Some(Err(error));
                continue;
            }
        };
        QUEUES.with_borrow_mut(|queues| queues[queue].in_flight += 1);
        let outcome = job.outcome;
        wasm_bindgen_futures::spawn_local(async move {
            let settled = wasm_bindgen_futures::JsFuture::from(promise).await;
            *outcome.borrow_mut() = Some(settled);
            QUEUES.with_borrow_mut(|queues| queues[queue].in_flight -= 1);
            issue(queue);
        });
    }
}

/// The compiled pipeline of a settled `ticket`, wrapped by wgpu through `create` (the same
/// descriptor as [`start`]'s). A rejected compile (a validation error) creates it synchronously
/// instead, so the error surfaces as wgpu reports it.
pub(super) fn finish<P: Kind>(
    device: &wgpu::Device,
    ticket: Ticket,
    create: impl FnOnce() -> P,
) -> P {
    let outcome = PENDING
        .with_borrow_mut(|(_, pending)| pending.remove(&ticket.0))
        .and_then(|o| o.borrow_mut().take());
    match (device.as_webgpu(), outcome) {
        (Some(gpu), Some(Ok(pipeline))) => {
            let gpu: JsValue = gpu.clone().into();
            let replacement =
                Closure::<dyn FnMut(JsValue) -> JsValue>::new(move |_| pipeline.clone());
            hooked(&gpu, replacement.as_ref(), create)
        }
        _ => create(),
    }
}
