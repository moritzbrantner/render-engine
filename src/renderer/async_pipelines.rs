//! Render pipelines the browser compiles in the background (#322).
//!
//! wgpu's WebGPU backend creates every render pipeline with the synchronous
//! `GPUDevice.createRenderPipeline`: the page's thread does not wait, but the browser's GPU process
//! compiles it before anything queued after it, so the frame that first draws with a new variant
//! is late by the whole compile (one fresh-Chromium run froze ~9.5 s, worldgen#154). WebGPU's
//! `createRenderPipelineAsync` compiles off that queue, but wgpu 30 neither calls it nor wraps a
//! pipeline made outside it.
//!
//! So the engine calls wgpu as before and swaps the device's `createRenderPipeline` for the
//! length of that one call, through the `GPUDevice` wgpu exposes ([`wgpu::Device::as_webgpu`]):
//! [`start`] queues wgpu's own descriptor (its shader module, layout and states, converted exactly
//! as for a synchronous pipeline) for `createRenderPipelineAsync`, a few compiling at once
//! (`CONCURRENCY`, #335), and discards what wgpu returns; once the promise settles, [`finish`]
//! runs the same wgpu call again and answers it with the compiled `GPURenderPipeline`. The
//! pipeline a draw binds is that one, so frames are unchanged once it is ready. Nothing stays
//! patched between calls.
//!
//! The promises' outcomes are JavaScript values, which are neither `Send` nor `Sync`; they wait in
//! this thread's registry under a [`Ticket`], so the renderer stays `Sync` as natively.

use std::{
    cell::{Cell, RefCell},
    collections::{BTreeMap, VecDeque},
    rc::Rc,
};
use wasm_bindgen::{JsCast, JsValue, closure::Closure};

const CREATE: &str = "createRenderPipeline";

/// A pipeline compiling with `createRenderPipelineAsync`, by its place in the registry.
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

/// Releases a superseded compile's queued descriptor and its registry entry.
pub(super) fn forget(ticket: Ticket) {
    WAITING.with_borrow_mut(|waiting| waiting.remove(&ticket.0));
    PENDING.with_borrow_mut(|(_, pending)| pending.remove(&ticket.0));
}

/// Moves `ticket`'s compile, if it still waits for its turn, before those no frame has asked for:
/// a draw is left out until it is done, while a warm-up's others may never be drawn with.
pub(super) fn hurry(ticket: Ticket) {
    let newly = WAITING.with_borrow_mut(|waiting| {
        (waiting.get_mut(&ticket.0)).is_some_and(|job| !std::mem::replace(&mut job.wanted, true))
    });
    if newly {
        WANTED.with_borrow_mut(|wanted| wanted.push_back(ticket.0));
    }
}

/// Runs `create` (one wgpu `create_render_pipeline` call) with the device's `createRenderPipeline`
/// answered by `replacement`, then puts the browser's own method back.
fn hooked<R>(gpu: &JsValue, replacement: &JsValue, create: impl FnOnce() -> R) -> R {
    let key = JsValue::from_str(CREATE);
    js_sys::Reflect::set(gpu, &key, replacement).expect("GPUDevice takes properties");
    let created = create();
    // An own property only: deleting it shows the prototype's method again.
    js_sys::Reflect::delete_property(gpu.unchecked_ref::<js_sys::Object>(), &key)
        .expect("own property");
    created
}

/// Queues the pipeline `create` describes for `createRenderPipelineAsync`, or returns `None`
/// where the device has no such path (wgpu's WebGL 2 backend, a browser without the method), in
/// which case nothing was created.
pub(super) fn start(
    device: &wgpu::Device,
    create: impl FnOnce() -> wgpu::RenderPipeline,
) -> Option<Ticket> {
    let gpu: JsValue = device.as_webgpu()?.clone().into();
    let create_async: js_sys::Function =
        js_sys::Reflect::get(&gpu, &JsValue::from_str("createRenderPipelineAsync"))
            .ok()?
            .dyn_into()
            .ok()?;
    let descriptor = Rc::new(RefCell::new(None::<JsValue>));
    let slot = descriptor.clone();
    let replacement = Closure::<dyn FnMut(JsValue) -> JsValue>::new(move |descriptor| {
        *slot.borrow_mut() = Some(descriptor);
        // wgpu wraps this and the caller drops it unused.
        js_sys::Object::new().into()
    });
    drop(hooked(&gpu, replacement.as_ref(), create));
    let descriptor = descriptor.borrow_mut().take()?;
    let outcome = Outcome::default();
    let ticket = PENDING.with_borrow_mut(|(next, pending)| {
        *next += 1;
        pending.insert(*next, outcome.clone());
        *next
    });
    WAITING.with_borrow_mut(|waiting| {
        waiting.insert(
            ticket,
            Waiting {
                gpu,
                create_async,
                descriptor,
                outcome,
                wanted: false,
            },
        );
    });
    issue();
    Some(Ticket(ticket))
}

/// A compile waiting for its turn: the device, its `createRenderPipelineAsync` and wgpu's
/// descriptor.
struct Waiting {
    gpu: JsValue,
    create_async: js_sys::Function,
    descriptor: JsValue,
    outcome: Outcome,
    /// A frame asked for it ([`hurry`]).
    wanted: bool,
}

thread_local! {
    // Tickets increase in submission order, so the oldest live descriptor issues first.
    static WAITING: RefCell<BTreeMap<u64, Waiting>> = RefCell::default();
    /// The tickets frames asked for ([`hurry`]), oldest first; some may be forgotten since.
    static WANTED: RefCell<VecDeque<u64>> = RefCell::default();
    /// Compiles handed to the browser and not settled.
    static IN_FLIGHT: Cell<usize> = const { Cell::new(0) };
    /// How many compile at once: a quarter of `navigator.hardwareConcurrency`, 1 to 4 (#335).
    /// Handed every variant at once, Chromium's GPU process held a frame up for 0.3–0.4 s when a
    /// kit's variants all started together; four at a time kept it to 0.1 s
    /// (`docs/consumer-integration.md`).
    static CONCURRENCY: usize = {
        let threads = js_sys::Reflect::get(&js_sys::global(), &JsValue::from_str("navigator"))
            .and_then(|n| js_sys::Reflect::get(&n, &JsValue::from_str("hardwareConcurrency")))
            .ok()
            .and_then(|t| t.as_f64())
            .unwrap_or(4.0);
        ((threads / 4.0) as usize).clamp(1, 4)
    };
}

/// The next compile to issue: the oldest a frame waits for, else the oldest.
fn next() -> Option<Waiting> {
    WAITING.with_borrow_mut(|waiting| {
        WANTED
            .with_borrow_mut(|wanted| {
                std::iter::from_fn(|| wanted.pop_front()).find_map(|t| waiting.remove(&t))
            })
            .or_else(|| waiting.pop_first().map(|(_, job)| job))
    })
}

/// Hands waiting compiles to `createRenderPipelineAsync` while fewer than [`CONCURRENCY`] are
/// in flight, in [`next`]'s order; one forgotten meanwhile is never compiled.
fn issue() {
    while IN_FLIGHT.get() < CONCURRENCY.with(|c| *c) {
        let Some(job) = next() else {
            return;
        };
        let promise = match job.create_async.call1(&job.gpu, &job.descriptor) {
            Ok(promise) => promise.unchecked_into::<js_sys::Promise>(),
            Err(error) => {
                *job.outcome.borrow_mut() = Some(Err(error));
                continue;
            }
        };
        IN_FLIGHT.set(IN_FLIGHT.get() + 1);
        let outcome = job.outcome;
        wasm_bindgen_futures::spawn_local(async move {
            let settled = wasm_bindgen_futures::JsFuture::from(promise).await;
            *outcome.borrow_mut() = Some(settled);
            IN_FLIGHT.set(IN_FLIGHT.get() - 1);
            issue();
        });
    }
}

/// The compiled pipeline of a settled `ticket`, wrapped by wgpu through `create` (the same
/// descriptor as [`start`]'s). A rejected compile (a validation error) creates it synchronously
/// instead, so the error surfaces as wgpu reports it.
pub(super) fn finish(
    device: &wgpu::Device,
    ticket: Ticket,
    create: impl FnOnce() -> wgpu::RenderPipeline,
) -> wgpu::RenderPipeline {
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
