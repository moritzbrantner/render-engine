//! Native background compiles (#335): the threads that compile pipeline variants for
//! [`Renderer::set_async_pipelines`](super::Renderer::set_async_pipelines) and for
//! [`Renderer::warm_up`](super::Renderer::warm_up), which waits for them. Frames recorded on
//! another thread meanwhile do not wait for the driver (`examples/first_draws.rs`).

use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError, mpsc};

type Job = Box<dyn FnOnce() + Send>;

/// How many pipeline workers there are: half the machine's threads, at most four.
pub(super) fn count() -> usize {
    std::thread::available_parallelism()
        .map_or(2, |n| n.get().div_ceil(2))
        .min(4)
}

/// Runs `job` on one of the pipeline workers, started by the first job and kept for the process.
fn run(job: Job) {
    static QUEUE: OnceLock<mpsc::Sender<Job>> = OnceLock::new();
    let queue = QUEUE.get_or_init(|| {
        let (sender, receiver) = mpsc::channel::<Job>();
        let receiver = Arc::new(Mutex::new(receiver));
        for k in 0..count() {
            let receiver = receiver.clone();
            std::thread::Builder::new()
                .name(format!("render-engine pipelines {k}"))
                .spawn(move || {
                    loop {
                        let next = receiver
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .recv();
                        match next {
                            Ok(job) => job(),
                            Err(_) => break,
                        }
                    }
                })
                .expect("a pipeline worker thread");
        }
        sender
    });
    queue
        .send(job)
        .expect("the pipeline workers outlive the queue");
}

/// One family's jobs on the pipeline workers. Dropping it cancels the ones not started yet and
/// waits for those running, so that no worker is inside the driver once the renderer is gone: a
/// process that exited while one was crashed in NVIDIA's driver.
#[derive(Default)]
pub(super) struct Jobs(Arc<(Mutex<Count>, Condvar)>);

#[derive(Default)]
struct Count {
    cancelled: bool,
    running: usize,
}

impl Jobs {
    /// Runs `job` on a pipeline worker unless this is dropped first.
    pub(super) fn run(&self, job: impl FnOnce() + Send + 'static) {
        let shared = self.0.clone();
        run(Box::new(move || {
            let (count, done) = &*shared;
            {
                let mut count = count.lock().unwrap_or_else(PoisonError::into_inner);
                if count.cancelled {
                    return;
                }
                count.running += 1;
            }
            job();
            let mut count = count.lock().unwrap_or_else(PoisonError::into_inner);
            count.running -= 1;
            if count.running == 0 {
                done.notify_all();
            }
        }));
    }
}

impl Drop for Jobs {
    fn drop(&mut self) {
        let (count, done) = &*self.0;
        let mut count = count.lock().unwrap_or_else(PoisonError::into_inner);
        count.cancelled = true;
        while count.running > 0 {
            count = done.wait(count).unwrap_or_else(PoisonError::into_inner);
        }
    }
}
