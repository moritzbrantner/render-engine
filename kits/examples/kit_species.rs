//! Time species discovery for an opened kit. The shared benchmark driver supplies the directory.
use render_engine_kits::{Dir, Kit};
use std::{hint::black_box, time::Instant};

fn main() {
    let path = std::env::args_os().nth(1).expect("kit directory");
    let kit = Kit::open(Dir(path.into())).expect("kit manifest and descriptor");
    let mut samples = Vec::new();
    for trial in 0..31 {
        let start = Instant::now();
        let grouped = black_box(&kit).species();
        let elapsed = start.elapsed().as_secs_f64() * 1e6;
        black_box(grouped);
        if trial >= 6 {
            samples.push(elapsed);
        }
    }
    samples.sort_by(f64::total_cmp);
    println!("{}", samples[samples.len() / 2]);
}
