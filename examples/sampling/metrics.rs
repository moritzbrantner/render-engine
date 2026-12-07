//! The repetition and identity metrics of the non-repetitive generation report
//! (shader-lab#42, `experiments/non-repetitive-generation/pcg_lab.py`), on a grey image: the
//! autocorrelation peak beyond three correlation lengths and the share of duplicated patches
//! (lattice repetition), and contrast and histogram W1 against a reference (identity).

/// A square grey image, row major.
pub struct Grey {
    pub size: usize,
    pub pixels: Vec<f64>,
}

impl Grey {
    /// The luminance of the `size` × `size` centre of an RGBA8 frame.
    pub fn centre(rgba: &[u8], width: usize, height: usize, size: usize) -> Self {
        let (x0, y0) = ((width - size) / 2, (height - size) / 2);
        let pixels = (0..size * size)
            .map(|i| {
                let (x, y) = (x0 + i % size, y0 + i / size);
                let p = &rgba[(y * width + x) * 4..];
                (0.299 * f64::from(p[0]) + 0.587 * f64::from(p[1]) + 0.114 * f64::from(p[2]))
                    / 255.0
            })
            .collect();
        Self { size, pixels }
    }

    fn mean_std(&self) -> (f64, f64) {
        let n = self.pixels.len() as f64;
        let mean = self.pixels.iter().sum::<f64>() / n;
        let var = self.pixels.iter().map(|p| (p - mean).powi(2)).sum::<f64>() / n;
        (mean, var.sqrt())
    }
}

#[derive(Clone, Copy)]
struct C(f64, f64);

impl std::ops::Add for C {
    type Output = C;
    fn add(self, o: C) -> C {
        C(self.0 + o.0, self.1 + o.1)
    }
}
impl std::ops::Sub for C {
    type Output = C;
    fn sub(self, o: C) -> C {
        C(self.0 - o.0, self.1 - o.1)
    }
}
impl std::ops::Mul for C {
    type Output = C;
    fn mul(self, o: C) -> C {
        C(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0)
    }
}

/// In-place radix-2 FFT of `a` (its length a power of two); `inverse` without the 1/n.
fn fft(a: &mut [C], inverse: bool) {
    let n = a.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            a.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let angle = 2.0 * std::f64::consts::PI / len as f64 * if inverse { 1.0 } else { -1.0 };
        let w = C(angle.cos(), angle.sin());
        for start in (0..n).step_by(len) {
            let mut wk = C(1.0, 0.0);
            for k in 0..len / 2 {
                let u = a[start + k];
                let v = a[start + k + len / 2] * wk;
                a[start + k] = u + v;
                a[start + k + len / 2] = u - v;
                wk = wk * w;
            }
        }
        len <<= 1;
    }
}

/// The 2D FFT of an `n` × `n` grid.
fn fft2(a: &mut [C], n: usize, inverse: bool) {
    for row in a.chunks_mut(n) {
        fft(row, inverse);
    }
    let mut column = vec![C(0.0, 0.0); n];
    for x in 0..n {
        for y in 0..n {
            column[y] = a[y * n + x];
        }
        fft(&mut column, inverse);
        for y in 0..n {
            a[y * n + x] = column[y];
        }
    }
}

/// `values` (`size` × `size`) zero-padded to `n` × `n`, transformed.
fn padded(values: &[f64], size: usize, n: usize) -> Vec<C> {
    let mut a = vec![C(0.0, 0.0); n * n];
    for y in 0..size {
        for x in 0..size {
            a[y * n + x] = C(values[y * size + x], 0.0);
        }
    }
    fft2(&mut a, n, false);
    a
}

/// The highest normalised autocorrelation at lags beyond three correlation lengths (the radius
/// at which the radially averaged autocorrelation first drops below 1/e), over lags up to a
/// quarter of the image: 1 for an exact repeat, low for a non-periodic texture.
pub fn acf_peak(g: &Grey) -> f64 {
    let (size, n) = (g.size, 2 * g.size);
    let (mean, std) = g.mean_std();
    let centred: Vec<f64> = g.pixels.iter().map(|p| p - mean).collect();
    let mut a = padded(&centred, size, n);
    for c in &mut a {
        *c = C(c.0 * c.0 + c.1 * c.1, 0.0);
    }
    fft2(&mut a, n, true);
    let max_lag = (size / 4) as isize;
    // Linear (not cyclic) correlation, normalised per lag by its overlap.
    let acf = |dx: isize, dy: isize| {
        let (ix, iy) = (
            dx.rem_euclid(n as isize) as usize,
            dy.rem_euclid(n as isize) as usize,
        );
        let overlap = (size - dx.unsigned_abs()) * (size - dy.unsigned_abs());
        a[iy * n + ix].0 / (n * n) as f64 / (overlap as f64 * std * std)
    };
    let mut length = max_lag as f64;
    for r in 1..max_lag {
        let ring: Vec<f64> = (-r..=r)
            .flat_map(|dy| (-r..=r).map(move |dx| (dx, dy)))
            .filter(|&(dx, dy)| ((dx * dx + dy * dy) as f64).sqrt().round() as isize == r)
            .map(|(dx, dy)| acf(dx, dy))
            .collect();
        if ring.iter().sum::<f64>() / (ring.len() as f64) < (-1.0f64).exp() {
            length = r as f64;
            break;
        }
    }
    let mut peak = f64::MIN;
    for dy in -max_lag..=max_lag {
        for dx in -max_lag..=max_lag {
            if ((dx * dx + dy * dy) as f64).sqrt() > 3.0 * length {
                peak = peak.max(acf(dx, dy));
            }
        }
    }
    peak
}

/// The share of `probes` 32 × 32 patches whose best normalised cross-correlation with any other
/// position (at least a patch away) exceeds `tau`: recurring features, with or without a
/// lattice. Probes sit at hashed positions, the same for every image of a size.
pub fn duplicate_share(g: &Grey, probes: usize, tau: f64) -> f64 {
    const P: usize = 32;
    let (size, n) = (g.size, g.size);
    let image = padded(&g.pixels, size, n);
    // Integral images of the pixels and their squares, for each window's mean and variance.
    let w = size + 1;
    let mut sum = vec![0.0; w * w];
    let mut sq = vec![0.0; w * w];
    for y in 0..size {
        for x in 0..size {
            let p = g.pixels[y * size + x];
            sum[(y + 1) * w + x + 1] =
                p + sum[y * w + x + 1] + sum[(y + 1) * w + x] - sum[y * w + x];
            sq[(y + 1) * w + x + 1] =
                p * p + sq[y * w + x + 1] + sq[(y + 1) * w + x] - sq[y * w + x];
        }
    }
    let window = |t: &[f64], x: usize, y: usize| {
        t[(y + P) * w + x + P] - t[y * w + x + P] - t[(y + P) * w + x] + t[y * w + x]
    };
    let positions = size - P;
    let mut duplicated = 0;
    for k in 0..probes {
        let h = render_engine::material::sampling::pcg3d([k as u32, 4242, size as u32]);
        let (px, py) = (h[0] as usize % positions, h[1] as usize % positions);
        let patch: Vec<f64> = (0..P * P)
            .map(|i| g.pixels[(py + i / P) * size + px + i % P])
            .collect();
        let pm = patch.iter().sum::<f64>() / (P * P) as f64;
        let ps = (patch.iter().map(|p| (p - pm).powi(2)).sum::<f64>()).sqrt();
        if ps < 1e-9 {
            continue;
        }
        let centred: Vec<f64> = patch.iter().map(|p| p - pm).collect();
        let mut kernel = vec![C(0.0, 0.0); n * n];
        for y in 0..P {
            for x in 0..P {
                kernel[y * n + x] = C(centred[y * P + x], 0.0);
            }
        }
        fft2(&mut kernel, n, false);
        // Cross-correlation: image × conj(kernel).
        let mut cross: Vec<C> = image
            .iter()
            .zip(&kernel)
            .map(|(a, b)| *a * C(b.0, -b.1))
            .collect();
        fft2(&mut cross, n, true);
        let mut best = f64::MIN;
        for y in 0..positions {
            for x in 0..positions {
                if x.abs_diff(px) < P && y.abs_diff(py) < P {
                    continue;
                }
                let s = window(&sum, x, y);
                let var = window(&sq, x, y) - s * s / (P * P) as f64;
                if var < 1e-9 {
                    continue;
                }
                let ncc = cross[y * n + x].0 / (n * n) as f64 / (ps * var.sqrt());
                best = best.max(ncc);
            }
        }
        if best > tau {
            duplicated += 1;
        }
    }
    duplicated as f64 / probes as f64
}

/// The standard deviation relative to `reference`'s.
pub fn contrast(g: &Grey, reference: &Grey) -> f64 {
    g.mean_std().1 / reference.mean_std().1
}

/// The 1-Wasserstein distance between the two histograms (mean quantile distance), in units of
/// `reference`'s standard deviation.
pub fn histogram_w1(g: &Grey, reference: &Grey) -> f64 {
    let sorted = |v: &[f64]| {
        let mut v = v.to_vec();
        v.sort_by(f64::total_cmp);
        v
    };
    let (a, b) = (sorted(&g.pixels), sorted(&reference.pixels));
    let d = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).sum::<f64>() / a.len() as f64;
    d / reference.mean_std().1
}
