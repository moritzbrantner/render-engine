//! Texture choices used by the native and WebGPU kit material benchmarks.
use render_engine::{material::Sampler, wgpu};
use render_engine_kits::texture::{self, Encoding};
use std::{hint::black_box, time::Instant};

#[test]
fn texture_encodings_match_device_features_and_file_formats() {
    let png = include_bytes!("fixtures/kit/resources/white.png");
    let basis = include_bytes!("fixtures/white.ktx2");
    let bc = wgpu::Features::TEXTURE_COMPRESSION_BC;
    for (name, encoding) in [("rgba8", Encoding::Rgba8), ("bc7", Encoding::Bc7)] {
        assert_eq!(Encoding::from_name(name), Some(encoding));
        assert_eq!(encoding.name(), name);
        assert!(encoding.supported(bc));
        assert_eq!(
            encoding.supported(wgpu::Features::empty()),
            encoding == Encoding::Rgba8
        );
        for srgb in [false, true] {
            for (file, output) in [
                (png.as_slice(), Encoding::Rgba8),
                (basis.as_slice(), encoding),
            ] {
                let t = texture::decode(file, srgb, Sampler::default(), encoding).unwrap();
                assert_eq!(t.format, output.format(srgb));
                assert_eq!((t.width, t.height, t.levels.len()), (2, 2, 2));
            }
        }
    }
    assert_eq!(Encoding::from_name("etc2"), None);
}

#[test]
fn one_pixel_axes_preserve_colour_and_alpha_at_the_last_mip() {
    let source = [[0, 0, 0, 240], [255, 255, 255, 16], [255, 0, 128, 255]].concat();
    for (width, height) in [(1, 3), (3, 1)] {
        for (srgb, last) in [(true, [188, 188, 188, 128]), (false, [128; 4])] {
            let levels = texture::box_mips(source.clone(), width, height, srgb);
            assert_eq!(levels[0], source);
            assert_eq!(levels[1..], [last.to_vec()]);
        }
    }
}

fn time(calls: usize, mut run: impl FnMut()) -> f64 {
    run();
    let mut samples = Vec::new();
    for _ in 0..11 {
        let start = Instant::now();
        for _ in 0..calls {
            run();
        }
        samples.push(start.elapsed().as_nanos() as f64 / calls as f64);
    }
    samples.sort_by(f64::total_cmp);
    samples[5]
}

#[test]
#[ignore = "release CPU benchmark"]
fn time_kit_texture_mips() {
    let features = wgpu::Features::TEXTURE_COMPRESSION_BC;
    for (format, bytes) in [
        (
            "png",
            include_bytes!("fixtures/kit/resources/white.png").as_slice(),
        ),
        ("ktx2", include_bytes!("fixtures/white.ktx2").as_slice()),
    ] {
        for name in ["rgba8", "bc7"] {
            let ns = time(64, || {
                let encoding = Encoding::from_name(black_box(name)).unwrap();
                assert!(encoding.supported(black_box(features)));
                black_box(
                    texture::decode(black_box(bytes), true, Sampler::default(), encoding).unwrap(),
                );
            });
            println!("{format} {name} {ns:.1} ns/decode");
        }
    }
    for (width, height) in [(1, 1), (2, 2), (64, 64), (257, 129)] {
        let rgba: Vec<u8> = (0..width * height * 4)
            .map(|i| (i ^ (i >> 7)) as u8)
            .collect();
        for srgb in [false, true] {
            let ns = time((262144 / rgba.len()).clamp(4, 1024), || {
                black_box(texture::box_mips(
                    black_box(rgba.clone()),
                    width,
                    height,
                    srgb,
                ));
            });
            println!("{width}x{height} srgb={srgb} {ns:.1} ns/map");
        }
    }
}
