//! Non-repetitive material sampling (#263): the hash and lattice on the CPU and the GPU, and
//! frames that must match: plain sampling is the default, hex tiling leaves constant textures
//! and normal maps as they are (each copy's normal turned back), a world mapping draws what the
//! same UVs draw, and its lattice is continuous across instances.

use glam::{Mat4, Vec2, Vec3, Vec4};
use render_engine::{
    headless::Headless,
    material::{sampling::*, *},
    mesh::*,
    renderer::Viewport,
    scene::*,
    world::*,
};

// ------------------------------------------------------------------------------- CPU

/// The report's CPU reference (shader-lab#42, `pcg_lab.pcg3d`).
const PCG3D_GOLDEN: [([u32; 3], [u32; 3]); 5] = [
    ([0, 0, 0], [0x9baf_d7c6, 0xa8e8_8a6b, 0x3f15_482c]),
    ([1, 2, 3], [0xfa9f_79a6, 0x48f2_f44c, 0x596f_5ab1]),
    ([0xffff_ffff, 0, 7], [0x3cc3_de4a, 0xc605_f1cd, 0xa4d2_84e3]),
    (
        [0xffff_fffb, 12345, 1],
        [0x3bcd_5135, 0xf9a3_a866, 0xdaac_ac1e],
    ),
    (
        [1000, 0xffff_fff9, 0x9e37_79b9],
        [0x093e_ea40, 0xeab9_422a, 0x1c65_704a],
    ),
];

#[test]
fn pcg3d_matches_the_reports_reference() {
    for (input, want) in PCG3D_GOLDEN {
        assert_eq!(pcg3d(input), want, "{input:x?}");
    }
}

/// Points spread over a few lattice cells, deterministic.
fn points() -> impl Iterator<Item = Vec2> {
    (0..4000u32).map(|i| {
        let h = pcg3d([i, 17, 3]);
        Vec2::new(h[0] as f32, h[1] as f32) / u32::MAX as f32 * 7.3 - 2.1
    })
}

#[test]
fn hex_weights_sum_to_one_and_drop_small_copies() {
    let default = HexTiling::default();
    for uv in points() {
        let (bary, cells) = tri_grid(uv);
        assert!((bary.element_sum() - 1.0).abs() < 1e-5, "{uv} {bary}");
        assert!(bary.min_element() >= -1e-6, "{uv} {bary}");
        // The three vertices are distinct neighbours.
        assert!(cells[0] != cells[1] && cells[1] != cells[2] && cells[0] != cells[2]);
        for skip in [0.0, default.skip_below, 0.05] {
            let w = hex_weights(bary, default.contrast, default.exponent, skip);
            assert!((w.element_sum() - 1.0).abs() < 1e-5, "{uv} {w}");
            assert!(w.min_element() >= 0.0);
            assert!(w.to_array().iter().all(|&x| x == 0.0 || x >= skip * 0.99));
            let detail = Vec3::new(0.1, 0.9, 0.5);
            assert!((blend_weights(w, detail).element_sum() - 1.0).abs() < 1e-5);
        }
    }
    // The fast path: most pixels read fewer than three copies.
    let reads: usize = points()
        .map(|uv| {
            let w = hex_weights(tri_grid(uv).0, 0.6, 7.0, 1e-3);
            w.to_array().iter().filter(|&&x| x > 0.0).count()
        })
        .sum();
    let mean = reads as f32 / 4000.0;
    assert!((1.2..2.4).contains(&mean), "{mean} copies read on average");
    // Contrast 0.5 leaves the weights as they are.
    let w = Vec3::new(0.2, 0.3, 0.5);
    assert!((gain3(w, 0.5) - w).abs().max_element() < 1e-5);
}

#[test]
fn hex_copy_selection_handles_the_cutoff_across_supported_exponents() {
    for uv in points().take(512) {
        let bary = tri_grid(uv).0;
        for contrast in [0.01, 0.6, 0.99] {
            let g = gain3(bary, contrast);
            for exponent in [1.0, 3.25, 7.0, 64.0] {
                let powers = Vec3::new(g.x.powf(exponent), g.y.powf(exponent), g.z.powf(exponent));
                let exact = powers / powers.element_sum();
                for w in exact
                    .to_array()
                    .into_iter()
                    .filter(|w| (0.0..=0.3).contains(w))
                {
                    for skip in [w.next_down().max(0.0), w, w.next_up()] {
                        let kept = Vec3::select(exact.cmpge(Vec3::splat(skip)), exact, Vec3::ZERO);
                        let want = kept / kept.element_sum();
                        let got = hex_weights(bary, contrast, exponent, skip);
                        assert_eq!(
                            got.cmpgt(Vec3::ZERO),
                            want.cmpgt(Vec3::ZERO),
                            "{uv}, contrast {contrast}, exponent {exponent}, skip {skip}"
                        );
                        assert!(got.abs_diff_eq(want, 2e-6));
                    }
                }
            }
        }
    }
}

#[test]
fn a_constant_texture_blends_to_itself_and_normals_follow_their_copy() {
    for uv in points().take(500) {
        let (bary, cells) = tri_grid(uv);
        let w = blend_weights(hex_weights(bary, 0.6, 7.0, 1e-3), Vec3::new(0.3, 0.7, 0.2));
        // A constant texture blends to itself.
        let c = Vec4::new(0.31, 0.52, 0.12, 1.0);
        let blended = c * w.x + c * w.y + c * w.z;
        assert!((blended - c).abs().max_element() < 1e-5);
        // A copy turned by R and offset by o shows the relief g(uv) = h(R·uv + o). Its normal
        // map texel at R·uv + o holds h's slope there; turned back by R it must be g's own slope
        // at uv, which finite differences of g measure.
        let h = |p: Vec2| 0.05 * (6.0 * p.x).sin() * (4.0 * p.y + 1.0).cos() + 0.02 * p.y * p.y;
        let slope = |f: &dyn Fn(Vec2) -> f32, p: Vec2| {
            let e = 1e-3;
            Vec2::new(
                f(p + Vec2::X * e) - f(p - Vec2::X * e),
                f(p + Vec2::Y * e) - f(p - Vec2::Y * e),
            ) / (2.0 * e)
        };
        let normal = |s: Vec2| Vec3::new(-s.x, -s.y, 1.0).normalize();
        for cell in cells {
            let k = hash3(cell, 7);
            let angle = k.z * std::f32::consts::TAU;
            let (s, co) = angle.sin_cos();
            let r = |p: Vec2| Vec2::new(co * p.x - s * p.y, s * p.x + co * p.y) + k.truncate();
            let g = |p: Vec2| h(r(p));
            let read = normal(slope(&h, r(uv)));
            let want = normal(slope(&g, uv));
            assert!(
                (rotate_back(read, angle) - want).abs().max_element() < 2e-3,
                "{uv} {angle}: {} against {want}",
                rotate_back(read, angle)
            );
        }
    }
}

// ------------------------------------------------------------------------------- GPU

/// `lit.wgsl`'s hash, run in a compute shader against [`pcg3d`] and [`hash3`].
#[test]
fn the_shaders_pcg3d_is_bit_exact() {
    let source = include_str!("../src/shaders/lit.wgsl");
    let hash = source
        .split("// sampling-hash-begin")
        .nth(1)
        .and_then(|s| s.split("// sampling-hash-end").next())
        .expect("lit.wgsl's sampling-hash markers");
    let kernel = format!(
        "{hash}
        @group(0) @binding(0) var<storage, read> inputs: array<vec4<u32>>;
        @group(0) @binding(1) var<storage, read_write> outputs: array<vec4<u32>>;
        @compute @workgroup_size(64)
        fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
            let i = id.x;
            if (i >= arrayLength(&inputs)) {{ return; }}
            let v = inputs[i];
            let h = pcg3d(v.xyz);
            let f = sampling_hash3(bitcast<vec2<i32>>(v.xy), v.z);
            outputs[2u * i] = vec4(h, 0u);
            outputs[2u * i + 1u] = vec4(bitcast<vec3<u32>>(f), 0u);
        }}"
    );
    let mut inputs: Vec<[u32; 4]> = PCG3D_GOLDEN
        .iter()
        .map(|(v, _)| [v[0], v[1], v[2], 0])
        .collect();
    inputs.extend((0..4091u32).map(|i| {
        let h = pcg3d([i, i ^ 0x5bd1_e995, 99]);
        [h[0], h[1], h[2] >> (i % 32), 0]
    }));
    let gpu = Headless::new().expect("a wgpu adapter");
    let device = gpu.renderer().device();
    let queue = gpu.renderer().queue();
    use wgpu::util::DeviceExt;
    let input = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(&inputs),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let size = (inputs.len() * 32) as u64;
    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let read = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("pcg3d probe"),
        source: wgpu::ShaderSource::Wgsl(kernel.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: input.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: output.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups((inputs.len() as u32).div_ceil(64), 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &read, 0, size);
    queue.submit([encoder.finish()]);
    read.slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let got: Vec<[u32; 4]> =
        bytemuck::cast_slice(&read.slice(..).get_mapped_range().unwrap()).to_vec();
    for (i, v) in inputs.iter().enumerate() {
        let want = pcg3d([v[0], v[1], v[2]]);
        assert_eq!(got[2 * i][..3], want, "pcg3d({v:x?})");
        let f = hash3(glam::IVec2::new(v[0] as i32, v[1] as i32), v[2]);
        let f = [f.x.to_bits(), f.y.to_bits(), f.z.to_bits()];
        assert_eq!(got[2 * i + 1][..3], f, "hash3({v:x?})");
    }
    for (i, (_, want)) in PCG3D_GOLDEN.iter().enumerate() {
        assert_eq!(got[2 * i][..3], *want);
    }
}

/// 32 × 32 texels with their box-filtered mip chain from `texel(x, y)`.
fn texture(srgb: bool, texel: impl Fn(u32, u32) -> [u8; 4]) -> TextureData {
    let size = 32u32;
    let mut levels = vec![
        (0..size * size)
            .flat_map(|i| texel(i % size, i / size))
            .collect::<Vec<u8>>(),
    ];
    let mut s = size;
    while s > 1 {
        let prev = levels.last().unwrap();
        let half = s / 2;
        let mut next = Vec::new();
        for y in 0..half {
            for x in 0..half {
                for c in 0..4 {
                    let at = |dx: u32, dy: u32| {
                        u32::from(prev[(((2 * y + dy) * s + 2 * x + dx) * 4 + c) as usize])
                    };
                    next.push(((at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1) + 2) / 4) as u8);
                }
            }
        }
        levels.push(next);
        s = half;
    }
    TextureData {
        width: size,
        height: size,
        format: if srgb {
            wgpu::TextureFormat::Rgba8UnormSrgb
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        },
        levels,
        sampler: Sampler::default(),
    }
}

/// A tangent-space normal as a normal map texel.
fn encode(n: Vec3) -> [u8; 4] {
    let e = (n.normalize() * 0.5 + 0.5) * 255.0;
    [e.x.round() as u8, e.y.round() as u8, e.z.round() as u8, 255]
}

fn scene() -> Scene {
    Scene {
        camera: Camera {
            eye: Vec3::new(0.3, 3.0, 5.0),
            target: Vec3::new(0.0, 0.0, -1.0),
            up: Vec3::Y,
            fov_y: 50f32.to_radians(),
            near: 0.1,
            ev100: 12.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::AcesFitted,
        },
        clear_color: Vec3::new(0.2, 0.3, 0.5),
        sun: Some(Sun {
            direction: Vec3::new(0.5, -0.6, -0.4).normalize(),
            color: Vec3::ONE,
            illuminance: 10_000.0,
            shadows: None,
        }),
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 400.0,
        },
        point_lights: Vec::new(),
        spot_lights: Vec::new(),
        shadow_maps: ShadowMapSizes::default(),
        environment: None,
        fog: None,
        overlay: Vec::new(),
        time: 0.0,
        moon: None,
        sky: None,
    }
}

/// A `size` square in the XZ plane at `centre`, its UVs `(x, z) / metres` in world space and
/// MikkTSpace tangents.
fn ground(centre: Vec3, size: f32, metres: f32) -> MeshData {
    let mut m = MeshData::shape(Shape::Plane(Vec2::splat(size)));
    m.uvs = m
        .positions
        .iter()
        .map(|p| Vec2::new(p.x + centre.x, p.z + centre.z) / metres)
        .collect();
    m.generate_tangents().unwrap();
    m
}

struct Bench {
    gpu: Headless,
    world: World,
    viewport: Viewport,
}

impl Bench {
    fn new() -> Self {
        let gpu = Headless::new().expect("a wgpu adapter");
        let world = World::new(gpu.renderer());
        let viewport = Viewport::new(gpu.renderer(), 128, 96);
        Self {
            gpu,
            world,
            viewport,
        }
    }

    fn frame(&mut self, scene: &Scene, draws: &[(MeshId, MaterialId, Vec3)]) -> Vec<u8> {
        let instances: Vec<Instance> = draws
            .iter()
            .map(|&(mesh, material, at)| Instance {
                mesh,
                material,
                world_from_local: Mat4::from_translation(at),
                skin: None,
                shadow: Default::default(),
                appearance: Default::default(),
                previous_world_from_local: None,
            })
            .collect();
        self.gpu
            .render(&mut self.viewport, &self.world, scene, &instances)
            .unwrap()
            .rgba
    }
}

/// The largest difference of any channel, and how many channels differ by more than `tolerance`.
fn compare(a: &[u8], b: &[u8], tolerance: u8) -> (u8, usize) {
    let max = a.iter().zip(b).map(|(x, y)| x.abs_diff(*y)).max().unwrap();
    let over = a
        .iter()
        .zip(b)
        .filter(|(x, y)| x.abs_diff(**y) > tolerance)
        .count();
    (max, over)
}

fn hex() -> Sampling {
    Sampling {
        stochastic: Stochastic::Hex(HexTiling {
            seed: 11,
            ..HexTiling::default()
        }),
        ..Sampling::default()
    }
}

#[test]
fn plain_sampling_is_the_default_and_offset_copies_leave_constant_maps_alone() {
    let mut b = Bench::new();
    let mesh = b.world.add_mesh(&ground(Vec3::ZERO, 8.0, 1.0));
    let tilt = Vec3::new(0.35, -0.25, 0.9);
    let flat = b
        .world
        .add_texture(&texture(true, |_, _| [150, 120, 90, 255]));
    let tilted = b.world.add_texture(&texture(false, |_, _| encode(tilt)));
    let material = |sampling| StandardMaterial {
        base_color_texture: Some(flat),
        normal_map_texture: Some(tilted),
        perceptual_roughness: 0.6,
        sampling,
        ..StandardMaterial::default()
    };
    let none = b.world.add_material(&material(None));
    let plain = b.world.add_material(&material(Some(Sampling::default())));
    let hex_with = |rotation| {
        let Stochastic::Hex(h) = hex().stochastic else {
            unreachable!()
        };
        Some(Sampling {
            stochastic: Stochastic::Hex(HexTiling { rotation, ..h }),
            ..Sampling::default()
        })
    };
    let offsets = b.world.add_material(&material(hex_with(HexRotation::None)));
    let turned = b.world.add_material(&material(hex_with(HexRotation::Free)));
    let s = scene();
    let reference = b.frame(&s, &[(mesh, none, Vec3::ZERO)]);
    assert_eq!(b.frame(&s, &[(mesh, plain, Vec3::ZERO)]), reference);
    // Offset copies of constant maps read the same colour and normal.
    let (max, _) = compare(&b.frame(&s, &[(mesh, offsets, Vec3::ZERO)]), &reference, 1);
    assert!(max <= 1, "hex tiling of constant maps differs by {max}");
    // Turned copies of a tilted surface tilt their own way (each copy's normal turned with it).
    let (_, over) = compare(&b.frame(&s, &[(mesh, turned, Vec3::ZERO)]), &reference, 3);
    assert!(
        over * 10 > reference.len(),
        "turned copies change the shading: {over}"
    );
}

#[test]
fn hex_tiling_breaks_the_repeat_and_world_mappings_match_the_same_uvs() {
    let mut b = Bench::new();
    let metres = 0.75;
    let mesh = b.world.add_mesh(&ground(Vec3::ZERO, 8.0, metres));
    // An asymmetric pattern and a normal map tilting differently along u and v, so a swapped,
    // mirrored or unrotated frame shows.
    let color = b.world.add_texture(&texture(true, |x, y| {
        let v = ((x * 7 + y * 3) % 32 * 6 + 40) as u8;
        [v, (y * 6 + 30) as u8, 90, 255]
    }));
    let normal = b.world.add_texture(&texture(false, |x, y| {
        encode(Vec3::new(
            (x as f32 / 31.0 - 0.5) * 0.8,
            if y < 16 { 0.3 } else { -0.15 },
            1.0,
        ))
    }));
    let material = |sampling| StandardMaterial {
        base_color_texture: Some(color),
        normal_map_texture: Some(normal),
        perceptual_roughness: 0.5,
        sampling,
        ..StandardMaterial::default()
    };
    let uv0 = b.world.add_material(&material(None));
    let planar = Sampling {
        mapping: Mapping::WorldPlanar {
            up: Axis::Y,
            metres_per_tile: metres,
        },
        ..Sampling::default()
    };
    let world = b.world.add_material(&material(Some(planar)));
    let triplanar = b.world.add_material(&material(Some(Sampling {
        mapping: Mapping::Triplanar {
            metres_per_tile: metres,
            sharpness: 4.0,
            skip_below: 0.01,
        },
        ..Sampling::default()
    })));
    let hexed = b.world.add_material(&material(Some(Sampling {
        stochastic: hex().stochastic,
        ..planar
    })));
    let s = scene();
    let reference = b.frame(&s, &[(mesh, uv0, Vec3::ZERO)]);
    let pixels = reference.len();
    // The projection's u and v are the plane's UVs, its tangent frame their surface gradients;
    // the mip level comes from the same derivatives, through `textureSampleGrad`.
    for (name, m) in [("planar", world), ("triplanar", triplanar)] {
        let (max, over) = compare(&b.frame(&s, &[(mesh, m, Vec3::ZERO)]), &reference, 3);
        assert!(
            over * 200 < pixels,
            "{name}: {over} channels over 3 (max {max})"
        );
    }
    let (_, over) = compare(&b.frame(&s, &[(mesh, hexed, Vec3::ZERO)]), &reference, 3);
    assert!(
        over * 4 > pixels,
        "hex tiling changes the ground: {over} channels"
    );
}

#[test]
fn a_world_lattice_is_continuous_across_chunks() {
    let mut b = Bench::new();
    let color = b.world.add_texture(&texture(true, |x, y| {
        [
            ((x * 13 + y * 5) % 32 * 7 + 20) as u8,
            (y * 7) as u8,
            60,
            255,
        ]
    }));
    let sampling = Sampling {
        mapping: Mapping::WorldPlanar {
            up: Axis::Y,
            metres_per_tile: 0.6,
        },
        macro_variation: MacroVariation::Noise {
            scale_m: 2.0,
            strength: 0.3,
        },
        ..hex()
    };
    let material = b.world.add_material(&StandardMaterial {
        base_color_texture: Some(color),
        sampling: Some(sampling),
        ..StandardMaterial::default()
    });
    // One 8 m plane against four 4 m chunks with their own meshes and transforms.
    let whole = b.world.add_mesh(&ground(Vec3::ZERO, 8.0, 1.0));
    let chunk = b.world.add_mesh(&ground(Vec3::ZERO, 4.0, 1.0));
    let s = scene();
    let reference = b.frame(&s, &[(whole, material, Vec3::ZERO)]);
    let chunks: Vec<_> = [(-2.0, -2.0), (2.0, -2.0), (-2.0, 2.0), (2.0, 2.0)]
        .map(|(x, z)| (chunk, material, Vec3::new(x, 0.0, z)))
        .to_vec();
    let (max, over) = compare(&b.frame(&s, &chunks), &reference, 2);
    // Only the chunks' shared edges may resolve differently under MSAA.
    assert!(
        over * 500 < reference.len(),
        "{over} channels over 2 (max {max})"
    );
}

#[test]
fn a_world_mapped_cut_out_shadows_as_it_draws() {
    let mut b = Bench::new();
    let metres = 0.5;
    // Holes every half metre: the leaf's alpha checker.
    let leaf = b.world.add_texture(&texture(true, |x, y| {
        let a = if (x / 8 + y / 8) % 2 == 0 { 255 } else { 0 };
        [80, 140, 60, a]
    }));
    let masked = |sampling| StandardMaterial {
        base_color_texture: Some(leaf),
        alpha_mode: AlphaMode::Mask(0.5),
        double_sided: true,
        sampling,
        ..StandardMaterial::default()
    };
    let uv0 = b.world.add_material(&masked(None));
    let world = b.world.add_material(&masked(Some(Sampling {
        mapping: Mapping::WorldPlanar {
            up: Axis::Y,
            metres_per_tile: metres,
        },
        ..Sampling::default()
    })));
    let floor = b
        .world
        .add_material(&StandardMaterial::color(Vec3::splat(0.7)));
    let canopy = b
        .world
        .add_mesh(&ground(Vec3::new(0.0, 1.0, 0.0), 3.0, metres));
    let below = b.world.add_mesh(&ground(Vec3::ZERO, 10.0, 1.0));
    let mut s = scene();
    s.sun.as_mut().unwrap().shadows = Some(SunShadows::default());
    let draw = |m| {
        [
            (canopy, m, Vec3::new(0.0, 1.0, 0.0)),
            (below, floor, Vec3::ZERO),
        ]
    };
    let reference = b.frame(&s, &draw(uv0));
    let (max, over) = compare(&b.frame(&s, &draw(world)), &reference, 3);
    assert!(
        over * 200 < reference.len(),
        "{over} channels over 3 (max {max})"
    );
}
