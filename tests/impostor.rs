//! Octahedral impostors (#388): on the GPU, the frames a view blends and their weights match the
//! CPU reference (`impostor::OctahedralImpostor::blend`); an impostor baked here from an
//! ellipsoid (albedo, object-space normals and depth, as asset-tooling bakes its atlases) draws
//! like the ellipsoid itself from views between its frames, turned with its instance, lit and
//! unlit, and casts its shadow like it; and it draws under every anti-aliasing and the SSAO
//! prepass.

use glam::{Mat4, Quat, UVec2, Vec2, Vec3};
use render_engine::{
    headless::Headless,
    impostor::{ImpostorLayout, OctahedralImpostor},
    material::*,
    mesh::*,
    renderer::{AmbientOcclusion, Msaa, TemporalAntiAliasing, Viewport},
    scene::*,
    wgpu,
    world::*,
};

const SIZE: u32 = 256;

fn scene(eye: Vec3, target: Vec3, sun: Option<Vec3>) -> Scene {
    scene_with_fov(eye, target, sun, 40.0)
}

/// The same through a vertical field of view of `fov` degrees.
fn scene_with_fov(eye: Vec3, target: Vec3, sun: Option<Vec3>, fov: f32) -> Scene {
    Scene {
        camera: Camera {
            eye,
            target,
            up: Vec3::Y,
            fov_y: fov.to_radians(),
            near: 0.1,
            ev100: 12.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::AcesFitted,
        },
        clear_color: Vec3::ZERO,
        sun: sun.map(|d| Sun {
            direction: d.normalize(),
            color: Vec3::ONE,
            illuminance: 20_000.0,
            shadows: Some(SunShadows::single_cascade(30.0)),
        }),
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 1_500.0,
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

fn instance(mesh: MeshId, material: MaterialId, world_from_local: Mat4) -> Instance {
    Instance {
        mesh,
        material,
        world_from_local,
        skin: None,
        shadow: Default::default(),
        appearance: Default::default(),
        previous_world_from_local: None,
    }
}

fn texture(size: u32, texels: Vec<[u8; 4]>, srgb: bool) -> TextureData {
    TextureData {
        width: size,
        height: size,
        format: if srgb {
            wgpu::TextureFormat::Rgba8UnormSrgb
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        },
        levels: vec![texels.into_flattened()],
        sampler: Sampler {
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Sampler::default()
        },
    }
}

fn byte(x: f32) -> u8 {
    (x.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// An ellipsoid in a mesh's frame, coloured by where on it a point lies.
#[derive(Clone, Copy)]
struct Ellipsoid {
    center: Vec3,
    radii: Vec3,
}

impl Ellipsoid {
    const TEST: Self = Self {
        center: Vec3::new(0.3, 3.0, -0.2),
        radii: Vec3::new(1.3, 2.4, 0.8),
    };

    fn albedo(&self, p: Vec3) -> Vec3 {
        let q = (p - self.center) / self.radii;
        Vec3::new(0.45 + 0.35 * q.x, 0.45 + 0.35 * q.y, 0.45 - 0.35 * q.z)
    }

    fn normal(&self, p: Vec3) -> Vec3 {
        ((p - self.center) / (self.radii * self.radii)).normalize()
    }

    /// Where the ray from `origin` along unit `dir` first meets it.
    fn hit(&self, origin: Vec3, dir: Vec3) -> Option<Vec3> {
        let o = (origin - self.center) / self.radii;
        let d = dir / self.radii;
        let (a, b, c) = (d.dot(d), o.dot(d), o.dot(o) - 1.0);
        let disc = b * b - a * c;
        (disc >= 0.0).then(|| origin + dir * ((-b - disc.sqrt()) / a))
    }

    /// As a mesh: a UV sphere scaled to it, coloured per vertex by `albedo`.
    fn mesh(&self) -> MeshData {
        let mut mesh = MeshData::shape(Shape::Sphere {
            radius: 1.0,
            sectors: 64,
            stacks: 48,
        });
        mesh.positions = mesh
            .positions
            .iter()
            .map(|p| self.center + *p * self.radii)
            .collect();
        mesh.normals = mesh.positions.iter().map(|p| self.normal(*p)).collect();
        mesh.colors = mesh
            .positions
            .iter()
            .map(|p| self.albedo(*p).extend(1.0))
            .collect();
        mesh.uvs.clear();
        mesh.tangents.clear();
        mesh
    }
}

/// An impostor's three maps, baked from `shape` as asset-tooling bakes them: per frame an
/// orthographic view along its direction over the sphere, `texels` a frame.
fn bake(atlas: &OctahedralImpostor, shape: &Ellipsoid, texels: u32) -> [TextureData; 3] {
    let size = atlas.frames * texels;
    let mut albedo = vec![[0u8; 4]; (size * size) as usize];
    let mut normal = vec![[128u8, 128, 128, 128]; (size * size) as usize];
    let mut data = vec![[0u8, 230, 0, 255]; (size * size) as usize];
    let r = atlas.radius;
    for row in 0..atlas.frames {
        for col in 0..atlas.frames {
            let view = atlas.frame_direction(UVec2::new(col, row));
            let (right, up) = if view == Vec3::Y {
                // asset-tooling's frame_basis at the pole, independent of the renderer.
                (Vec3::X, Vec3::NEG_Z)
            } else {
                OctahedralImpostor::frame_axes(view)
            };
            for j in 0..texels {
                for i in 0..texels {
                    let s = (i as f32 + 0.5) / texels as f32;
                    let t = (j as f32 + 0.5) / texels as f32;
                    let on_plane =
                        atlas.center + right * (2.0 * s - 1.0) * r + up * (1.0 - 2.0 * t) * r;
                    let texel = ((row * texels + j) * size + col * texels + i) as usize;
                    let Some(p) = shape.hit(on_plane + view * 2.0 * r, -view) else {
                        continue;
                    };
                    let c = shape.albedo(p);
                    albedo[texel] = [byte(c.x), byte(c.y), byte(c.z), 255];
                    let n = shape.normal(p) * 0.5 + 0.5;
                    let depth = 0.5 + (p - atlas.center).dot(view) / (2.0 * r);
                    normal[texel] = [byte(n.x), byte(n.y), byte(n.z), byte(depth)];
                    // Translucent on its upper half, roughness 0.8.
                    data[texel] = [if p.y > shape.center.y { 255 } else { 0 }, 204, 0, 255];
                }
            }
        }
    }
    [
        texture(size, albedo, false),
        texture(size, normal, false),
        texture(size, data, false),
    ]
}

fn impostor_material(
    world: &mut World,
    atlas: OctahedralImpostor,
    maps: [TextureData; 3],
    unlit: bool,
) -> MaterialId {
    let [albedo, normal, data] = maps;
    let material = StandardMaterial {
        base_color_texture: Some(world.add_texture(&albedo)),
        normal_map_texture: Some(world.add_texture(&normal)),
        metallic_roughness_texture: Some(world.add_texture(&data)),
        alpha_mode: AlphaMode::Mask(0.5),
        unlit,
        // The data map's green is the roughness.
        perceptual_roughness: 1.0,
        impostor: Some(atlas),
        ..StandardMaterial::default()
    };
    world.add_material(&material)
}

fn render(
    gpu: &Headless,
    viewport: &mut Viewport,
    world: &World,
    scene: &Scene,
    at: &[Instance],
) -> Vec<u8> {
    gpu.render(viewport, world, scene, at).unwrap().rgba
}

fn covered(p: &[u8]) -> bool {
    p[0].max(p[1]).max(p[2]) > 6
}

/// The share of pixels either image covers that both cover, and the mean channel difference
/// over those.
fn compare(a: &[u8], b: &[u8]) -> (f32, f32) {
    let (mut both, mut either, mut diff) = (0u32, 0u32, 0u32);
    for (x, y) in a.chunks(4).zip(b.chunks(4)) {
        let (cx, cy) = (covered(x), covered(y));
        either += u32::from(cx || cy);
        if cx && cy {
            both += 1;
            diff += (0..3).map(|c| u32::from(x[c].abs_diff(y[c]))).sum::<u32>();
        }
    }
    (
        both as f32 / either.max(1) as f32,
        diff as f32 / (both.max(1) * 3) as f32,
    )
}

/// With `IMPOSTOR_DUMP=<dir>`, writes `a` beside `b` there as a PNG, for a look.
fn dump(name: &str, a: &[u8], b: &[u8]) {
    let Some(dir) = std::env::var_os("IMPOSTOR_DUMP") else {
        return;
    };
    let side = (a.len() / 4) as f32;
    let size = side.sqrt() as u32;
    let mut img = image::RgbaImage::new(size * 2, size);
    for (i, (x, y)) in a.chunks(4).zip(b.chunks(4)).enumerate() {
        let (px, py) = (i as u32 % size, i as u32 / size);
        img.put_pixel(px, py, image::Rgba([x[0], x[1], x[2], 255]));
        img.put_pixel(px + size, py, image::Rgba([y[0], y[1], y[2], 255]));
    }
    img.save(std::path::Path::new(&dir).join(format!("{name}.png")))
        .unwrap();
}

fn view(yaw: f32, pitch: f32, distance: f32, target: Vec3) -> Vec3 {
    target
        + distance
            * Vec3::new(
                yaw.cos() * pitch.cos(),
                pitch.sin(),
                yaw.sin() * pitch.cos(),
            )
}

#[test]
fn the_blended_frames_match_the_cpu_reference() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    // Each frame one flat colour that names it, its depth in the middle: the card's centre
    // shows the three frames' colours by their weights.
    let frames = 8;
    let texels = 4;
    let atlas = OctahedralImpostor::new(
        ImpostorLayout::HemiOctahedral,
        frames,
        Vec3::new(0.0, 2.0, 0.0),
        2.0,
    );
    let size = frames * texels;
    let name = |f: UVec2| Vec3::new(f.x as f32 / 7.0, f.y as f32 / 7.0, 0.5);
    let mut albedo = Vec::new();
    for y in 0..size {
        for x in 0..size {
            let c = name(UVec2::new(x / texels, y / texels));
            albedo.push([byte(c.x), byte(c.y), byte(c.z), 255]);
        }
    }
    let flat = vec![[128u8, 255, 128, 128]; (size * size) as usize];
    let albedo = world.add_texture(&texture(size, albedo, false));
    let flat = world.add_texture(&texture(size, flat, false));
    let material = world.add_material(&StandardMaterial {
        base_color_texture: Some(albedo),
        normal_map_texture: Some(flat),
        alpha_mode: AlphaMode::Mask(0.5),
        unlit: true,
        impostor: Some(atlas),
        ..StandardMaterial::default()
    });
    let card = world.add_mesh(&atlas.card());
    let ball = world.add_mesh(&MeshData::shape(Shape::Sphere {
        radius: 0.5,
        sectors: 16,
        stacks: 12,
    }));
    let target = atlas.center;
    let mut viewport = Viewport::new(gpu.renderer(), 32, 32);
    let centre = |rgba: &[u8]| {
        let i = ((16 * 32 + 16) * 4) as usize;
        [rgba[i], rgba[i + 1], rgba[i + 2]]
    };
    let mut checked = 0;
    for (yaw, pitch) in [
        (0.3, 0.2),
        (1.1, 0.5),
        (2.0, 0.9),
        (2.7, 0.05),
        (4.0, 0.35),
        (5.5, 1.3),
    ] {
        let eye = view(yaw, pitch, 12.0, target);
        let s = scene(eye, target, None);
        let got = centre(&render(
            &gpu,
            &mut viewport,
            &world,
            &s,
            &[instance(card, material, Mat4::IDENTITY)],
        ));
        // The same colour, blended on the CPU, on a plain unlit ball.
        let want: Vec3 = atlas
            .blend((eye - atlas.center).normalize())
            .iter()
            .map(|(f, w)| name(*f) * *w)
            .sum();
        let reference = world.add_material(&StandardMaterial {
            base_color: want.extend(1.0),
            unlit: true,
            ..StandardMaterial::default()
        });
        let at = Mat4::from_translation(target);
        let expected = centre(&render(
            &gpu,
            &mut viewport,
            &world,
            &s,
            &[instance(ball, reference, at)],
        ));
        for c in 0..3 {
            assert!(
                got[c].abs_diff(expected[c]) <= 2,
                "yaw {yaw}, pitch {pitch}: {got:?} against the CPU's {expected:?}"
            );
        }
        checked += 1;
    }
    assert_eq!(checked, 6);
}

#[test]
fn an_impostor_draws_like_the_shape_it_was_baked_from() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let shape = Ellipsoid::TEST;
    let radius = shape.radii.max_element() * 1.02;
    let atlas = OctahedralImpostor::new(ImpostorLayout::HemiOctahedral, 16, shape.center, radius);
    let card = world.add_mesh(&atlas.card());
    let mesh = world.add_mesh(&shape.mesh());
    let plain = |unlit| StandardMaterial {
        unlit,
        perceptual_roughness: 0.8,
        ..StandardMaterial::default()
    };
    let mut viewport = Viewport::new(gpu.renderer(), SIZE, SIZE);
    for unlit in [true, false] {
        let maps = bake(&atlas, &shape, 64);
        let impostor = impostor_material(&mut world, atlas, maps.clone(), unlit);
        let reference = world.add_material(&plain(unlit));
        // Views half way between frames, low and high, the instance turned and scaled.
        for (yaw, pitch, model) in [
            (0.4, 0.15, Mat4::IDENTITY),
            (2.3, 0.6, Mat4::IDENTITY),
            (4.1, 1.0, Mat4::IDENTITY),
            (
                1.0,
                0.3,
                Mat4::from_scale_rotation_translation(
                    Vec3::splat(1.5),
                    Quat::from_rotation_y(0.9),
                    Vec3::new(1.0, 0.0, -2.0),
                ),
            ),
        ] {
            let target = model.transform_point3(shape.center);
            let eye = view(yaw, pitch, 40.0 * model.x_axis.length(), target);
            let s = scene_with_fov(
                eye,
                target,
                (!unlit).then_some(Vec3::new(-0.5, -0.8, -0.3)),
                10.0,
            );
            let a = render(
                &gpu,
                &mut viewport,
                &world,
                &s,
                &[instance(card, impostor, model)],
            );
            let b = render(
                &gpu,
                &mut viewport,
                &world,
                &s,
                &[instance(mesh, reference, model)],
            );
            dump(&format!("shape-{unlit}-{yaw}"), &a, &b);
            if model == Mat4::IDENTITY {
                // Pixel for pixel, the coverage the CPU reference finds (frames, weights and
                // parallax): all but the odd edge pixel.
                let cpu = cpu_coverage(&atlas, &maps, eye, target, SIZE);
                let agree = a
                    .chunks(4)
                    .zip(&cpu)
                    .filter(|(p, c)| covered(p) == (**c >= 0.5))
                    .count();
                let share = agree as f32 / cpu.len() as f32;
                assert!(
                    share > 0.995,
                    "the coverage agrees with the CPU reference on {share}"
                );
            }
            let (overlap, difference) = compare(&a, &b);
            eprintln!(
                "unlit {unlit}, yaw {yaw}, pitch {pitch}: overlap {overlap:.3}, mean difference {difference:.2}"
            );
            assert!(overlap > 0.92, "the silhouettes overlap {overlap}");
            assert!(difference < 2.5, "colours differ by {difference}");
        }
    }
}

#[test]
fn the_polar_frame_draws_the_baked_surface_from_above() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let mut viewport = Viewport::new(gpu.renderer(), SIZE, SIZE);
    let shape = Ellipsoid::TEST;
    let atlas = OctahedralImpostor::new(
        ImpostorLayout::Octahedral,
        15,
        shape.center,
        shape.radii.max_element() * 1.02,
    );
    let card = world.add_mesh(&atlas.card());
    let mesh = world.add_mesh(&shape.mesh());
    let impostor = impostor_material(&mut world, atlas, bake(&atlas, &shape, 64), true);
    let plain = world.add_material(&StandardMaterial {
        unlit: true,
        ..Default::default()
    });
    // The polar frame dominates the blend. The small tilt keeps the camera basis well defined.
    let s = scene_with_fov(
        view(0.6, 1.565, 40.0, shape.center),
        shape.center,
        None,
        10.0,
    );
    let frame = render(
        &gpu,
        &mut viewport,
        &world,
        &s,
        &[instance(card, impostor, Mat4::IDENTITY)],
    );
    let reference = render(
        &gpu,
        &mut viewport,
        &world,
        &s,
        &[instance(mesh, plain, Mat4::IDENTITY)],
    );
    let (overlap, difference) = compare(&frame, &reference);
    assert!(
        overlap > 0.92 && difference < 2.5,
        "polar frame overlap {overlap}, colour difference {difference}"
    );
}

#[test]
fn an_impostor_casts_the_shadow_of_its_shape() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let shape = Ellipsoid::TEST;
    let radius = shape.radii.max_element() * 1.02;
    let sunlight = Vec3::new(1.0, -0.9, 0.2).normalize();
    let pole = Mat4::from_translation(shape.center)
        * Mat4::from_quat(Quat::from_rotation_arc(Vec3::Y, -sunlight))
        * Mat4::from_translation(-shape.center);
    // Rotating the odd atlas about its centre makes the shadow view select the polar cell.
    for (frames, model) in [(16, Mat4::IDENTITY), (15, pole)] {
        let atlas =
            OctahedralImpostor::new(ImpostorLayout::HemiOctahedral, frames, shape.center, radius);
        let card = world.add_mesh(&atlas.card());
        let mesh = world.add_mesh(&shape.mesh());
        let ground = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(30.0))));
        let impostor = impostor_material(&mut world, atlas, bake(&atlas, &shape, 64), false);
        let plain = world.add_material(&StandardMaterial::default());
        // Looking down on the ground beside the shape, the shape itself out of view.
        let s = scene(
            Vec3::new(9.0, 12.0, 1.0),
            Vec3::new(5.0, 0.0, 0.0),
            Some(sunlight),
        );
        let mut viewport = Viewport::new(gpu.renderer(), SIZE, SIZE);
        let floor = instance(ground, plain, Mat4::IDENTITY);
        let lit = render(&gpu, &mut viewport, &world, &s, &[floor]);
        let a = render(
            &gpu,
            &mut viewport,
            &world,
            &s,
            &[floor, instance(card, impostor, model)],
        );
        let b = render(
            &gpu,
            &mut viewport,
            &world,
            &s,
            &[floor, instance(mesh, plain, model)],
        );
        let shadow = |img: &[u8]| -> Vec<bool> {
            img.chunks(4)
                .zip(lit.chunks(4))
                .map(|(p, l)| u32::from(p[1]) + 20 < u32::from(l[1]))
                .collect()
        };
        let (sa, sb) = (shadow(&a), shadow(&b));
        let both = sa.iter().zip(&sb).filter(|(x, y)| **x && **y).count();
        let either = sa.iter().zip(&sb).filter(|(x, y)| **x || **y).count();
        let shaded = sb.iter().filter(|x| **x).count();
        eprintln!(
            "shadow pixels: mesh {shaded}, impostor {}, overlap {both} of {either}",
            sa.iter().filter(|x| **x).count()
        );
        assert!(shaded > 200, "the shape casts a shadow in view: {shaded}");
        assert!(
            both as f32 > 0.85 * either as f32,
            "the shadows overlap {both} of {either}"
        );
    }
}

#[test]
fn an_impostor_draws_under_every_anti_aliasing_and_ambient_occlusion() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let shape = Ellipsoid::TEST;
    let atlas = OctahedralImpostor::new(
        ImpostorLayout::HemiOctahedral,
        8,
        shape.center,
        shape.radii.max_element() * 1.02,
    );
    let card = world.add_mesh(&atlas.card());
    let [albedo, normal, data] = bake(&atlas, &shape, 32);
    let textures = [albedo, normal, data].map(|t| world.add_texture(&t));
    let material = StandardMaterial {
        base_color_texture: Some(textures[0]),
        normal_map_texture: Some(textures[1]),
        metallic_roughness_texture: Some(textures[2]),
        alpha_mode: AlphaMode::Mask(0.5),
        impostor: Some(atlas),
        ..StandardMaterial::default()
    };
    let masked = world.add_material(&material);
    let coverage = world.add_material(&StandardMaterial {
        alpha_mode: AlphaMode::AlphaToCoverage,
        ..material
    });
    let target = shape.center;
    let s = scene(
        view(0.7, 0.3, 14.0, target),
        target,
        Some(Vec3::new(-0.5, -0.8, -0.3)),
    );
    let baseline = {
        let mut v = Viewport::new(gpu.renderer(), SIZE, SIZE);
        render(
            &gpu,
            &mut v,
            &world,
            &s,
            &[instance(card, masked, Mat4::IDENTITY)],
        )
    };
    let lit = baseline.chunks(4).filter(|p| covered(p)).count();
    assert!(lit > 1000, "the impostor draws: {lit} pixels");
    for material in [masked, coverage] {
        for (msaa, taa, ssao) in [
            (true, false, false),
            (true, false, true),
            (false, true, false),
            (false, true, true),
        ] {
            let r = gpu.renderer();
            let mut v = Viewport::new(r, SIZE, SIZE);
            if !msaa {
                v.set_msaa(r, Msaa::Off);
            }
            if taa {
                v.set_temporal_anti_aliasing(r, Some(TemporalAntiAliasing::DEFAULT));
            }
            if ssao {
                v.set_ambient_occlusion(r, Some(AmbientOcclusion::default()))
                    .expect("ambient occlusion");
            }
            let at = [instance(card, material, Mat4::IDENTITY)];
            render(&gpu, &mut v, &world, &s, &at);
            let img = render(&gpu, &mut v, &world, &s, &at);
            let (overlap, difference) = compare(&img, &baseline);
            eprintln!(
                "coverage {}, msaa {msaa}, taa {taa}, ssao {ssao}: overlap {overlap:.3}, difference {difference:.2}",
                material == coverage
            );
            assert!(overlap > 0.9 && difference < 8.0, "{overlap} {difference}");
        }
    }
}

/// Time the fragment projection on a textured impostor, including its sun shadow.
#[test]
#[ignore = "hardware GPU timing; run under scripts/gpu-timing.sh"]
fn time_impostor_frame() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let mut viewport = Viewport::new(gpu.renderer(), 1024, 1024);
    let shape = Ellipsoid::TEST;
    let atlas = OctahedralImpostor::new(
        ImpostorLayout::HemiOctahedral,
        16,
        shape.center,
        shape.radii.max_element() * 1.02,
    );
    let card = world.add_mesh(&atlas.card());
    let material = impostor_material(&mut world, atlas, bake(&atlas, &shape, 64), false);
    let instances = [instance(card, material, Mat4::IDENTITY)];
    let s = scene_with_fov(
        view(0.4, 0.15, 40.0, shape.center),
        shape.center,
        Some(Vec3::new(1.0, -0.9, 0.2)),
        10.0,
    );
    gpu.render(&mut viewport, &world, &s, &instances).unwrap();
    let mut times = gpu
        .gpu_frame_times(&mut viewport, &mut world, &s, &instances, 200, None)
        .unwrap()
        .total;
    times.sort_by(f64::total_cmp);
    println!("impostor GPU frame {:.6} ms", times[times.len() / 2]);
}

/// Bilinear, clamped to the edge, of an RGBA8 map (0–1).
fn bilinear(map: &TextureData, uv: Vec2) -> glam::Vec4 {
    let size = map.width as i32;
    let p = uv * map.width as f32 - 0.5;
    let base = p.floor();
    let f = p - base;
    let texel = |x: i32, y: i32| {
        let (x, y) = (x.clamp(0, size - 1), y.clamp(0, size - 1));
        let i = ((y * size + x) * 4) as usize;
        let t = &map.levels[0][i..i + 4];
        glam::Vec4::new(t[0] as f32, t[1] as f32, t[2] as f32, t[3] as f32) / 255.0
    };
    let (x, y) = (base.x as i32, base.y as i32);
    let top = texel(x, y).lerp(texel(x + 1, y), f.x);
    let bottom = texel(x, y + 1).lerp(texel(x + 1, y + 1), f.x);
    top.lerp(bottom, f.y)
}

/// The impostor's coverage per pixel as the CPU reference draws it, seen from `eye` towards
/// `target` (the instance unturned).
fn cpu_coverage(
    atlas: &OctahedralImpostor,
    maps: &[TextureData; 3],
    eye: Vec3,
    target: Vec3,
    size: u32,
) -> Vec<f32> {
    let forward = (target - eye).normalize();
    let right = forward.cross(Vec3::Y).normalize();
    let up = right.cross(forward);
    let tan = (5f32).to_radians().tan();
    let f = (eye - atlas.center).normalize();
    let blend = atlas.blend(f);
    let texels = (maps[0].width / atlas.frames) as f32;
    let mut out = Vec::new();
    for y in 0..size {
        for x in 0..size {
            let sx = ((x as f32 + 0.5) / size as f32 * 2.0 - 1.0) * tan;
            let sy = (1.0 - (y as f32 + 0.5) / size as f32 * 2.0) * tan;
            let ray = (forward + right * sx + up * sy).normalize();
            // The card's plane through the centre, facing the eye.
            let t = (atlas.center - eye).dot(f) / ray.dot(f);
            let origin = eye + ray * t;
            let mut a = 0.0;
            for (frame, w) in blend {
                let uv =
                    atlas.parallax_uv(frame, origin, ray, texels, 2, |uv| bilinear(&maps[1], uv).w);
                a += w * bilinear(&maps[0], uv).w;
            }
            out.push(a);
        }
    }
    out
}
