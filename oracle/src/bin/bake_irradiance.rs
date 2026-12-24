//! Bakes the irradiance volumes of the `irradiance_room` scenario (#669) by path tracing its
//! blocks on the CPU: `<dir>/room_hall.ktx2` and `<dir>/room_chamber.ktx2`, ambient cubes in the
//! layout of Bevy's `IrradianceVolume` (`render_engine::irradiance_volume::IrradianceVoxels`),
//! `E5B9G9R9_UFLOAT_PACK32`, zstd-supercompressed by KTX-Software's `ktx create` (≥ 4.3, on
//! `PATH`), in cd/m² (the scenario's volumes have intensity 1).
//!
//! Each side of each voxel holds the mean radiance over cosine-weighted directions around it:
//! irradiance / π. A path takes the sun at every diffuse bounce (a shadow ray) and the
//! Tiergarten environment map's diffuse cube where it leaves through the window; the sun's direct
//! light on the voxel itself is left out, the renderer adds it. Voxels centred in walls take the
//! mean of their baked neighbours. Deterministic: a voxel's samples are seeded by its index.
//!
//! ```text
//! cargo run --release --manifest-path oracle/Cargo.toml --bin bake_irradiance -- assets/irradiance
//! ```

#[path = "../irradiance_room.rs"]
mod irradiance_room;

use irradiance_room::{
    BALL, Block, SUN_COLOR, SUN_DIRECTION, SUN_ILLUMINANCE, VolumeBox, blocks, volumes,
};
use render_engine::{
    glam::{UVec3, Vec3},
    irradiance_volume::{IrradianceVoxels, VoxelSide},
    ktx,
};
use std::{f32::consts::PI, path::Path, process::Command};

/// Paths per voxel side.
const PATHS: u32 = 4096;
const BOUNCES: u32 = 12;
/// The scenario's environment-map intensity (`scenarios::IBL_INTENSITY`).
const SKY_INTENSITY: f32 = 2000.0;

/// SplitMix64.
struct Random(u64);

impl Random {
    fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    }

    /// A cosine-weighted direction around `n`.
    fn cosine(&mut self, n: Vec3) -> Vec3 {
        let z = 1.0 - 2.0 * self.unit();
        let (sin, cos) = (2.0 * PI * self.unit()).sin_cos();
        let r = (1.0 - z * z).max(0.0).sqrt();
        (n + Vec3::new(r * cos, r * sin, z)).normalize_or(n)
    }
}

/// The air of the hall, the archway and the chamber: voxels centred elsewhere (in a wall, or
/// outdoors behind one) are not baked but filled from their neighbours.
const AIR: [(Vec3, Vec3); 3] = [
    (Vec3::new(-4.0, 0.0, -5.0), Vec3::new(4.0, 4.0, 5.0)),
    (Vec3::new(-1.1, 0.0, -5.3), Vec3::new(1.1, 2.4, -5.0)),
    (Vec3::new(-2.0, 0.0, -10.3), Vec3::new(2.0, 3.0, -5.3)),
];

struct Hit {
    at: Vec3,
    normal: Vec3,
    albedo: Vec3,
}

struct Rooms {
    blocks: Vec<Block>,
    to_sun: Vec3,
    /// The environment's diffuse cube: texels per side, and its six faces.
    sky: (usize, Vec<Vec3>),
}

impl Rooms {
    fn trace(&self, origin: Vec3, dir: Vec3) -> Option<Hit> {
        let mut nearest = f32::INFINITY;
        let mut hit = None;
        let inverse = dir.recip();
        for b in &self.blocks {
            let (a, c) = ((b.min - origin) * inverse, (b.max - origin) * inverse);
            let (enter, leave) = (a.min(c), a.max(c));
            let t = enter.max_element();
            if t > 0.0 && t < leave.min_element() && t < nearest {
                nearest = t;
                let mut normal = Vec3::ZERO;
                let axis = enter.max_position();
                normal[axis] = -dir[axis].signum();
                hit = Some((normal, b.albedo));
            }
        }
        let (centre, radius, albedo) = BALL;
        let to = origin - centre;
        let half_b = to.dot(dir);
        let discriminant = half_b * half_b - (to.length_squared() - radius * radius);
        if discriminant > 0.0 {
            let t = -half_b - discriminant.sqrt();
            if t > 0.0 && t < nearest {
                nearest = t;
                hit = Some(((to + dir * t) / radius, albedo));
            }
        }
        hit.map(|(normal, albedo)| Hit {
            at: origin + dir * nearest + normal * 1e-3,
            normal,
            albedo,
        })
    }

    /// The nearest texel of the environment's diffuse cube, looked up with z negated.
    fn sky(&self, d: Vec3) -> Vec3 {
        let (size, texels) = &self.sky;
        let c = Vec3::new(d.x, d.y, -d.z);
        let a = c.abs();
        let (face, s, t, m) = if a.x >= a.y && a.x >= a.z {
            (usize::from(c.x < 0.0), -c.z * c.x.signum(), -c.y, a.x)
        } else if a.y >= a.z {
            (2 + usize::from(c.y < 0.0), c.x, c.z * c.y.signum(), a.y)
        } else {
            (4 + usize::from(c.z < 0.0), c.x * c.z.signum(), -c.y, a.z)
        };
        let texel = |v: f32| (((v / m + 1.0) * 0.5 * *size as f32) as usize).min(size - 1);
        texels[(face * size + texel(t)) * size + texel(s)] * SKY_INTENSITY
    }

    /// The radiance arriving at `at` from `dir`, one path.
    fn radiance(&self, mut at: Vec3, mut dir: Vec3, random: &mut Random) -> Vec3 {
        let mut light = Vec3::ZERO;
        let mut throughput = Vec3::ONE;
        for _ in 0..BOUNCES {
            let Some(hit) = self.trace(at, dir) else {
                return light + throughput * self.sky(dir);
            };
            throughput *= hit.albedo;
            let cos = hit.normal.dot(self.to_sun);
            if cos > 0.0 && self.trace(hit.at, self.to_sun).is_none() {
                light += throughput * SUN_COLOR * (SUN_ILLUMINANCE * cos / PI);
            }
            at = hit.at;
            dir = random.cosine(hit.normal);
        }
        light
    }

    /// A voxel's six sides, in `VoxelSide::ALL` order; `None` in masonry or outdoors.
    fn bake(&self, at: Vec3, seed: u64) -> Option<[Vec3; 6]> {
        let solid = |b: &Block| at.cmpge(b.min).all() && at.cmple(b.max).all();
        let in_air = AIR
            .iter()
            .any(|(min, max)| at.cmpgt(*min).all() && at.cmplt(*max).all());
        if !in_air || self.blocks.iter().any(solid) || at.distance(BALL.0) <= BALL.1 {
            return None;
        }
        let mut random = Random(seed.wrapping_mul(0x5851_f42d_4c95_7f2d));
        Some(VoxelSide::ALL.map(|side| {
            let sum: Vec3 = (0..PATHS)
                .map(|_| {
                    let dir = random.cosine(side.direction());
                    self.radiance(at, dir, &mut random)
                })
                .sum();
            sum / PATHS as f32
        }))
    }
}

/// Bakes every voxel of a volume, in x, y, z order.
fn bake(rooms: &Rooms, v: &VolumeBox) -> IrradianceVoxels {
    let n = v.voxels;
    let index = |c: UVec3| (c.x + n.x * (c.y + n.y * c.z)) as usize;
    let cell = |i: u32| UVec3::new(i % n.x, i / n.x % n.y, i / (n.x * n.y));
    let mut baked: Vec<Option<[Vec3; 6]>> = vec![None; n.element_product() as usize];
    let threads = std::thread::available_parallelism().map_or(4, |t| t.get());
    let chunk = baked.len().div_ceil(threads);
    std::thread::scope(|scope| {
        for (k, part) in baked.chunks_mut(chunk).enumerate() {
            scope.spawn(move || {
                for (j, out) in part.iter_mut().enumerate() {
                    let i = (k * chunk + j) as u32;
                    let at = (cell(i).as_vec3() + 0.5) / n.as_vec3() * (v.max - v.min) + v.min;
                    *out = rooms.bake(at, u64::from(i) + 1);
                }
            });
        }
    });
    // Fill the rest from the voxels beside them, a layer at a time.
    while baked.contains(&None) {
        let before = baked.clone();
        assert!(before.iter().any(Option::is_some), "{} has no air", v.name);
        for (i, out) in baked.iter_mut().enumerate().filter(|(_, o)| o.is_none()) {
            let c = cell(i as u32).as_ivec3();
            let mut sum = [Vec3::ZERO; 6];
            let mut count = 0.0;
            for side in VoxelSide::ALL {
                let to = c + side.direction().as_ivec3();
                if to.min_element() < 0 || to.cmpge(n.as_ivec3()).any() {
                    continue;
                }
                if let Some(light) = before[index(to.as_uvec3())] {
                    sum.iter_mut().zip(light).for_each(|(s, l)| *s += l);
                    count += 1.0;
                }
            }
            if count > 0.0 {
                *out = Some(sum.map(|s| s / count));
            }
        }
    }
    IrradianceVoxels::from_fn(n, |c, side| {
        baked[index(c)].expect("every voxel is filled")[side as usize]
    })
}

/// Writes the voxels as a zstd-supercompressed 3D KTX2 file through `ktx create --raw`.
fn write_ktx2(voxels: &IrradianceVoxels, tmp: &Path, out: &Path) {
    let n = voxels.resolution();
    let (width, height, depth) = (n.x, 2 * n.y, 3 * n.z);
    let mut inputs = Vec::new();
    for (z, slice) in voxels
        .texels()
        .chunks_exact((width * height) as usize)
        .enumerate()
    {
        let path = tmp.join(format!("{z:03}.raw"));
        let bytes: Vec<u8> = slice.iter().flat_map(|t| t.to_le_bytes()).collect();
        std::fs::write(&path, bytes).expect("write raw slice");
        inputs.push(path);
    }
    let status = Command::new("ktx")
        .args(["create", "--raw", "--format", "E5B9G9R9_UFLOAT_PACK32"])
        .args(["--width", &width.to_string()])
        .args(["--height", &height.to_string()])
        .args(["--depth", &depth.to_string()])
        .args(["--assign-tf", "linear", "--assign-primaries", "bt709"])
        .args(["--zstd", "19"])
        .args(&inputs)
        .arg(out)
        .status()
        .expect("run `ktx create` (KTX-Software ≥ 4.3 on PATH)");
    assert!(status.success(), "ktx create failed for {}", out.display());
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [dir] = args.as_slice() else {
        eprintln!("usage: bake_irradiance <output directory>");
        std::process::exit(2);
    };
    let cube = ktx::decode(include_bytes!(
        "../../../assets/ibl/tiergarten_diffuse.ktx2"
    ))
    .expect("committed cube map");
    let unpack = |b: &[u8; 4]| {
        let v = u32::from_le_bytes(*b);
        let m = |shift: u32| ((v >> shift) & 511) as f32;
        Vec3::new(m(0), m(9), m(18)) * 2f32.powi((v >> 27) as i32 - 24)
    };
    let rooms = Rooms {
        blocks: blocks(),
        to_sun: -SUN_DIRECTION.normalize(),
        sky: (
            cube.width as usize,
            cube.levels[0].as_chunks().0.iter().map(unpack).collect(),
        ),
    };
    let tmp = std::env::temp_dir().join(format!("bake_irradiance-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).expect("temp dir");
    std::fs::create_dir_all(dir).expect("output directory");
    for v in volumes() {
        let voxels = bake(&rooms, &v);
        let out = Path::new(dir).join(format!("room_{}.ktx2", v.name));
        write_ktx2(&voxels, &tmp, &out);
        println!(
            "wrote {}: {} voxels, falloff {}",
            out.display(),
            v.voxels,
            v.falloff
        );
    }
    std::fs::remove_dir_all(&tmp).ok();
}
