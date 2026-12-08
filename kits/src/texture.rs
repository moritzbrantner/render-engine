//! Kit textures: KTX2 (Basis Universal: ETC1S or UASTC) transcoded with the mip chain the kit
//! ships, PNG decoded and box-filtered into one.

use render_engine::{
    material::{Sampler, TextureData},
    wgpu,
};

/// What KTX2 (Basis Universal) maps are transcoded to before upload. PNGs are always RGBA8.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Encoding {
    /// Uncompressed, 4 bytes a texel: what every device samples.
    #[default]
    Rgba8,
    /// BC7, 1 byte a texel; needs `wgpu::Features::TEXTURE_COMPRESSION_BC` (desktop GPUs).
    Bc7,
}

impl Encoding {
    pub const ALL: [Self; 2] = [Self::Rgba8, Self::Bc7];

    pub fn name(self) -> &'static str {
        match self {
            Self::Rgba8 => "rgba8",
            Self::Bc7 => "bc7",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|e| e.name() == name)
    }

    /// Whether a device with `features` can sample it.
    pub fn supported(self, features: wgpu::Features) -> bool {
        match self {
            Self::Rgba8 => true,
            Self::Bc7 => features.contains(wgpu::Features::TEXTURE_COMPRESSION_BC),
        }
    }

    /// The texture format for colour (`srgb`) or data.
    pub fn format(self, srgb: bool) -> wgpu::TextureFormat {
        match (self, srgb) {
            (Self::Rgba8, true) => wgpu::TextureFormat::Rgba8UnormSrgb,
            (Self::Rgba8, false) => wgpu::TextureFormat::Rgba8Unorm,
            (Self::Bc7, true) => wgpu::TextureFormat::Bc7RgbaUnormSrgb,
            (Self::Bc7, false) => wgpu::TextureFormat::Bc7RgbaUnorm,
        }
    }

    fn target(self) -> basisu::TargetFormat {
        match self {
            Self::Rgba8 => basisu::TargetFormat::Rgba32,
            Self::Bc7 => basisu::TargetFormat::Bc7Rgba,
        }
    }
}

/// The KTX2 file signature.
const KTX2: &[u8] = b"\xABKTX 20\xBB\r\n\x1A\n";

/// Whether `bytes` are a KTX2 file.
pub fn is_ktx2(bytes: &[u8]) -> bool {
    bytes.starts_with(KTX2)
}

/// A kit texture: a KTX2 (Basis Universal) file with its own mip chain transcoded to
/// `encoding`, or a PNG (RGBA8, mipmapped by [`box_mips`]). `srgb` for colour (base colour,
/// emissive), not for data (normal, metallic-roughness, occlusion, masks), as glTF prescribes.
pub fn decode(
    bytes: &[u8],
    srgb: bool,
    sampler: Sampler,
    encoding: Encoding,
) -> Result<TextureData, String> {
    if is_ktx2(bytes) {
        let t = basisu::Transcoder::new(bytes)
            .map_err(|e| format!("not a Basis Universal KTX2: {e:?}"))?;
        let (width, height) = t.base_dimensions();
        let levels = (0..t.level_count())
            .map(|l| {
                t.transcode(l, encoding.target(), basisu::DecodeFlags::NONE)
                    .map_err(|e| format!("level {l} does not transcode: {e:?}"))
            })
            .collect::<Result<_, _>>()?;
        return Ok(TextureData {
            width,
            height,
            format: encoding.format(srgb),
            levels,
            sampler,
        });
    }
    let image = image::load_from_memory_with_format(bytes, image::ImageFormat::Png)
        .map_err(|e| format!("neither KTX2 nor PNG: {e}"))?
        .to_rgba8();
    let (width, height) = image.dimensions();
    Ok(TextureData {
        width,
        height,
        format: Encoding::Rgba8.format(srgb),
        levels: box_mips(image.into_raw(), width, height),
        sampler,
    })
}

/// A full mip chain of RGBA8 `rgba` (`width` × `height`), each level the 2 × 2 box average of
/// the one before, level 0 first.
pub fn box_mips(rgba: Vec<u8>, width: u32, height: u32) -> Vec<Vec<u8>> {
    let mut levels = vec![rgba];
    let (mut w, mut h) = (width as usize, height as usize);
    while w > 1 || h > 1 {
        let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
        let prev = levels.last().expect("level 0");
        let mut next = vec![0u8; nw * nh * 4];
        for y in 0..nh {
            for x in 0..nw {
                for c in 0..4 {
                    let mut sum = 0u32;
                    for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                        let sx = (x * 2 + dx).min(w - 1);
                        let sy = (y * 2 + dy).min(h - 1);
                        sum += u32::from(prev[(sy * w + sx) * 4 + c]);
                    }
                    next[(y * nw + x) * 4 + c] = ((sum + 2) / 4) as u8;
                }
            }
        }
        levels.push(next);
        (w, h) = (nw, nh);
    }
    levels
}
