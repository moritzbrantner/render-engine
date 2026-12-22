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

    /// The bytes of one `width` × `height` level.
    fn level_bytes(self, width: u32, height: u32) -> usize {
        match self {
            Self::Rgba8 => width as usize * height as usize * 4,
            Self::Bc7 => width.div_ceil(4) as usize * height.div_ceil(4) as usize * 16,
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

/// A KTX2 map transcoded for the GPU: what [`transcode`] makes, in a worker or anywhere else, and
/// [`Files::decoded`](crate::Files::decoded) hands the [`Loader`](crate::Loader). The same for
/// colour and data.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Decoded {
    width: u32,
    height: u32,
    encoding: Encoding,
    levels: Vec<Vec<u8>>,
}

impl Decoded {
    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn encoding(&self) -> Encoding {
        self.encoding
    }

    /// Its levels in one buffer, level 0 first: what a worker posts, with the size.
    pub fn to_bytes(&self) -> Vec<u8> {
        self.levels.concat()
    }

    /// The map [`Self::to_bytes`] gave the bytes of. An error when they are not whole levels of
    /// a `width` × `height` map in `encoding`.
    pub fn from_bytes(
        width: u32,
        height: u32,
        encoding: Encoding,
        bytes: &[u8],
    ) -> Result<Self, String> {
        let (mut rest, mut levels) = (bytes, Vec::new());
        if width > 0 && height > 0 {
            for level in 0..=width.max(height).ilog2() {
                let size = encoding.level_bytes((width >> level).max(1), (height >> level).max(1));
                let Some((this, after)) = rest.split_at_checked(size) else {
                    break;
                };
                levels.push(this.to_vec());
                rest = after;
            }
        }
        if levels.is_empty() || !rest.is_empty() {
            return Err(format!(
                "{} bytes are not the levels of a {width}×{height} {} map",
                bytes.len(),
                encoding.name()
            ));
        }
        Ok(Self {
            width,
            height,
            encoding,
            levels,
        })
    }

    pub(crate) fn texture(self, srgb: bool, sampler: Sampler) -> TextureData {
        TextureData {
            width: self.width,
            height: self.height,
            format: self.encoding.format(srgb),
            levels: self.levels,
            sampler,
        }
    }
}

/// A KTX2 (Basis Universal) file with its own mip chain, transcoded to `encoding`: the slow part
/// of [`decode`], and all a worker needs to run. PNGs are not taken: their mips depend on the
/// colour space.
pub fn transcode(bytes: &[u8], encoding: Encoding) -> Result<Decoded, String> {
    let t =
        basisu::Transcoder::new(bytes).map_err(|e| format!("not a Basis Universal KTX2: {e:?}"))?;
    let (width, height) = t.base_dimensions();
    let levels = (0..t.level_count())
        .map(|l| {
            t.transcode(l, encoding.target(), basisu::DecodeFlags::NONE)
                .map_err(|e| format!("level {l} does not transcode: {e:?}"))
        })
        .collect::<Result<_, _>>()?;
    Ok(Decoded {
        width,
        height,
        encoding,
        levels,
    })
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
        return Ok(transcode(bytes, encoding)?.texture(srgb, sampler));
    }
    let image = image::load_from_memory_with_format(bytes, image::ImageFormat::Png)
        .map_err(|e| format!("neither KTX2 nor PNG: {e}"))?
        .to_rgba8();
    let (width, height) = image.dimensions();
    Ok(TextureData {
        width,
        height,
        format: Encoding::Rgba8.format(srgb),
        levels: box_mips(image.into_raw(), width, height, srgb),
        sampler,
    })
}

static SRGB_TO_LINEAR: std::sync::LazyLock<[f32; 256]> = std::sync::LazyLock::new(|| {
    std::array::from_fn(|c| {
        #[cfg(test)]
        mip_work::TRANSFER_ENTRIES.set(mip_work::TRANSFER_ENTRIES.get() + 1);
        let c = c as f32 / 255.0;
        if c <= 0.040_45 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    })
});

/// A full mip chain of RGBA8 `rgba` (`width` × `height`), each level the 2 × 2 box average of
/// the one before, level 0 first. `srgb` colour is averaged as light (decoded, averaged, encoded
/// again), as the sampler filters it: the mean of the encoded values would darken every level a
/// little more. Alpha and data average as they are.
pub fn box_mips(rgba: Vec<u8>, width: u32, height: u32, srgb: bool) -> Vec<Vec<u8>> {
    let decode =
        (srgb && (width > 1 || height > 1)).then(|| std::sync::LazyLock::force(&SRGB_TO_LINEAR));
    let encode = |light: f32| {
        let c = if light <= 0.003_130_8 {
            light * 12.92
        } else {
            1.055 * light.powf(1.0 / 2.4) - 0.055
        };
        (c * 255.0).round() as u8
    };
    let mut levels = vec![rgba];
    let (mut w, mut h) = (width as usize, height as usize);
    while w > 1 || h > 1 {
        let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
        let prev = levels.last().expect("level 0");
        let mut next = vec![0u8; nw * nh * 4];
        for y in 0..nh {
            for x in 0..nw {
                #[cfg(test)]
                mip_work::FILTERED_TEXELS.set(mip_work::FILTERED_TEXELS.get() + 1);
                let texels = [(0, 0), (1, 0), (0, 1), (1, 1)].map(|(dx, dy)| {
                    let sx = (x * 2 + dx).min(w - 1);
                    let sy = (y * 2 + dy).min(h - 1);
                    (sy * w + sx) * 4
                });
                for c in 0..4 {
                    let values = texels.map(|t| prev[t + c]);
                    next[(y * nw + x) * 4 + c] = if let Some(table) = decode
                        && c < 3
                    {
                        encode(values.iter().map(|&v| table[usize::from(v)]).sum::<f32>() / 4.0)
                    } else {
                        ((values.iter().map(|&v| u32::from(v)).sum::<u32>() + 2) / 4) as u8
                    };
                }
            }
        }
        levels.push(next);
        (w, h) = (nw, nh);
    }
    levels
}

#[cfg(test)]
mod tests {
    use super::*;

    // Generated from the fixture kit's 2×2 white.png with toktx --t2 --genmipmap --encode uastc.
    #[test]
    fn basis_maps_keep_their_mips_in_each_encoding() {
        let bytes = include_bytes!("../tests/fixtures/white.ktx2");
        for encoding in Encoding::ALL {
            for srgb in [false, true] {
                let texture = decode(bytes, srgb, Sampler::default(), encoding).unwrap();
                assert_eq!((texture.width, texture.height), (2, 2));
                assert_eq!(texture.format, encoding.format(srgb));
                let sizes: Vec<_> = texture.levels.iter().map(Vec::len).collect();
                match encoding {
                    Encoding::Rgba8 => {
                        assert_eq!(sizes, [16, 4]);
                        assert!(texture.levels.iter().flatten().all(|&b| b == 255));
                    }
                    // Both levels fit in one 4×4 block.
                    Encoding::Bc7 => assert_eq!(sizes, [16, 16]),
                }
            }
        }
        assert!(decode(&bytes[..16], false, Sampler::default(), Encoding::Bc7).is_err());
    }

    #[test]
    fn transcoded_maps_cross_as_one_buffer() {
        let bytes = include_bytes!("../tests/fixtures/white.ktx2");
        for encoding in Encoding::ALL {
            let map = transcode(bytes, encoding).unwrap();
            let sent = map.to_bytes();
            let back = Decoded::from_bytes(map.width(), map.height(), encoding, &sent);
            assert_eq!(back.as_ref(), Ok(&map));
            assert!(Decoded::from_bytes(2, 2, encoding, &sent[1..]).is_err());
            assert!(Decoded::from_bytes(2, 2, encoding, &[&sent[..], &[0; 16]].concat()).is_err());
        }
        // Not square, not a multiple of the block, and without its last mips.
        let sizes = |encoding, bytes: usize| {
            Decoded::from_bytes(10, 3, encoding, &vec![0; bytes])
                .map(|d| d.levels.iter().map(Vec::len).collect::<Vec<_>>())
        };
        assert_eq!(
            sizes(Encoding::Bc7, 48 + 32 + 16 + 16).unwrap(),
            [48, 32, 16, 16]
        );
        assert_eq!(sizes(Encoding::Rgba8, 120 + 20).unwrap(), [120, 20]);
        assert!(sizes(Encoding::Rgba8, 0).is_err());
        assert!(Decoded::from_bytes(0, 4, Encoding::Rgba8, &[]).is_err());
        assert!(transcode(b"\x89PNG", Encoding::Rgba8).is_err());
    }

    /// Colour mips hold the mean light of the texels they cover; alpha and data their mean
    /// value; a flat colour stays the colour it is at every level.
    #[test]
    fn colour_mips_average_light_and_data_mips_values() {
        // Black and white texels, alpha 0 and 255.
        let checker = [[0, 0, 0, 0], [255, 255, 255, 255]].concat().repeat(2);
        let colour = box_mips(checker.clone(), 2, 2, true);
        assert_eq!(colour[1], [188, 188, 188, 128]);
        let data = box_mips(checker, 2, 2, false);
        assert_eq!(data[1], [128, 128, 128, 128]);

        for v in 0..=255u8 {
            let flat = [v, v, v, v].repeat(4 * 2);
            let levels = box_mips(flat, 4, 2, true);
            assert_eq!(levels.len(), 3);
            assert_eq!(levels[1], [v, v, v, v].repeat(2));
            assert_eq!(levels[2], [v, v, v, v]);
        }
    }
}

#[cfg(test)]
#[path = "texture_mip_work.rs"]
mod mip_work;
