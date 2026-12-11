/// Texture formats we use. Added as the first caller needs them (decision 0002, rule 4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Format {
    R8Unorm,
    Rg8Unorm,
    Rgba8Unorm,
    Rgba8UnormSrgb,
    Bgra8Unorm,
    Bgra8UnormSrgb,
    Rgb10a2Unorm,
    Rg11b10Ufloat,
    R16Float,
    Rg16Float,
    Rgba16Float,
    R32Float,
    Rg32Float,
    Rgba32Float,
    R32Uint,
    Rg32Uint,
    Rgba32Uint,
    Depth32Float,
}

/// What a shader gets when it reads a texture of this format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SampleKind {
    Float { filterable: bool },
    Uint,
    Sint,
    Depth,
}

impl Format {
    pub(crate) const ALL: [Format; 18] = [
        Format::R8Unorm,
        Format::Rg8Unorm,
        Format::Rgba8Unorm,
        Format::Rgba8UnormSrgb,
        Format::Bgra8Unorm,
        Format::Bgra8UnormSrgb,
        Format::Rgb10a2Unorm,
        Format::Rg11b10Ufloat,
        Format::R16Float,
        Format::Rg16Float,
        Format::Rgba16Float,
        Format::R32Float,
        Format::Rg32Float,
        Format::Rgba32Float,
        Format::R32Uint,
        Format::Rg32Uint,
        Format::Rgba32Uint,
        Format::Depth32Float,
    ];

    pub(crate) fn to_wgpu(self) -> wgpu::TextureFormat {
        use wgpu::TextureFormat as W;
        match self {
            Format::R8Unorm => W::R8Unorm,
            Format::Rg8Unorm => W::Rg8Unorm,
            Format::Rgba8Unorm => W::Rgba8Unorm,
            Format::Rgba8UnormSrgb => W::Rgba8UnormSrgb,
            Format::Bgra8Unorm => W::Bgra8Unorm,
            Format::Bgra8UnormSrgb => W::Bgra8UnormSrgb,
            Format::Rgb10a2Unorm => W::Rgb10a2Unorm,
            Format::Rg11b10Ufloat => W::Rg11b10Ufloat,
            Format::R16Float => W::R16Float,
            Format::Rg16Float => W::Rg16Float,
            Format::Rgba16Float => W::Rgba16Float,
            Format::R32Float => W::R32Float,
            Format::Rg32Float => W::Rg32Float,
            Format::Rgba32Float => W::Rgba32Float,
            Format::R32Uint => W::R32Uint,
            Format::Rg32Uint => W::Rg32Uint,
            Format::Rgba32Uint => W::Rgba32Uint,
            Format::Depth32Float => W::Depth32Float,
        }
    }

    pub(crate) fn from_wgpu(f: wgpu::TextureFormat) -> Option<Format> {
        Format::ALL.into_iter().find(|ours| ours.to_wgpu() == f)
    }

    /// Bytes per texel (all our formats are uncompressed so far).
    pub fn bytes_per_texel(self) -> u32 {
        self.to_wgpu().block_copy_size(None).expect("our formats have one aspect")
    }

    pub fn is_srgb(self) -> bool {
        matches!(self, Format::Rgba8UnormSrgb | Format::Bgra8UnormSrgb)
    }

    pub fn is_depth(self) -> bool {
        matches!(self, Format::Depth32Float)
    }

    /// The sample kind without optional features (32-bit floats are not filterable unless the
    /// device has `FLOAT32_FILTERABLE`, which the binding layout decides separately).
    pub fn sample_kind(self) -> SampleKind {
        match self {
            Format::R32Float | Format::Rg32Float | Format::Rgba32Float => SampleKind::Float { filterable: false },
            Format::R32Uint | Format::Rg32Uint | Format::Rgba32Uint => SampleKind::Uint,
            Format::Depth32Float => SampleKind::Depth,
            _ => SampleKind::Float { filterable: true },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_format_round_trips_through_wgpu() {
        for f in Format::ALL {
            assert_eq!(Format::from_wgpu(f.to_wgpu()), Some(f));
            assert!(f.bytes_per_texel() > 0);
        }
    }
}
