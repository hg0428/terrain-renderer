/// Texture formats we use. Added as the first caller needs them (decision 0002, rule 4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Format {
    /// One 8-bit channel, normalized to 0..=1.
    R8Unorm,
    /// Two 8-bit channels, normalized to 0..=1.
    Rg8Unorm,
    /// Four 8-bit channels, normalized to 0..=1, stored linear.
    Rgba8Unorm,
    /// Four 8-bit channels; RGB is sRGB-encoded (converted to and from linear by the GPU).
    Rgba8UnormSrgb,
    /// `Rgba8Unorm` with blue and red swapped in memory (a common swapchain format).
    Bgra8Unorm,
    /// `Rgba8UnormSrgb` with blue and red swapped in memory (the preferred surface format).
    Bgra8UnormSrgb,
    /// 10 bits each for RGB and 2 for alpha, normalized; 4 bytes per texel.
    Rgb10a2Unorm,
    /// Packed unsigned floats (11, 11 and 10 bits), no alpha; 4 bytes per texel, HDR colour.
    Rg11b10Ufloat,
    /// One 16-bit float channel.
    R16Float,
    /// Two 16-bit float channels.
    Rg16Float,
    /// Four 16-bit float channels (HDR colour).
    Rgba16Float,
    /// One 32-bit float channel. Not filterable without `Features::FLOAT32_FILTERABLE`.
    R32Float,
    /// Two 32-bit float channels. Not filterable without `Features::FLOAT32_FILTERABLE`.
    Rg32Float,
    /// Four 32-bit float channels. Not filterable without `Features::FLOAT32_FILTERABLE`.
    Rgba32Float,
    /// One 32-bit unsigned integer channel, read as `u32` in WGSL.
    R32Uint,
    /// Two 32-bit unsigned integer channels, read as `u32` in WGSL.
    Rg32Uint,
    /// Four 32-bit unsigned integer channels, read as `u32` in WGSL.
    Rgba32Uint,
    /// 32-bit float depth, no stencil (`texture_depth_*` in WGSL).
    Depth32Float,
}

/// What a shader gets when it reads a texture of this format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SampleKind {
    /// `texture_*<f32>` in WGSL.
    Float {
        /// Whether a filtering (linear) sampler may be used with it.
        filterable: bool,
    },
    /// `texture_*<u32>` in WGSL; read with `textureLoad`, no sampler.
    Uint,
    /// `texture_*<i32>` in WGSL; read with `textureLoad`, no sampler. No `Format` has it yet.
    Sint,
    /// `texture_depth_*` in WGSL.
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

    /// Whether reads and writes convert between sRGB and linear (the `*Srgb` formats).
    pub fn is_srgb(self) -> bool {
        matches!(self, Format::Rgba8UnormSrgb | Format::Bgra8UnormSrgb)
    }

    /// Whether this is a depth format (usable as a `DepthAttachment`).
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
