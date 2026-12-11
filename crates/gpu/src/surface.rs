//! Window surfaces.

use raw_window_handle::{HasDisplayHandle, HasWindowHandle};

use crate::device::Device;
use crate::error::{Error, Result};
use crate::format::Format;
use crate::resource::{Texture, TextureView};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PresentMode {
    Vsync,
    NoVsync,
}

#[derive(Clone, Copy, Debug)]
pub struct SurfaceOptions {
    pub present_mode: PresentMode,
    /// Allow copying presented frames back (screenshots, smoke tests), if the surface supports it.
    pub readable: bool,
}

impl Default for SurfaceOptions {
    fn default() -> Self {
        Self { present_mode: PresentMode::Vsync, readable: false }
    }
}

pub struct Surface {
    raw: wgpu::Surface<'static>,
    device: Device,
    config: wgpu::SurfaceConfiguration,
    format: Format,
    readable: bool,
}

/// One acquired frame. Render to `view()`, then hand it to `Device::present`.
pub struct SurfaceFrame {
    raw: wgpu::SurfaceTexture,
    texture: Texture,
}

impl SurfaceFrame {
    pub fn view(&self) -> &TextureView {
        self.texture.view()
    }
    /// The frame as a texture (for copies when the surface is readable).
    pub fn texture(&self) -> &Texture {
        &self.texture
    }
}

impl Device {
    /// Creates a surface for a window and configures it. On macOS call this from the main thread.
    pub fn create_surface<W>(&self, window: W, width: u32, height: u32, options: SurfaceOptions) -> Result<Surface>
    where
        W: HasWindowHandle + HasDisplayHandle + Send + Sync + 'static,
    {
        let raw = self.shared.instance.create_surface(window).map_err(|e| Error::Surface(e.to_string()))?;
        let caps = raw.get_capabilities(&self.shared.adapter);
        let format = [Format::Bgra8UnormSrgb, Format::Rgba8UnormSrgb]
            .into_iter()
            .find(|f| caps.formats.contains(&f.to_wgpu()))
            .or_else(|| caps.formats.iter().find_map(|f| Format::from_wgpu(*f)))
            .ok_or_else(|| Error::Surface(format!("no supported surface format among {:?}", caps.formats)))?;
        let mut config = raw
            .get_default_config(&self.shared.adapter, width.max(1), height.max(1))
            .ok_or_else(|| Error::Surface("surface not supported by this adapter".into()))?;
        config.format = format.to_wgpu();
        let readable = options.readable && caps.usages.contains(wgpu::TextureUsages::COPY_SRC);
        if readable {
            config.usage |= wgpu::TextureUsages::COPY_SRC;
        }
        config.present_mode = match options.present_mode {
            PresentMode::Vsync => wgpu::PresentMode::AutoVsync,
            PresentMode::NoVsync => wgpu::PresentMode::AutoNoVsync,
        };
        raw.configure(self.raw(), &config);
        Ok(Surface { raw, device: self.clone(), config, format, readable })
    }

    pub fn present(&self, frame: SurfaceFrame) {
        drop(frame.texture);
        self.queue().present(frame.raw);
    }
}

impl Surface {
    pub fn format(&self) -> Format {
        self.format
    }

    pub fn size(&self) -> (u32, u32) {
        (self.config.width, self.config.height)
    }

    /// Whether frames can be copied back (`SurfaceOptions::readable` and surface support).
    pub fn readable(&self) -> bool {
        self.readable
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        self.config.width = width.max(1);
        self.config.height = height.max(1);
        self.raw.configure(self.device.raw(), &self.config);
    }

    /// The next frame, or `None` when there is nothing to draw into right now (occluded, timed
    /// out, or the surface was outdated and has been reconfigured: try again next frame).
    pub fn acquire(&mut self) -> Result<Option<SurfaceFrame>> {
        match self.raw.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t) | wgpu::CurrentSurfaceTexture::Suboptimal(t) => {
                let texture = Texture::wrap(t.texture.clone(), self.format);
                Ok(Some(SurfaceFrame { raw: t, texture }))
            }
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.raw.configure(self.device.raw(), &self.config);
                Ok(None)
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => Ok(None),
            wgpu::CurrentSurfaceTexture::Validation => Err(Error::Surface("validation error acquiring a frame".into())),
        }
    }
}
