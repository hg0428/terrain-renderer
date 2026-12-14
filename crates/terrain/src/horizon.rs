//! Sun horizon map: far-field sun visibility for terrain, for the sun's current direction.
//!
//! Each level is a square map in a tangent frame whose x axis points along the sun's azimuth.
//! The drawn cut is rastered into it from above (depth is height), then one GPU workgroup per
//! row finds, for each texel, the lowest height a receiver there must reach to see the sun's
//! lower and upper limb: `S(x) = max(S(x+1), h(x+1)) - texel · tan(limb)`, as a parallel suffix
//! maximum.
//! A receiver lit by the sun is one above that threshold; the disc fraction between the limbs is
//! the penumbra. Rays are straight in a Cartesian frame, so the body's curvature is already in
//! the rastered heights. Levels double in texel size; each sweep starts at its sunward edge from
//! the next coarser level, which holds the terrain beyond it.
//!
//! One level is rastered and swept per frame, coarsest first while any level is out of date
//! (new sun direction, or the camera far from its centre), then round robin so the maps follow
//! the cut. Each level keeps the frame it was swept in, so a sun change never blanks the map.
//! Where no level covers a receiver, terrain keeps the shadow cascades.
//!
//! This replaces the 16-azimuth cache plus per-pixel refinement of foundations §5: the
//! direction is the sun's own, so no refinement march is needed.

use bytemuck::{Pod, Zeroable};
use glam::{DMat3, DQuat, DVec2, DVec3, Mat4, Vec4};

/// Most levels a map can have (`HORIZON_MAX_LEVELS` in horizon.wesl).
pub const MAX_LEVELS: usize = 8;
const NO_LEVEL: u32 = u32::MAX;

/// How the far-field sun shadow is built and where it takes over from the cascades.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HorizonSettings {
    /// Levels, each twice the texel size of the one before (0 disables the map).
    pub levels: u32,
    /// Texels per side of every level.
    pub size: u32,
    /// Texel size of the finest level, metres.
    pub finest_texel_m: f64,
    /// Distance from the camera, metres, around which the map replaces cascades and contact
    /// shadow.
    pub handoff_m: f32,
    /// Half-width of that blend, metres.
    pub blend_m: f32,
    /// Occluders closer to a receiver than this many quads of its mesh patch (or texels of the
    /// level, if larger) are taken as its own facets and ignored: the smooth shading normal
    /// already darkens a surface turning from the sun.
    pub reach_quads: f32,
}

impl Default for HorizonSettings {
    fn default() -> Self {
        Self { levels: 5, size: 2048, finest_texel_m: 4.0, handoff_m: 1000.0, blend_m: 300.0, reach_quads: 0.5 }
    }
}

impl HorizonSettings {
    /// Bytes of the threshold buffer: two f32 per texel per level.
    pub fn buffer_bytes(&self) -> u64 {
        u64::from(self.levels) * u64::from(self.size) * u64::from(self.size) * 8
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub(crate) struct HorizonLevelGpu {
    rows: [[f32; 4]; 3],
    center: [f32; 2],
    texel: f32,
    valid: u32,
}

/// Same layout as `Horizon` in horizon.wesl.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub(crate) struct HorizonGpu {
    raster_clip_from_render: [[f32; 4]; 4],
    seed_rows: [[f32; 4]; 3],
    tan_lo: f32,
    tan_hi: f32,
    z_min: f32,
    z_max: f32,
    handoff_m: f32,
    blend_m: f32,
    reach_quads: f32,
    size: u32,
    level_count: u32,
    raster_level: u32,
    seed_level: u32,
    view: u32,
    levels: [HorizonLevelGpu; MAX_LEVELS],
}

const _: () = assert!(size_of::<HorizonGpu>() == 64 + 48 + 48 + MAX_LEVELS * 64);

/// The frame origin, on the reference sphere below the camera, follows the camera only this far,
/// metres; frames stay Cartesian, so a stale origin costs nothing but a tilt of "up".
const REANCHOR_M: f64 = 50_000.0;
/// Added above and below the body's relief in the raster's depth range, metres: snow depth and
/// the coarse root patches' own error are inside it.
const RANGE_MARGIN_M: f64 = 200.0;
/// A sun that has turned more than this, radians, starts a new frame.
const RESUN_RAD: f64 = 2.0e-4;

/// A tangent frame in body coordinates: origin on the reference sphere and unit axes (x toward
/// the sun's azimuth, z up).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Frame {
    origin: DVec3,
    axes: DMat3,
    sun: DVec3,
}

impl Frame {
    fn new(origin: DVec3, sun: DVec3) -> Option<Self> {
        let up = origin.normalize();
        let flat = sun - up * sun.dot(up);
        if flat.length() < 1e-6 {
            return None; // Sun overhead: no azimuth, and no terrain shadow to speak of.
        }
        let x = flat.normalize();
        let y = up.cross(x);
        Some(Self { origin, axes: DMat3::from_cols(x, y, up), sun })
    }

    /// Frame coordinates of a body point.
    fn local(&self, p: DVec3) -> DVec3 {
        self.axes.transpose() * (p - self.origin)
    }
}

#[derive(Clone, Copy, Debug)]
struct Level {
    frame: Frame,
    center: DVec2,
}

/// The shadowed light the map follows, from the camera view's cascades.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Sun {
    /// Unit direction toward it in render axes.
    pub(crate) toward: DVec3,
    /// Its angular radius in radians.
    pub(crate) angular_radius: f64,
    /// View depth where its last cascade ends: the map takes over fully by then.
    pub(crate) cascade_end_m: f32,
}

/// What the terrain feature needs to draw and sweep one level this frame.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RasterJob {
    pub(crate) clip_from_render: Mat4,
}

/// Per-feature state of the map.
pub(crate) struct Horizon {
    settings: HorizonSettings,
    radius: f64,
    z_min: f64,
    z_max: f64,
    frame: Option<Frame>,
    levels: Vec<Option<Level>>,
    next: usize,
    gpu: HorizonGpu,
}

impl Horizon {
    /// `radius` is the body's reference radius and `relief` the lowest and highest ground above
    /// it, metres. The raster's depth range covers that relief and the fall of the sphere below
    /// the frame's tangent plane out to the coarsest level's corner.
    pub(crate) fn new(settings: HorizonSettings, radius: f64, relief: (f64, f64)) -> Self {
        let levels = (settings.levels as usize).min(MAX_LEVELS);
        let half = f64::from(settings.size) * 0.5;
        let coarsest = settings.finest_texel_m * f64::from(1u32 << levels.saturating_sub(1));
        let reach = REANCHOR_M + std::f64::consts::SQRT_2 * half * coarsest;
        let fall = radius - (radius * radius - (reach * reach).min(radius * radius)).sqrt();
        Self {
            settings,
            radius,
            z_min: relief.0 - fall - RANGE_MARGIN_M,
            z_max: relief.1 + RANGE_MARGIN_M,
            frame: None,
            levels: vec![None; levels],
            next: 0,
            gpu: HorizonGpu::default(),
        }
    }

    pub(crate) fn settings(&self) -> HorizonSettings {
        self.settings
    }

    pub(crate) fn level_count(&self) -> usize {
        self.levels.len()
    }

    pub(crate) fn gpu(&self) -> &HorizonGpu {
        &self.gpu
    }

    /// The view the map was planned for, whose camera its level frames are relative to.
    pub(crate) fn view(&self) -> Option<u32> {
        (self.gpu.view != NO_LEVEL).then_some(self.gpu.view)
    }

    /// Camera distances between which the map alone shades the sun, once every level holds a
    /// sweep: from the end of the handoff to the edge the coarsest level always covers (it
    /// recentres when the camera drifts an eighth of its half extent).
    pub(crate) fn sole_range(&self) -> Option<(f32, f32)> {
        if self.gpu.view == NO_LEVEL || self.levels.iter().any(Option::is_none) {
            return None;
        }
        let coarsest = self.levels.len() - 1;
        let half = f64::from(self.settings.size) * 0.5;
        let covered = (half * 7.0 / 8.0 - 2.0) * self.texel(coarsest);
        let from = self.gpu.handoff_m + self.gpu.blend_m;
        (f64::from(from) < covered).then_some((from, covered as f32))
    }

    fn texel(&self, level: usize) -> f64 {
        self.settings.finest_texel_m * f64::from(1u32 << level)
    }

    /// Plans this frame for `view`. `camera` is its camera in body coordinates and
    /// `render_from_body` the rotation from body to render axes. Returns the level to raster and
    /// sweep, if any; without a sun every level is disabled and terrain keeps the cascades.
    pub(crate) fn plan(
        &mut self,
        view: u32,
        camera: DVec3,
        render_from_body: DQuat,
        sun: Option<Sun>,
    ) -> Option<RasterJob> {
        self.gpu.view = NO_LEVEL;
        self.gpu.level_count = self.levels.len() as u32;
        self.gpu.size = self.settings.size;
        self.gpu.handoff_m = self.settings.handoff_m;
        self.gpu.blend_m = self.settings.blend_m;
        self.gpu.reach_quads = self.settings.reach_quads;
        self.gpu.z_min = self.z_min as f32;
        self.gpu.z_max = self.z_max as f32;
        self.gpu.raster_level = NO_LEVEL;
        self.gpu.seed_level = NO_LEVEL;
        let sun = sun?;
        let (toward, radius) = (sun.toward, sun.angular_radius);
        // Finish the handoff where the cascades end. Radial distance is at least view depth,
        // so a point at that radius is still inside them.
        let blend = self.settings.blend_m.min(sun.cascade_end_m * 0.5);
        self.gpu.blend_m = blend;
        self.gpu.handoff_m = self.settings.handoff_m.min(sun.cascade_end_m - blend);
        if self.levels.is_empty() {
            return None;
        }
        let body_from_render = render_from_body.conjugate();
        let sun_body = (body_from_render * toward).normalize();
        let ground = camera.normalize() * self.radius;
        let stale = self.frame.is_none_or(|f| {
            f.origin.distance(ground) > REANCHOR_M || f.sun.angle_between(sun_body) > RESUN_RAD
        });
        if stale {
            self.frame = Some(Frame::new(ground, sun_body)?);
        }
        let frame = self.frame?;
        let camera_xy = frame.local(camera).truncate();
        let half = f64::from(self.settings.size) * 0.5;

        // Coarsest out-of-date level first; otherwise round robin.
        let out_of_date = (0..self.levels.len()).rev().find(|&l| match self.levels[l] {
            None => true,
            Some(level) => level.frame != frame || (level.center - camera_xy).abs().max_element() > half * self.texel(l) / 8.0,
        });
        let raster = out_of_date.unwrap_or_else(|| {
            let l = self.next % self.levels.len();
            self.next = self.next.wrapping_add(1);
            l
        });
        let texel = self.texel(raster);
        let center = (camera_xy / texel).round() * texel;
        self.levels[raster] = Some(Level { frame, center });

        let render_from_body = DMat3::from_quat(render_from_body);
        let rows_of = |f: &Frame| -> [[f64; 4]; 3] {
            let offset = f.local(camera);
            std::array::from_fn(|i| {
                let axis = render_from_body * f.axes.col(i);
                [axis.x, axis.y, axis.z, offset[i]]
            })
        };
        for (l, level) in self.levels.iter().enumerate() {
            self.gpu.levels[l] = match level {
                Some(level) => HorizonLevelGpu {
                    rows: rows_of(&level.frame).map(|r| r.map(|v| v as f32)),
                    center: [level.center.x as f32, level.center.y as f32],
                    texel: self.texel(l) as f32,
                    valid: 1,
                },
                None => HorizonLevelGpu::default(),
            };
        }

        // Raster clip: x and y across the level, depth from frame height.
        let rows = rows_of(&frame);
        let extent = half * texel;
        let row = |i: usize, scale: f64, shift: f64| {
            Vec4::new(
                (rows[i][0] * scale) as f32,
                (rows[i][1] * scale) as f32,
                (rows[i][2] * scale) as f32,
                ((rows[i][3] - shift) * scale) as f32,
            )
        };
        let depth = 1.0 / (self.z_max - self.z_min);
        let clip = Mat4::from_cols(
            row(0, 1.0 / extent, center.x),
            row(1, 1.0 / extent, center.y),
            row(2, depth, self.z_min),
            Vec4::new(0.0, 0.0, 0.0, 1.0),
        )
        .transpose();
        self.gpu.raster_clip_from_render = clip.to_cols_array_2d();
        self.gpu.raster_level = raster as u32;

        // The seed: the next coarser level, as a map from this frame to its frame.
        if let Some(coarse) = self.levels.get(raster + 1).copied().flatten() {
            let m = coarse.frame.axes.transpose() * frame.axes;
            let o = coarse.frame.local(frame.origin);
            self.gpu.seed_rows = std::array::from_fn(|i| {
                let r = m.row(i);
                [r.x as f32, r.y as f32, r.z as f32, o[i] as f32]
            });
            self.gpu.seed_level = raster as u32 + 1;
        }

        let up = frame.axes.col(2);
        let elevation = sun_body.dot(up).clamp(-1.0, 1.0).asin();
        let limb = |e: f64| e.clamp(-1.5, 1.5).tan() as f32;
        self.gpu.tan_lo = limb(elevation - radius);
        self.gpu.tan_hi = limb(elevation + radius);
        self.gpu.view = view;
        Some(RasterJob { clip_from_render: clip })
    }
}
