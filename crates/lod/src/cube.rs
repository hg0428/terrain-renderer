use glam::DVec3;

/// Faces of the tangent-warped cube sphere. The order matches the planet mesh.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum CubeFace {
    /// Positive X.
    PosX,
    /// Negative X.
    NegX,
    /// Positive Y.
    PosY,
    /// Negative Y.
    NegY,
    /// Positive Z.
    PosZ,
    /// Negative Z.
    NegZ,
}

impl CubeFace {
    /// All six root faces in stable order.
    pub const ALL: [Self; 6] = [
        Self::PosX,
        Self::NegX,
        Self::PosY,
        Self::NegY,
        Self::PosZ,
        Self::NegZ,
    ];

    fn basis(self) -> (DVec3, DVec3, DVec3) {
        use DVec3 as V;
        match self {
            Self::PosX => (V::X, V::Y, V::Z),
            Self::NegX => (V::NEG_X, V::Z, V::Y),
            Self::PosY => (V::Y, V::Z, V::X),
            Self::NegY => (V::NEG_Y, V::X, V::Z),
            Self::PosZ => (V::Z, V::X, V::Y),
            Self::NegZ => (V::NEG_Z, V::Y, V::X),
        }
    }

    fn across(self, edge: Edge) -> (Self, Edge) {
        let (normal, u, v) = self.basis();
        let outward = edge.outward(u, v);
        for face in Self::ALL {
            let (adjacent, adjacent_u, adjacent_v) = face.basis();
            if adjacent == outward {
                let edge = Edge::ALL
                    .into_iter()
                    .find(|e| e.outward(adjacent_u, adjacent_v) == normal)
                    .expect("the old normal is tangent to the adjacent face");
                return (face, edge);
            }
        }
        unreachable!("every tangent axis is a cube face normal")
    }

    /// Unit direction from face coordinates in `[-1, 1]`. The warp reduces cell-area variation
    /// and maps both endpoints exactly, so two faces can generate a shared vertex independently.
    pub fn direction(self, u: f64, v: f64) -> DVec3 {
        fn warp(value: f64) -> f64 {
            if value <= -1.0 {
                -1.0
            } else if value >= 1.0 {
                1.0
            } else {
                (value * std::f64::consts::FRAC_PI_4).tan()
            }
        }

        let (normal, axis_u, axis_v) = self.basis();
        (normal + axis_u * warp(u) + axis_v * warp(v)).normalize()
    }
}

/// Edge of a tile or face, in its local grid axes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Edge {
    /// Lower U, grid coordinate X = 0.
    MinU,
    /// Higher U.
    MaxU,
    /// Lower V, grid coordinate Y = 0.
    MinV,
    /// Higher V.
    MaxV,
}

impl Edge {
    /// All four edges.
    pub const ALL: [Self; 4] = [Self::MinU, Self::MaxU, Self::MinV, Self::MaxV];

    fn outward(self, u: DVec3, v: DVec3) -> DVec3 {
        match self {
            Self::MinU => -u,
            Self::MaxU => u,
            Self::MinV => -v,
            Self::MaxV => v,
        }
    }
}

/// One quadtree tile. X and Y increase along the positive grid axes of the face.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TileKey {
    face: CubeFace,
    level: u8,
    x: u32,
    y: u32,
}

impl TileKey {
    /// Maximum address depth. A face has `2^level` tiles along each edge.
    pub const MAX_LEVEL: u8 = 30;

    /// Returns `None` for an address outside its face or level.
    pub fn new(face: CubeFace, level: u8, x: u32, y: u32) -> Option<Self> {
        if level > Self::MAX_LEVEL || x >= (1 << level) || y >= (1 << level) {
            return None;
        }
        Some(Self { face, level, x, y })
    }

    /// The coarsest tile of a face.
    pub const fn root(face: CubeFace) -> Self {
        Self {
            face,
            level: 0,
            x: 0,
            y: 0,
        }
    }

    /// Which cube face this tile covers.
    pub const fn face(self) -> CubeFace {
        self.face
    }

    /// The subdivision depth.
    pub const fn level(self) -> u8 {
        self.level
    }

    /// Coordinates in the grid at this level.
    pub const fn xy(self) -> (u32, u32) {
        (self.x, self.y)
    }

    /// The covering tile one level coarser, if this is not a root.
    pub fn parent(self) -> Option<Self> {
        Some(Self {
            level: self.level.checked_sub(1)?,
            x: self.x / 2,
            y: self.y / 2,
            ..self
        })
    }

    /// The four quadrants, low row first. `None` at maximum depth.
    pub fn children(self) -> Option<[Self; 4]> {
        if self.level == Self::MAX_LEVEL {
            return None;
        }
        Some([(0, 0), (1, 0), (0, 1), (1, 1)].map(|(x, y)| Self {
            level: self.level + 1,
            x: self.x * 2 + x,
            y: self.y * 2 + y,
            ..self
        }))
    }

    /// Same-level neighbor and the edge it shares with this tile. Samples along either edge
    /// are in the same order, including at a cube face boundary.
    pub fn neighbor(self, edge: Edge) -> (Self, Edge) {
        let last = (1 << self.level) - 1;
        match edge {
            Edge::MinU if self.x > 0 => {
                return (
                    Self {
                        x: self.x - 1,
                        ..self
                    },
                    Edge::MaxU,
                );
            }
            Edge::MaxU if self.x < last => {
                return (
                    Self {
                        x: self.x + 1,
                        ..self
                    },
                    Edge::MinU,
                );
            }
            Edge::MinV if self.y > 0 => {
                return (
                    Self {
                        y: self.y - 1,
                        ..self
                    },
                    Edge::MaxV,
                );
            }
            Edge::MaxV if self.y < last => {
                return (
                    Self {
                        y: self.y + 1,
                        ..self
                    },
                    Edge::MinV,
                );
            }
            _ => {}
        }
        let (face, shared) = self.face.across(edge);
        let along = match edge {
            Edge::MinU | Edge::MaxU => self.y,
            Edge::MinV | Edge::MaxV => self.x,
        };
        let (x, y) = match shared {
            Edge::MinU => (0, along),
            Edge::MaxU => (last, along),
            Edge::MinV => (along, 0),
            Edge::MaxV => (along, last),
        };
        (Self { face, x, y, ..self }, shared)
    }

    /// A vertex direction in a regular `quads × quads` patch (including both edges).
    /// Child and parent samples on the same grid point are bit-identical. An invalid sample
    /// index or a grid too fine to address with exact `f64` integers returns `None`.
    pub fn sample(self, x: u32, y: u32, quads: u32) -> Option<DVec3> {
        let resolution = u64::from(quads) << self.level;
        if quads == 0 || x > quads || y > quads || resolution > 1 << 53 {
            return None;
        }
        let param = |tile: u32, i: u32| {
            let global = u64::from(tile) * u64::from(quads) + u64::from(i);
            -1.0 + 2.0 * global as f64 / resolution as f64
        };
        Some(self.face.direction(param(self.x, x), param(self.y, y)))
    }
}
