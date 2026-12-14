//! Exact and accelerated tracing against a single-valued bilinear heightfield.
//!
//! Coordinates are local metres. The grid covers `[0, cells * spacing]` in x and y. Heights
//! are stored at the `cells + 1` vertices on each edge and the surface inside a cell is the
//! bilinear interpolation of its four corners. The reference traversal visits every horizontal
//! cell the ray crosses and solves that bilinear surface analytically. The accelerated traversal
//! skips cell blocks only when the ray's z interval is entirely above the block's maximum height,
//! so a skipped block cannot contain an intersection.

use glam::DVec3;

/// One closest hit in the heightfield.
#[derive(Clone, Copy, Debug)]
pub struct Hit {
    /// Horizontal distance along the ray projection, in metres.
    pub horizontal: f64,
    /// Unnormalised ray parameter distance in 3D metres for a unit direction.
    pub distance: f64,
    /// Hit position in grid coordinates.
    pub position: DVec3,
    /// Horizontal leaf cells whose exact surface was solved.
    pub leaf_tests: u32,
    /// Pyramid nodes examined (leaf cells count as virtual level-zero nodes).
    pub node_tests: u32,
}

/// Complete traversal measurement, including rays that miss. Use this for performance
/// measurements; `Hit` alone cannot carry the cost of a miss.
#[derive(Clone, Copy, Debug)]
pub struct TraceMeasurement {
    pub hit: Option<Hit>,
    pub leaf_tests: u32,
    pub node_tests: u32,
}

/// Exact maximum horizon slope and the horizontal distance at which it occurs. The distance is
/// important for multi-scale lighting: an occluder inside the shadow-map cascade range is already
/// owned by that cascade and should not force far-heightfield refinement.
#[derive(Clone, Copy, Debug)]
pub struct HorizonMeasurement {
    pub slope: f64,
    pub horizontal_distance_m: Option<f64>,
}

/// Min/max pyramid over leaf cells. Level zero is virtual and is evaluated from the four corner
/// vertices when needed. Stored level `l >= 1` covers `2^l` by `2^l` leaf cells.
#[derive(Clone, Debug)]
pub struct MinMaxPyramid {
    nodes: Vec<[f32; 2]>,
    offsets: Vec<usize>,
}

impl MinMaxPyramid {
    pub fn bytes(&self) -> usize {
        self.nodes.len() * size_of::<[f32; 2]>()
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }
}

/// A square bilinear heightfield and its conservative min/max pyramid.
#[derive(Clone, Debug)]
pub struct HeightGrid {
    cells: usize,
    spacing: f64,
    heights: Vec<f32>,
    pyramid: MinMaxPyramid,
}

impl HeightGrid {
    /// Builds a grid from row-major vertex heights. `width` must be one plus a power of two.
    pub fn new(width: usize, spacing: f64, heights: Vec<f32>) -> Result<Self, String> {
        if width < 3 || !(width - 1).is_power_of_two() {
            return Err(format!(
                "height grid width must be one plus a power of two, got {width}"
            ));
        }
        if !spacing.is_finite() || spacing <= 0.0 {
            return Err(format!(
                "height grid spacing must be positive and finite, got {spacing}"
            ));
        }
        if heights.len() != width * width {
            return Err(format!(
                "height grid needs {} heights, got {}",
                width * width,
                heights.len()
            ));
        }
        if heights.iter().any(|h| !h.is_finite()) {
            return Err("height grid contains a non-finite height".into());
        }
        let cells = width - 1;
        let levels = cells.trailing_zeros() as usize;
        let mut offsets = vec![0usize; levels + 2];
        let mut total = 0usize;
        for (level, offset) in offsets.iter_mut().enumerate().take(levels + 1).skip(1) {
            *offset = total;
            let side = cells >> level;
            total += side * side;
        }
        offsets[levels + 1] = total;
        let mut nodes = vec![[0.0f32; 2]; total];

        // Fill level one directly from leaf-cell corner vertices. Higher levels are exact unions
        // of their four children, so there is no conservation error introduced by the reduction.
        for y in 0..(cells >> 1) {
            for x in 0..(cells >> 1) {
                let mut min = f32::INFINITY;
                let mut max = f32::NEG_INFINITY;
                for cy in [2 * y, 2 * y + 1] {
                    for cx in [2 * x, 2 * x + 1] {
                        let [lmin, lmax] = leaf_minmax_raw(width, &heights, cx, cy);
                        min = min.min(lmin);
                        max = max.max(lmax);
                    }
                }
                let side = cells >> 1;
                nodes[offsets[1] + y * side + x] = [min, max];
            }
        }
        for level in 2..=levels {
            let side = cells >> level;
            let child_side = cells >> (level - 1);
            for y in 0..side {
                for x in 0..side {
                    let mut min = f32::INFINITY;
                    let mut max = f32::NEG_INFINITY;
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let child =
                                nodes[offsets[level - 1] + (2 * y + dy) * child_side + 2 * x + dx];
                            min = min.min(child[0]);
                            max = max.max(child[1]);
                        }
                    }
                    nodes[offsets[level] + y * side + x] = [min, max];
                }
            }
        }

        Ok(Self {
            cells,
            spacing,
            heights,
            pyramid: MinMaxPyramid { nodes, offsets },
        })
    }

    /// Leaf cells along one edge.
    pub fn cells(&self) -> usize {
        self.cells
    }

    /// Vertices along one edge (`cells + 1`).
    pub fn width(&self) -> usize {
        self.cells + 1
    }

    /// Grid spacing in metres.
    pub fn spacing(&self) -> f64 {
        self.spacing
    }

    /// Horizontal side length in metres.
    pub fn side(&self) -> f64 {
        self.cells as f64 * self.spacing
    }

    /// Vertex heights, row-major.
    pub fn heights(&self) -> &[f32] {
        &self.heights
    }

    /// Bytes in the vertex height array.
    pub fn height_bytes(&self) -> usize {
        self.heights.len() * size_of::<f32>()
    }

    /// Bytes in stored pyramid levels, excluding the vertex heights.
    pub fn pyramid_bytes(&self) -> usize {
        self.pyramid.bytes()
    }

    /// Maximum pyramid level. Level zero is a leaf cell.
    pub fn max_level(&self) -> u32 {
        self.cells.trailing_zeros()
    }

    /// Offsets of stored pyramid levels in the packed node array. Level zero has no storage.
    pub fn level_offsets(&self) -> &[usize] {
        &self.pyramid.offsets
    }

    /// Packed `[min, max]` nodes for levels one and higher.
    pub fn pyramid_nodes(&self) -> &[[f32; 2]] {
        &self.pyramid.nodes
    }

    /// Height at a vertex, row-major.
    pub fn vertex(&self, x: usize, y: usize) -> f32 {
        self.heights[y * self.width() + x]
    }

    /// Bilinear height at horizontal grid coordinates. Out-of-range coordinates are clamped;
    /// tracing never relies on the clamped exterior.
    pub fn sample(&self, x: f64, y: f64) -> f64 {
        let sx = (x / self.spacing).clamp(0.0, (self.cells - 1) as f64);
        let sy = (y / self.spacing).clamp(0.0, (self.cells - 1) as f64);
        let cx = sx.floor() as usize;
        let cy = sy.floor() as usize;
        let u = sx - cx as f64;
        let v = sy - cy as f64;
        let h00 = f64::from(self.vertex(cx, cy));
        let h10 = f64::from(self.vertex(cx + 1, cy));
        let h01 = f64::from(self.vertex(cx, cy + 1));
        let h11 = f64::from(self.vertex(cx + 1, cy + 1));
        h00 * (1.0 - u) * (1.0 - v) + h10 * u * (1.0 - v) + h01 * (1.0 - u) * v + h11 * u * v
    }

    /// Central-difference normal of the bilinear grid, unit length.
    pub fn normal(&self, x: f64, y: f64) -> DVec3 {
        let e = self.spacing;
        let xm = self.sample(x - e, y);
        let xp = self.sample(x + e, y);
        let ym = self.sample(x, y - e);
        let yp = self.sample(x, y + e);
        // tangent x = (2e, 0, hx+ - hx-), tangent y = (0, 2e, hy+ - hy-)
        DVec3::new(-(xp - xm), -(yp - ym), 2.0 * e).normalize()
    }

    fn leaf_minmax(&self, cx: usize, cy: usize) -> [f32; 2] {
        leaf_minmax_raw(self.width(), &self.heights, cx, cy)
    }

    fn node_minmax(&self, level: u32, cx: usize, cy: usize) -> [f32; 2] {
        if level == 0 {
            return self.leaf_minmax(cx, cy);
        }
        let level = level as usize;
        let side = self.cells >> level;
        self.pyramid.nodes[self.pyramid.offsets[level] + cy * side + cx]
    }

    /// Exact reference closest hit: walk every leaf cell intersected by the horizontal ray
    /// projection and solve its bilinear patch analytically.
    pub fn trace_reference(
        &self,
        origin: DVec3,
        direction: DVec3,
        min_distance: f64,
        max_distance: f64,
    ) -> Option<Hit> {
        self.measure_reference(origin, direction, min_distance, max_distance)
            .hit
    }

    /// Reference closest hit plus the full leaf count, including rays that miss.
    pub fn measure_reference(
        &self,
        origin: DVec3,
        direction: DVec3,
        min_distance: f64,
        max_distance: f64,
    ) -> TraceMeasurement {
        let mut leaf_tests = 0u32;
        let Some(ray) = HorizontalRay::new(self, origin, direction, min_distance, max_distance)
        else {
            return TraceMeasurement {
                hit: None,
                leaf_tests,
                node_tests: 0,
            };
        };
        let mut cursor = ray.enter;
        while cursor < ray.exit {
            let x = ray.ox + ray.hx * cursor;
            let y = ray.oy + ray.hy * cursor;
            let cx = cell_index(x, 0.0, self.side(), self.spacing, ray.hx);
            let cy = cell_index(y, 0.0, self.side(), self.spacing, ray.hy);
            let cell_exit = (cursor
                + horizontal_cell_exit(x, y, cx, cy, self.spacing, ray.hx, ray.hy))
            .min(ray.exit);
            leaf_tests += 1;
            if let Some(hit) = self.solve_leaf(
                &ray,
                LeafQuery {
                    cx,
                    cy,
                    t0: cursor,
                    t1: cell_exit,
                    leaf_tests,
                    node_tests: leaf_tests,
                },
            ) {
                return TraceMeasurement {
                    hit: Some(hit),
                    leaf_tests,
                    node_tests: leaf_tests,
                };
            }
            cursor = cell_exit + ray.epsilon;
        }
        TraceMeasurement {
            hit: None,
            leaf_tests,
            node_tests: leaf_tests,
        }
    }

    /// Exact accelerated closest hit. This performs the same leaf solves as the reference but
    /// skips only pyramid blocks that the ray is wholly above. It is not a fixed-step march.
    pub fn trace_hierarchical(
        &self,
        origin: DVec3,
        direction: DVec3,
        min_distance: f64,
        max_distance: f64,
    ) -> Option<Hit> {
        let ray = HorizontalRay::new(self, origin, direction, min_distance, max_distance)?;
        self.trace_hierarchical_impl(&ray, false)
            .map(|(hit, _)| hit)
    }

    /// Boolean visibility query using the conservative hierarchy. A block whose ray z range is
    /// below the block minimum everywhere is a certain hit and need not be refined for a shadow
    /// or sky visibility answer.
    pub fn occluded_hierarchical(
        &self,
        origin: DVec3,
        direction: DVec3,
        min_distance: f64,
        max_distance: f64,
    ) -> bool {
        let Some(ray) = HorizontalRay::new(self, origin, direction, min_distance, max_distance)
        else {
            return false;
        };
        self.trace_hierarchical_impl(&ray, true).is_some()
    }

    /// Exact closest hit using a persistent quadtree cursor. Unlike `trace_hierarchical`, which
    /// restarts at the root after every leaf or skipped block, this traversal retains the current
    /// pyramid level and ascends only across the parent boundaries actually crossed by the ray.
    /// It still performs the same analytic leaf solve and never skips a vertically overlapping
    /// block, so the hit semantics remain exact rather than fixed-step approximations.
    pub fn trace_hierarchical_persistent(
        &self,
        origin: DVec3,
        direction: DVec3,
        min_distance: f64,
        max_distance: f64,
    ) -> Option<Hit> {
        let ray = HorizontalRay::new(self, origin, direction, min_distance, max_distance)?;
        self.trace_hierarchical_persistent_impl(&ray, false)
            .result
            .map(|(hit, _)| hit)
    }

    /// Boolean visibility query using the persistent quadtree cursor. The definite-hit early
    /// exit is conservative and is useful for downward or grazing hemispheric rays; exact sun
    /// hits normally terminate at the first leaf crossing before a containing block is reached.
    pub fn occluded_hierarchical_persistent(
        &self,
        origin: DVec3,
        direction: DVec3,
        min_distance: f64,
        max_distance: f64,
    ) -> bool {
        let Some(ray) = HorizontalRay::new(self, origin, direction, min_distance, max_distance)
        else {
            return false;
        };
        self.trace_hierarchical_persistent_impl(&ray, true)
            .result
            .is_some()
    }

    /// Persistent closest hit plus full traversal counts, including misses.
    pub fn measure_hierarchical_persistent(
        &self,
        origin: DVec3,
        direction: DVec3,
        min_distance: f64,
        max_distance: f64,
    ) -> TraceMeasurement {
        let Some(ray) = HorizontalRay::new(self, origin, direction, min_distance, max_distance)
        else {
            return TraceMeasurement {
                hit: None,
                leaf_tests: 0,
                node_tests: 0,
            };
        };
        let scan = self.trace_hierarchical_persistent_impl(&ray, false);
        TraceMeasurement {
            hit: scan.result.map(|(hit, _)| hit),
            leaf_tests: scan.leaf_tests,
            node_tests: scan.node_tests,
        }
    }

    fn trace_hierarchical_persistent_impl(
        &self,
        ray: &HorizontalRay,
        boolean: bool,
    ) -> PersistentScan {
        let mut cursor = ray.enter;
        let mut level = self.max_level();
        let mut leaf_tests = 0u32;
        let mut node_tests = 0u32;
        let mut iterations = 0u32;
        while cursor < ray.exit {
            iterations += 1;
            if iterations > 1_000_000 {
                // Every nonterminal iteration advances by a positive horizontal amount. Reaching
                // this guard means the traversal invariant is broken; treat it as a hard lab bug
                // rather than silently manufacturing light or shadow.
                panic!("persistent heightfield traversal failed to advance");
            }
            let x = ray.ox + ray.hx * cursor;
            let y = ray.oy + ray.hy * cursor;
            let cell_size = self.spacing * (1u64 << level) as f64;
            let cx = cell_index(x, 0.0, self.side(), cell_size, ray.hx);
            let cy = cell_index(y, 0.0, self.side(), cell_size, ray.hy);
            let raw_exit = cursor + horizontal_cell_exit(x, y, cx, cy, cell_size, ray.hx, ray.hy);
            let end = raw_exit.min(ray.exit);
            let z0 = ray.z_at(cursor);
            let z1 = ray.z_at(end);
            let zmin = z0.min(z1);
            let zmax = z0.max(z1);
            let [hmin, hmax] = self.node_minmax(level, cx, cy);
            node_tests += 1;

            let next_cursor = if zmin > f64::from(hmax) + 1e-5 {
                raw_exit + ray.epsilon
            } else if level == 0 {
                leaf_tests += 1;
                if let Some(hit) = self.solve_leaf(
                    ray,
                    LeafQuery {
                        cx,
                        cy,
                        t0: cursor,
                        t1: end,
                        leaf_tests,
                        node_tests,
                    },
                ) {
                    return PersistentScan::hit(hit, false, leaf_tests, node_tests);
                }
                raw_exit + ray.epsilon
            } else {
                if boolean && zmax < f64::from(hmin) - 1e-5 {
                    let hit = Hit {
                        horizontal: cursor,
                        distance: cursor / ray.horizontal_len,
                        position: ray.position_at(cursor),
                        leaf_tests,
                        node_tests,
                    };
                    return PersistentScan::hit(hit, true, leaf_tests, node_tests);
                }
                level -= 1;
                continue;
            };

            if next_cursor >= ray.exit {
                break;
            }

            // Ascend only across parent boundaries that were actually crossed. At each step,
            // compare the parent cell of the just-exited node with the parent cell containing the
            // new cursor. If they match, the remainder of the parent is still ahead and can be
            // tested as one conservative block; if not, repeat at the next coarser ancestor.
            let nx = ray.ox + ray.hx * next_cursor;
            let ny = ray.oy + ray.hy * next_cursor;
            let mut child_level = level;
            let mut child_cx = cx;
            let mut child_cy = cy;
            while child_level < self.max_level() {
                let parent_level = child_level + 1;
                let parent_size = self.spacing * (1u64 << parent_level) as f64;
                let old_parent_x = child_cx >> 1;
                let old_parent_y = child_cy >> 1;
                let new_parent_x = cell_index(nx, 0.0, self.side(), parent_size, ray.hx);
                let new_parent_y = cell_index(ny, 0.0, self.side(), parent_size, ray.hy);
                level = parent_level;
                if new_parent_x == old_parent_x && new_parent_y == old_parent_y {
                    break;
                }
                child_level = parent_level;
                child_cx = old_parent_x;
                child_cy = old_parent_y;
            }
            cursor = next_cursor;
        }
        PersistentScan {
            result: None,
            leaf_tests,
            node_tests,
        }
    }

    /// Exact maximum horizon slope `(surface_z - origin_z) / horizontal_distance` along a
    /// horizontal azimuth, evaluated leaf by leaf. This is the reference for horizon-cache
    /// generation; unlike dense sampling it cannot step over a narrow ridge inside a leaf.
    pub fn horizon_slope_reference(&self, origin: DVec3, azimuth: f64, max_distance: f64) -> f64 {
        let direction = DVec3::new(azimuth.cos(), azimuth.sin(), 0.0);
        let Some(ray) = HorizontalRay::new(self, origin, direction, 0.0, max_distance) else {
            return f64::NEG_INFINITY;
        };
        let mut best = f64::NEG_INFINITY;
        let mut cursor = ray.enter;
        while cursor < ray.exit {
            let x = ray.ox + ray.hx * cursor;
            let y = ray.oy + ray.hy * cursor;
            let cx = cell_index(x, 0.0, self.side(), self.spacing, ray.hx);
            let cy = cell_index(y, 0.0, self.side(), self.spacing, ray.hy);
            let end = (cursor + horizontal_cell_exit(x, y, cx, cy, self.spacing, ray.hx, ray.hy))
                .min(ray.exit);
            best = best.max(self.max_ratio_leaf(&ray, cx, cy, cursor, end));
            cursor = end + ray.epsilon;
        }
        best
    }

    /// Branch-and-bound maximum horizon slope using the height pyramid. The traversal is exact:
    /// a node is skipped only when even its maximum height cannot exceed the best slope already
    /// found over the node interval. The leaf evaluation maximises the analytic bilinear ratio,
    /// including its interior stationary point, rather than sampling fixed steps.
    pub fn horizon_slope_hierarchical(
        &self,
        origin: DVec3,
        azimuth: f64,
        max_distance: f64,
    ) -> f64 {
        self.horizon_measurement_hierarchical(origin, azimuth, max_distance)
            .slope
    }

    /// Branch-and-bound maximum horizon slope plus the horizontal distance of the maximising
    /// surface point. Ties are not geometrically significant for visibility; this reports the
    /// first best point encountered, which is sufficient for conservative near/far ownership when
    /// combined with endpoint-wise conservative cache interpolation.
    pub fn horizon_measurement_hierarchical(
        &self,
        origin: DVec3,
        azimuth: f64,
        max_distance: f64,
    ) -> HorizonMeasurement {
        let direction = DVec3::new(azimuth.cos(), azimuth.sin(), 0.0);
        let Some(ray) = HorizontalRay::new(self, origin, direction, 0.0, max_distance) else {
            return HorizonMeasurement {
                slope: f64::NEG_INFINITY,
                horizontal_distance_m: None,
            };
        };
        let mut best = f64::NEG_INFINITY;
        let mut best_t = None;
        let mut cursor = ray.enter;
        let mut level = self.max_level();
        let mut iterations = 0u32;
        while cursor < ray.exit {
            iterations += 1;
            if iterations > 1_000_000 {
                panic!("persistent horizon traversal failed to advance");
            }
            let x = ray.ox + ray.hx * cursor;
            let y = ray.oy + ray.hy * cursor;
            let cell_size = self.spacing * (1u64 << level) as f64;
            let cx = cell_index(x, 0.0, self.side(), cell_size, ray.hx);
            let cy = cell_index(y, 0.0, self.side(), cell_size, ray.hy);
            let raw_exit = cursor + horizontal_cell_exit(x, y, cx, cy, cell_size, ray.hx, ray.hy);
            let end = raw_exit.min(ray.exit);
            let [_hmin, hmax] = self.node_minmax(level, cx, cy);

            // Upper-bound every possible ratio in this interval. t is positive after the first
            // epsilon-sized segment. The bound is padded upward slightly so roundoff cannot turn
            // a tying occluder into false light.
            let numerator = f64::from(hmax) - ray.oz;
            let denominator_positive = cursor.max(ray.epsilon);
            let upper = if numerator >= 0.0 {
                numerator / denominator_positive
            } else {
                numerator / end.max(ray.epsilon)
            };
            let next_cursor = if upper + 1e-7 <= best && cursor > ray.epsilon {
                raw_exit + ray.epsilon
            } else if level == 0 {
                let (leaf_best, leaf_t) =
                    self.max_ratio_leaf_with_distance(&ray, cx, cy, cursor, end);
                if leaf_best > best {
                    best = leaf_best;
                    best_t = Some(leaf_t);
                }
                raw_exit + ray.epsilon
            } else {
                level -= 1;
                continue;
            };

            if next_cursor >= ray.exit {
                break;
            }
            let nx = ray.ox + ray.hx * next_cursor;
            let ny = ray.oy + ray.hy * next_cursor;
            let mut child_level = level;
            let mut child_cx = cx;
            let mut child_cy = cy;
            while child_level < self.max_level() {
                let parent_level = child_level + 1;
                let parent_size = self.spacing * (1u64 << parent_level) as f64;
                let old_parent_x = child_cx >> 1;
                let old_parent_y = child_cy >> 1;
                let new_parent_x = cell_index(nx, 0.0, self.side(), parent_size, ray.hx);
                let new_parent_y = cell_index(ny, 0.0, self.side(), parent_size, ray.hy);
                level = parent_level;
                if new_parent_x == old_parent_x && new_parent_y == old_parent_y {
                    break;
                }
                child_level = parent_level;
                child_cx = old_parent_x;
                child_cy = old_parent_y;
            }
            cursor = next_cursor;
        }
        HorizonMeasurement {
            slope: best,
            horizontal_distance_m: best_t,
        }
    }

    /// Maximum of `(h(t) - origin_z) / t` inside one bilinear leaf segment. Along the horizontal
    /// ray the bilinear height is quadratic, so the ratio has at most one positive stationary
    /// point; endpoints and that point are the complete candidate set.
    fn max_ratio_leaf(&self, ray: &HorizontalRay, cx: usize, cy: usize, t0: f64, t1: f64) -> f64 {
        self.max_ratio_leaf_with_distance(ray, cx, cy, t0, t1).0
    }

    fn max_ratio_leaf_with_distance(
        &self,
        ray: &HorizontalRay,
        cx: usize,
        cy: usize,
        t0: f64,
        t1: f64,
    ) -> (f64, f64) {
        let (h0, h1, h2) = self.leaf_height_polynomial(ray, cx, cy);
        let c = h0 - ray.oz;
        let lo = t0.max(ray.epsilon);
        let hi = t1.max(lo);
        let eval = |t: f64| h2 * t + h1 + c / t;
        let lo_value = eval(lo);
        let hi_value = eval(hi);
        let (mut best, mut best_t) = if lo_value >= hi_value {
            (lo_value, lo)
        } else {
            (hi_value, hi)
        };
        if h2.abs() > 1e-18 {
            let stationary_squared = c / h2;
            if stationary_squared.is_finite() && stationary_squared > 0.0 {
                let stationary = stationary_squared.sqrt();
                if stationary > lo && stationary < hi {
                    let value = eval(stationary);
                    if value > best {
                        best = value;
                        best_t = stationary;
                    }
                }
            }
        }
        (best, best_t)
    }

    /// Coefficients of surface height as a polynomial in horizontal ray parameter within a leaf.
    fn leaf_height_polynomial(&self, ray: &HorizontalRay, cx: usize, cy: usize) -> (f64, f64, f64) {
        let s = self.spacing;
        let x0 = cx as f64 * s;
        let y0 = cy as f64 * s;
        let h00 = f64::from(self.vertex(cx, cy));
        let h10 = f64::from(self.vertex(cx + 1, cy));
        let h01 = f64::from(self.vertex(cx, cy + 1));
        let h11 = f64::from(self.vertex(cx + 1, cy + 1));
        let c0 = h00;
        let cu = h10 - h00;
        let cv = h01 - h00;
        let cuv = h11 - h10 - h01 + h00;
        let au = ray.hx / s;
        let bu = (ray.ox - x0) / s;
        let av = ray.hy / s;
        let bv = (ray.oy - y0) / s;
        let h2 = cuv * au * av;
        let h1 = cu * au + cv * av + cuv * (au * bv + av * bu);
        let h0 = c0 + cu * bu + cv * bv + cuv * bu * bv;
        (h0, h1, h2)
    }

    /// Fixed-step horizon march, retained as a measured rejected approximation. `step` is in
    /// horizontal metres. It is deliberately not used as the reference.
    pub fn occluded_fixed_step(
        &self,
        origin: DVec3,
        direction: DVec3,
        min_distance: f64,
        max_distance: f64,
        step: f64,
    ) -> bool {
        let Some(ray) = HorizontalRay::new(self, origin, direction, min_distance, max_distance)
        else {
            return false;
        };
        let step = step.max(self.spacing * 0.01);
        let mut t = ray.enter;
        let mut previous_above =
            ray.z_at(t) > self.sample(ray.ox + ray.hx * t, ray.oy + ray.hy * t);
        while t < ray.exit {
            let next = (t + step).min(ray.exit);
            let x = ray.ox + ray.hx * next;
            let y = ray.oy + ray.hy * next;
            let above = ray.z_at(next) > self.sample(x, y);
            if previous_above && !above {
                return true;
            }
            previous_above = above;
            t = next;
        }
        false
    }

    /// Shared scan for closest-hit and boolean queries. When `boolean` is true the definite-hit
    /// pyramid test may stop before the leaf; the returned hit position is then only the scan
    /// position and is not consumed by callers.
    fn trace_hierarchical_impl(&self, ray: &HorizontalRay, boolean: bool) -> Option<(Hit, bool)> {
        let mut cursor = ray.enter;
        let mut leaf_tests = 0u32;
        let mut node_tests = 0u32;
        while cursor < ray.exit {
            let mut level = self.max_level();
            let mut advance = None;
            loop {
                if cursor >= ray.exit {
                    break;
                }
                let x = ray.ox + ray.hx * cursor;
                let y = ray.oy + ray.hy * cursor;
                let cell_size = self.spacing * (1u64 << level) as f64;
                let cx = cell_index(x, 0.0, self.side(), cell_size, ray.hx);
                let cy = cell_index(y, 0.0, self.side(), cell_size, ray.hy);
                let raw_exit =
                    cursor + horizontal_cell_exit(x, y, cx, cy, cell_size, ray.hx, ray.hy);
                let end = raw_exit.min(ray.exit);
                let z0 = ray.z_at(cursor);
                let z1 = ray.z_at(end);
                let zmin = z0.min(z1);
                let zmax = z0.max(z1);
                let [hmin, hmax] = self.node_minmax(level, cx, cy);
                node_tests += 1;

                // Conservative empty-space skip. Heights are exact f32 values and zmin is a
                // conservative interval endpoint over this horizontal segment. A small absolute
                // pad is for floating error only; it can create false occlusion, never a miss.
                if zmin > f64::from(hmax) + 1e-5 {
                    advance = Some(raw_exit + ray.epsilon);
                    break;
                }

                if boolean && zmax < f64::from(hmin) - 1e-5 {
                    // Continuous ray and continuous surface: if the ray is below every possible
                    // surface height at the far side of this block, it must have crossed the
                    // surface no later than this block. Earlier blocks were already scanned.
                    let distance = cursor / ray.horizontal_len;
                    let hit = Hit {
                        horizontal: cursor,
                        distance,
                        position: ray.position_at(cursor),
                        leaf_tests,
                        node_tests,
                    };
                    return Some((hit, true));
                }

                if level == 0 {
                    leaf_tests += 1;
                    if let Some(hit) = self.solve_leaf(
                        ray,
                        LeafQuery {
                            cx,
                            cy,
                            t0: cursor,
                            t1: end,
                            leaf_tests,
                            node_tests,
                        },
                    ) {
                        return Some((hit, false));
                    }
                    advance = Some(raw_exit + ray.epsilon);
                    break;
                }
                level -= 1;
            }
            cursor = advance?;
        }
        None
    }

    /// Solves the exact bilinear surface in one leaf cell over horizontal parameters `[t0, t1]`.
    fn solve_leaf(&self, ray: &HorizontalRay, query: LeafQuery) -> Option<Hit> {
        let LeafQuery {
            cx,
            cy,
            t0,
            t1,
            leaf_tests,
            node_tests,
        } = query;
        if cx >= self.cells || cy >= self.cells || t1 <= t0 {
            return None;
        }
        let s = self.spacing;
        let x0 = cx as f64 * s;
        let y0 = cy as f64 * s;
        let h00 = f64::from(self.vertex(cx, cy));
        let h10 = f64::from(self.vertex(cx + 1, cy));
        let h01 = f64::from(self.vertex(cx, cy + 1));
        let h11 = f64::from(self.vertex(cx + 1, cy + 1));

        // h(u,v) = c0 + cu u + cv v + cuv u v, with u/v affine in horizontal distance t.
        let c0 = h00;
        let cu = h10 - h00;
        let cv = h01 - h00;
        let cuv = h11 - h10 - h01 + h00;
        let au = ray.hx / s;
        let bu = (ray.ox - x0) / s;
        let av = ray.hy / s;
        let bv = (ray.oy - y0) / s;
        let h2 = cuv * au * av;
        let h1 = cu * au + cv * av + cuv * (au * bv + av * bu);
        let h0 = c0 + cu * bu + cv * bv + cuv * bu * bv;

        // f(t) is ray z minus surface z. Roots are intersections.
        let a = -h2;
        let b = ray.slope - h1;
        let c = ray.oz - h0;
        let tolerance = s * 1e-8;
        let lo = t0 - tolerance;
        let hi = t1 + tolerance;
        let mut roots = Vec::with_capacity(2);
        if a.abs() < 1e-18 {
            if b.abs() > 1e-18 {
                roots.push(-c / b);
            }
        } else {
            let disc = b * b - 4.0 * a * c;
            if disc >= -1e-9 {
                let disc = disc.max(0.0).sqrt();
                // Use the numerically stable quadratic form for the first root, then Vieta's
                // product for the other. Fall back to the direct form when q is degenerate.
                let q = -0.5 * (b + if b >= 0.0 { disc } else { -disc });
                if q.abs() > 1e-18 {
                    roots.push(q / a);
                    roots.push(c / q);
                } else {
                    roots.push((-b - disc) / (2.0 * a));
                    roots.push((-b + disc) / (2.0 * a));
                }
            }
        }
        roots.retain(|t| *t >= lo && *t <= hi);
        roots.sort_by(f64::total_cmp);
        roots.dedup_by(|a, b| (*a - *b).abs() <= tolerance);
        let root = roots.into_iter().find(|t| *t >= t0 - tolerance);

        // The scan can enter a cell already inside the solid because of a roundoff-level miss
        // on a shared edge. A grazing quadratic can also lose both roots in finite precision.
        // If the polynomial is materially negative at the entry, middle or exit, the continuous
        // ray/surface pair must have crossed; count that conservatively as an intersection at
        // the entry rather than manufacturing a hole in the heightfield.
        let inside_pad = s * 1e-5;
        let f_at = |t: f64| (a * t + b) * t + c;
        let hit_t = if let Some(root) = root {
            if root < t0 { t0 } else { root }
        } else {
            let nearest_solid = f_at(t0).min(f_at(0.5 * (t0 + t1))).min(f_at(t1));
            if nearest_solid < -inside_pad {
                t0
            } else {
                return None;
            }
        };
        if hit_t > t1 + tolerance {
            return None;
        }
        let horizontal = hit_t.max(t0);
        Some(Hit {
            horizontal,
            distance: horizontal / ray.horizontal_len,
            position: ray.position_at(horizontal),
            leaf_tests,
            node_tests,
        })
    }
}

fn leaf_minmax_raw(width: usize, heights: &[f32], cx: usize, cy: usize) -> [f32; 2] {
    let i = cy * width + cx;
    let a = heights[i];
    let b = heights[i + 1];
    let c = heights[i + width];
    let d = heights[i + width + 1];
    [a.min(b).min(c).min(d), a.max(b).max(c).max(d)]
}

/// Direction-aware cell index at a position that may sit exactly on a boundary.
fn cell_index(p: f64, domain_min: f64, domain_max: f64, cell_size: f64, dir: f64) -> usize {
    let mut q = ((p - domain_min) / cell_size).floor() as isize;
    let on_boundary = ((p - domain_min) / cell_size - q as f64).abs() < 1e-10;
    if dir < 0.0 && on_boundary {
        q -= 1;
    }
    let last = ((domain_max - domain_min) / cell_size).ceil() as isize - 1;
    q.clamp(0, last) as usize
}

/// Horizontal distance to the first x or y boundary of the current cell.
fn horizontal_cell_exit(x: f64, y: f64, cx: usize, cy: usize, size: f64, hx: f64, hy: f64) -> f64 {
    let mut out = f64::INFINITY;
    if hx > 0.0 {
        out = out.min(((cx as f64 + 1.0) * size - x) / hx);
    } else if hx < 0.0 {
        out = out.min((cx as f64 * size - x) / hx);
    }
    if hy > 0.0 {
        out = out.min(((cy as f64 + 1.0) * size - y) / hy);
    } else if hy < 0.0 {
        out = out.min((cy as f64 * size - y) / hy);
    }
    // The cursor is advanced by epsilon after every cell, so a zero here means roundoff placed
    // the point exactly on the entry boundary. Stepping one millionth of a cell cannot skip a
    // source-scale feature and prevents an infinite loop.
    out.max(size * 1e-6)
}

struct PersistentScan {
    result: Option<(Hit, bool)>,
    leaf_tests: u32,
    node_tests: u32,
}

impl PersistentScan {
    fn hit(hit: Hit, approximate: bool, leaf_tests: u32, node_tests: u32) -> Self {
        Self {
            result: Some((hit, approximate)),
            leaf_tests,
            node_tests,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct LeafQuery {
    cx: usize,
    cy: usize,
    t0: f64,
    t1: f64,
    leaf_tests: u32,
    node_tests: u32,
}

#[derive(Clone, Copy, Debug)]
struct HorizontalRay {
    ox: f64,
    oy: f64,
    oz: f64,
    hx: f64,
    hy: f64,
    slope: f64,
    horizontal_len: f64,
    enter: f64,
    exit: f64,
    epsilon: f64,
}

impl HorizontalRay {
    fn new(
        grid: &HeightGrid,
        origin: DVec3,
        direction: DVec3,
        min_distance: f64,
        max_distance: f64,
    ) -> Option<Self> {
        if !origin.is_finite() || !direction.is_finite() || direction.length_squared() < 1e-12 {
            return None;
        }
        // `max_distance` may be positive infinity: the horizontal domain intersection is the
        // finite limit. NaN or a reversed interval is the invalid input.
        if !min_distance.is_finite()
            || max_distance.is_nan()
            || min_distance < 0.0
            || max_distance <= min_distance
        {
            return None;
        }
        let d = direction.normalize();
        let horizontal_len = d.x.hypot(d.y);
        if horizontal_len < 1e-12 {
            return None;
        }
        let hx = d.x / horizontal_len;
        let hy = d.y / horizontal_len;
        let slope = d.z / horizontal_len;
        let side = grid.side();
        let (mut enter, mut exit) = (0.0f64, f64::INFINITY);
        for (p, dir, bound) in [(origin.x, hx, side), (origin.y, hy, side)] {
            if dir.abs() < 1e-15 {
                if p < 0.0 || p > bound {
                    return None;
                }
                continue;
            }
            let mut a = (0.0 - p) / dir;
            let mut b = (bound - p) / dir;
            if a > b {
                std::mem::swap(&mut a, &mut b);
            }
            enter = enter.max(a);
            exit = exit.min(b);
        }
        enter = enter.max(min_distance * horizontal_len);
        exit = exit.min(max_distance * horizontal_len);
        if enter >= exit {
            return None;
        }
        Some(Self {
            ox: origin.x,
            oy: origin.y,
            oz: origin.z,
            hx,
            hy,
            slope,
            horizontal_len,
            enter,
            exit,
            epsilon: grid.spacing * 1e-7,
        })
    }

    fn z_at(&self, horizontal: f64) -> f64 {
        self.oz + self.slope * horizontal
    }

    fn position_at(&self, horizontal: f64) -> DVec3 {
        DVec3::new(
            self.ox + self.hx * horizontal,
            self.oy + self.hy * horizontal,
            self.z_at(horizontal),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(width: usize, spacing: f64, z: f32) -> HeightGrid {
        HeightGrid::new(width, spacing, vec![z; width * width]).unwrap()
    }

    #[test]
    fn analytic_leaf_hits_a_sloped_plane() {
        let width = 3;
        let mut h = vec![0.0; width * width];
        for y in 0..width {
            for x in 0..width {
                h[y * width + x] = x as f32;
            }
        }
        let grid = HeightGrid::new(width, 1.0, h).unwrap();
        let hit = grid
            .trace_reference(
                DVec3::new(0.2, 0.5, 3.0),
                DVec3::new(1.0, 0.0, -1.0).normalize(),
                0.0,
                10.0,
            )
            .expect("diagonal ray intersects the sloped plane");
        assert!(
            (hit.position.x - hit.position.z).abs() < 1e-7,
            "{:?}",
            hit.position
        );
    }

    #[test]
    fn reference_and_hierarchy_agree_on_a_thin_wall() {
        let width = 65;
        let mut h = vec![0.0f32; width * width];
        // One-cell-wide wall, eight metres tall. Coarse pyramid levels must refine rather than
        // stepping over it.
        for y in 0..width {
            h[y * width + 32] = 8.0;
        }
        let grid = HeightGrid::new(width, 1.0, h).unwrap();
        let origin = DVec3::new(4.0, 20.0, 1.0);
        let direction = DVec3::new(1.0, 0.0, 0.08).normalize();
        assert!(
            grid.trace_reference(origin, direction, 0.0, 100.0)
                .is_some()
        );
        assert!(
            grid.trace_hierarchical(origin, direction, 0.0, 100.0)
                .is_some()
        );
        assert!(
            grid.trace_hierarchical_persistent(origin, direction, 0.0, 100.0)
                .is_some()
        );
        assert!(grid.occluded_hierarchical(origin, direction, 0.0, 100.0));
        assert!(grid.occluded_hierarchical_persistent(origin, direction, 0.0, 100.0));
    }

    #[test]
    fn hierarchical_horizon_reports_the_wall_distance() {
        let width = 65;
        let mut h = vec![0.0f32; width * width];
        for y in 0..width {
            h[y * width + 32] = 8.0;
        }
        let grid = HeightGrid::new(width, 1.0, h).unwrap();
        let measurement =
            grid.horizon_measurement_hierarchical(DVec3::new(4.0, 20.0, 1.0), 0.0, 100.0);
        let distance = measurement
            .horizontal_distance_m
            .expect("wall forms a horizon");
        // The bilinear wall reaches full height at x = 32, twenty-eight horizontal metres away.
        assert!((distance - 28.0).abs() < 1.1, "distance {distance}");
        assert!(
            (measurement.slope - 0.25).abs() < 0.02,
            "slope {}",
            measurement.slope
        );
    }

    #[test]
    fn hierarchy_matches_reference_on_deterministic_rough_rays() {
        let width = 65;
        let mut h = vec![0.0f32; width * width];
        for y in 0..width {
            for x in 0..width {
                let xf = x as f32;
                let yf = y as f32;
                h[y * width + x] =
                    (xf * 0.31).sin() * 3.0 + (yf * 0.47).cos() * 2.0 + ((x * y) % 7) as f32 * 0.17;
            }
        }
        // Add thin occluders deliberately below the coarse pyramid block size.
        for y in 5..60 {
            h[y * width + 17] += 9.0;
            h[y * width + 49] += 7.0;
        }
        let grid = HeightGrid::new(width, 1.0, h).unwrap();
        for i in 0..180 {
            let x = 2.0 + (i % 29) as f64 * 2.0;
            let y = 2.0 + (i % 17) as f64 * 3.0;
            let z = grid.sample(x, y) + 0.2;
            let angle = (i as f64 * 0.61803398875) % (std::f64::consts::TAU);
            let elevation = 0.04 + (i % 23) as f64 * 0.035;
            let direction = DVec3::new(
                angle.cos() * elevation.cos(),
                angle.sin() * elevation.cos(),
                elevation.sin(),
            )
            .normalize();
            let origin = DVec3::new(x, y, z);
            let reference_hit = grid.trace_reference(origin, direction, 0.0, 120.0);
            let reference = reference_hit.is_some();
            let accelerated = grid.occluded_hierarchical(origin, direction, 0.0, 120.0);
            let persistent_hit = grid.trace_hierarchical_persistent(origin, direction, 0.0, 120.0);
            let persistent_boolean =
                grid.occluded_hierarchical_persistent(origin, direction, 0.0, 120.0);
            assert_eq!(reference, accelerated, "root-restart ray {i}");
            assert_eq!(
                reference,
                persistent_hit.is_some(),
                "persistent exact ray {i}"
            );
            assert_eq!(reference, persistent_boolean, "persistent boolean ray {i}");
            if let (Some(reference), Some(persistent)) = (reference_hit, persistent_hit) {
                assert!(
                    (reference.distance - persistent.distance).abs() < 1e-8,
                    "persistent distance ray {i}"
                );
            }
        }
    }

    #[test]
    fn hierarchical_horizon_matches_reference_on_rough_rays() {
        let width = 65;
        let mut h = vec![0.0f32; width * width];
        for y in 0..width {
            for x in 0..width {
                let xf = x as f32;
                let yf = y as f32;
                h[y * width + x] = (xf * 0.29).sin() * 2.5
                    + (yf * 0.43).cos() * 1.7
                    + ((x * y) % 11) as f32 * 0.11;
            }
        }
        for y in 4..61 {
            h[y * width + 21] += 6.0;
            h[y * width + 47] += 4.0;
        }
        let grid = HeightGrid::new(width, 1.0, h).unwrap();
        for i in 0..120 {
            let x = 2.0 + (i % 23) as f64 * 2.3;
            let y = 2.0 + (i % 19) as f64 * 2.9;
            let origin = DVec3::new(x, y, grid.sample(x, y) + 0.05);
            let azimuth = (i as f64 * 0.61803398875) % std::f64::consts::TAU;
            let reference = grid.horizon_slope_reference(origin, azimuth, 80.0);
            let accelerated = grid.horizon_slope_hierarchical(origin, azimuth, 80.0);
            assert!(
                (reference - accelerated).abs() < 2e-8,
                "ray {i}: reference {reference}, accelerated {accelerated}"
            );
        }
    }

    #[test]
    fn vertical_rays_report_no_hit_in_this_horizontal_tracer() {
        let grid = flat(3, 1.0, 0.0);
        assert!(
            grid.trace_reference(DVec3::new(0.5, 0.5, 2.0), DVec3::Z, 0.0, 10.0)
                .is_none()
        );
    }
}
