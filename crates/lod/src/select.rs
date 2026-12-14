use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;
use std::fmt;
use std::hash::Hash;

use foldhash::{HashSet, HashSetExt};

use crate::Sphere;

/// Draw work accounted once per selected representation across the view batch. Supply an
/// upper bound for multi-view drawing here when the views cannot share that work.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DrawCost {
    /// Number of draw records or clusters.
    pub draws: u64,
    /// Number of submitted triangles, before raster culling.
    pub triangles: u64,
}

impl DrawCost {
    fn checked_add(self, other: Self) -> Option<Self> {
        Some(Self {
            draws: self.draws.checked_add(other.draws)?,
            triangles: self.triangles.checked_add(other.triangles)?,
        })
    }

    fn without(self, other: Self) -> Self {
        Self {
            draws: self.draws - other.draws,
            triangles: self.triangles - other.triangles,
        }
    }

    fn fits(self, budget: Self) -> bool {
        self.draws <= budget.draws && self.triangles <= budget.triangles
    }
}

/// Limits for one selection across all its roots, views and layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budget {
    /// Visible coverage roots must fit. A refinement that exceeds either limit is skipped.
    pub draw: DrawCost,
    /// Maximum refinements to examine this frame, including nonresident groups and leaves.
    pub checks: usize,
    /// Maximum missing representations to request this frame.
    pub requests: usize,
}

impl Budget {
    /// No practical limits. Useful for a reference comparison or an offline calculation.
    pub const UNLIMITED: Self = Self {
        draw: DrawCost {
            draws: u64::MAX,
            triangles: u64::MAX,
        },
        checks: usize::MAX,
        requests: usize::MAX,
    };
}

/// The screen-space quality target and hysteresis for the shared selection policy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quality {
    /// Refine when the projected error exceeds this many pixels (finite and positive).
    pub target_pixels: f64,
    /// A previously split node stays split until its error falls to `target * (1 - hysteresis)`.
    /// Must be in `[0, 1)`. Refined representations still need to fit and remain resident.
    pub hysteresis: f64,
}

/// Whether a representation can enter the current draw set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Residency {
    /// Ready for immediate drawing in this frame.
    Ready,
    /// Absent. The selector can request it.
    Missing,
    /// A request is already in flight or waiting on an upload.
    Pending,
    /// Failed, unsupported, or in retry backoff. The source can later make it requestable again.
    Unavailable,
}

/// The metadata a source supplies even for representations whose payload is unavailable.
#[derive(Clone, Copy, Debug)]
pub struct Node {
    /// Must enclose the representation and every descendant used to replace it.
    pub bounds: Sphere,
    /// Geometric deviation in metres for the standard perspective metric.
    pub geometric_error: f64,
    /// Render cost when selected.
    pub cost: DrawCost,
    /// Usability for the duration of this selection.
    pub residency: Residency,
}

/// A snapshot of a forest of representations. Each immediate child group covers its parent
/// completely, keys occur once in the forest, and children are provided in stable order.
/// Several root groups can share one selector and budget. A cluster DAG can use the same
/// projection, with a selector specialized to its overlapping group topology.
pub trait Source<K> {
    /// Maximum number of replacement groups whose children can coexist with the roots.
    /// Count pending groups too, so completing one cannot evict another active split.
    fn replacement_capacity(&self) -> usize {
        usize::MAX
    }

    /// Coarse coverage set. Roots stay ready even outside this frame's views.
    fn roots(&self) -> &[K];
    /// Metadata and readiness as of this frame. This lookup should be cheap and nonblocking.
    fn node(&self, key: K) -> Option<Node>;
    /// Replacements that must become ready together, or an empty iterator for a leaf.
    fn children(&self, key: K) -> impl IntoIterator<Item = K>;
}

/// One visible, resident representation in the frame's cut through the hierarchy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Draw<K> {
    /// Address to draw.
    pub key: K,
    /// The maximum projected deviation across visible views.
    pub error_pixels: f64,
}

/// A missing representation to load or generate asynchronously.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Request<K> {
    /// Address to request.
    pub key: K,
    /// Representation that remains the fallback while this group loads.
    pub parent: K,
    /// The parent's projected error, in pixels. Requests are returned from highest priority.
    pub priority_pixels: f64,
}

#[derive(Clone, Copy)]
struct RankedRequest<K>(Request<K>);

impl<K: Ord> Ord for RankedRequest<K> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0
            .priority_pixels
            .total_cmp(&other.0.priority_pixels)
            .then_with(|| other.0.key.cmp(&self.0.key))
    }
}

impl<K: Ord> PartialOrd for RankedRequest<K> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<K: Ord> PartialEq for RankedRequest<K> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl<K: Ord> Eq for RankedRequest<K> {}

/// The budgeted draw set and work to send to the residency manager.
#[derive(Clone, Debug)]
pub struct Selection<K> {
    /// Parents whose entire child group must be retained, including pending refinements.
    pub replacements: Vec<K>,
    /// Refinements declined because their complete group would exceed residency.
    pub declined: usize,
    /// At least one complete split exceeded the draw record limit.
    pub draw_limited: bool,
    /// At least one complete split exceeded the triangle limit.
    pub triangle_limited: bool,
    /// Resident draw set in key order. A parent and its descendants never occur together.
    pub draws: Vec<Draw<K>>,
    /// Work to queue, up to the frame's request budget.
    pub requests: Vec<Request<K>>,
    /// Total draw cost of this cut through the visible representations.
    pub cost: DrawCost,
}

/// A setting or source violated the reference selector's input contract.
#[derive(Clone, Debug, PartialEq)]
pub enum SelectionError<K> {
    /// Invalid pixel target or hysteresis.
    Quality,
    /// The source omitted metadata for an address in its own topology.
    MissingMetadata(K),
    /// A key appears more than once in the examined topology, including cycles.
    RepeatedKey(K),
    /// A geometric or screen-space error is negative or nonfinite.
    InvalidError(K),
    /// A coarse representation required for fallback is unavailable.
    UnreadyRoot(K),
    /// Even the visible roots exceed the draw budget.
    InsufficientRootBudget(DrawCost),
    /// Draw cost overflow while evaluating a set of representations.
    CostOverflow,
}

impl<K: fmt::Debug> fmt::Display for SelectionError<K> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Quality => {
                f.write_str("LOD quality needs a positive pixel target and hysteresis in [0, 1)")
            }
            Self::MissingMetadata(key) => write!(f, "missing metadata for {key:?}"),
            Self::RepeatedKey(key) => write!(f, "LOD key {key:?} occurs more than once"),
            Self::InvalidError(key) => write!(f, "invalid LOD error for {key:?}"),
            Self::UnreadyRoot(key) => write!(f, "coarse coverage root {key:?} is not ready"),
            Self::InsufficientRootBudget(cost) => write!(
                f,
                "visible coverage requires {} draws and {} triangles",
                cost.draws, cost.triangles
            ),
            Self::CostOverflow => f.write_str("LOD draw cost exceeds the accounting range"),
        }
    }
}

impl<K: fmt::Debug> std::error::Error for SelectionError<K> {}

struct FrontierEntry<K> {
    draw: Draw<K>,
    // Taken on enqueue. A pending or declined group must never be inspected twice.
    unqueued_cost: Option<DrawCost>,
}

#[derive(Clone, Copy)]
struct Candidate<K> {
    draw: Draw<K>,
    cost: DrawCost,
    slot: usize,
}

impl<K: Ord> Ord for Candidate<K> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.draw
            .error_pixels
            .total_cmp(&other.draw.error_pixels)
            .then_with(|| other.draw.key.cmp(&self.draw.key))
    }
}

impl<K: Ord> PartialOrd for Candidate<K> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<K: Ord> PartialEq for Candidate<K> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl<K: Ord> Eq for Candidate<K> {}

#[derive(Clone, Copy)]
struct Child<K> {
    key: K,
    cost: DrawCost,
    residency: Residency,
    error_pixels: Option<f64>,
}

/// Deterministic, best-first selection of a resident cut through a hierarchy. Owns reusable
/// scratch storage and the split history for one view family across frames.
pub struct Selector<K> {
    split_last_frame: HashSet<K>,
    split_now: HashSet<K>,
    seen: HashSet<K>,
    queue: BinaryHeap<Candidate<K>>,
    requests: BinaryHeap<Reverse<RankedRequest<K>>>,
    frontier: Vec<Option<FrontierEntry<K>>>,
    support: HashSet<K>,
    children: Vec<Child<K>>,
    selection: Selection<K>,
}

impl<K: Ord> Default for Selector<K> {
    fn default() -> Self {
        Self {
            split_last_frame: HashSet::new(),
            split_now: HashSet::new(),
            seen: HashSet::new(),
            queue: BinaryHeap::new(),
            requests: BinaryHeap::new(),
            frontier: Vec::new(),
            support: HashSet::new(),
            children: Vec::new(),
            selection: Selection {
                replacements: Vec::new(),
                declined: 0,
                draw_limited: false,
                triangle_limited: false,
                draws: Vec::new(),
                requests: Vec::new(),
                cost: DrawCost::default(),
            },
        }
    }
}

impl<K: Copy + Hash + Ord> Selector<K> {
    /// Forget split history when changing the source or cutting to a new view family.
    pub fn reset_history(&mut self) {
        self.split_last_frame.clear();
    }

    /// Select visible representations. `project` returns the maximum error across relevant
    /// views, or `None` when a node's bound is outside all of them. [`crate::max_projected_error`]
    /// is the standard projection. The callback must be stable for this frame.
    ///
    /// Refines the worst visible errors first, with key order as the tie-breaker. A visible
    /// parent is replaced atomically only when every immediate child is ready and visible
    /// children fit the remaining draw budget. Requests never remove coverage from this cut.
    pub fn select(
        &mut self,
        source: &impl Source<K>,
        quality: Quality,
        budget: Budget,
        project: impl FnMut(K, &Node) -> Option<f64>,
    ) -> Result<&Selection<K>, SelectionError<K>> {
        self.select_with_support(source, quality, budget, project, |_, _| {})
    }

    /// After projected-error refinement, inspect each distinct visible cut (unordered)
    /// and nominate low-error draws whose children would support neighboring detail.
    /// The last inspection sees the returned cut, even at the check limit. Nominations
    /// share all budgets with ordinary splits and may fail, so callers still need fallback.
    pub fn select_with_support(
        &mut self,
        source: &impl Source<K>,
        quality: Quality,
        budget: Budget,
        mut project: impl FnMut(K, &Node) -> Option<f64>,
        mut inspect_cut: impl FnMut(&[Draw<K>], &mut dyn FnMut(K)),
    ) -> Result<&Selection<K>, SelectionError<K>> {
        if !quality.target_pixels.is_finite()
            || quality.target_pixels <= 0.0
            || !(0.0..1.0).contains(&quality.hysteresis)
        {
            return Err(SelectionError::Quality);
        }
        self.split_now.clear();
        self.seen.clear();
        self.queue.clear();
        self.requests.clear();
        self.frontier.clear();
        self.selection.replacements.clear();
        self.selection.declined = 0;
        self.selection.draw_limited = false;
        self.selection.triangle_limited = false;
        self.selection.draws.clear();
        self.selection.requests.clear();
        self.selection.cost = DrawCost::default();

        for &key in source.roots() {
            let root = self.inspect(source, key, &mut project)?;
            if root.residency != Residency::Ready {
                return Err(SelectionError::UnreadyRoot(key));
            }
            if root.error_pixels.is_some() {
                self.selection.cost = self
                    .selection
                    .cost
                    .checked_add(root.cost)
                    .ok_or(SelectionError::CostOverflow)?;
                self.insert(root, quality);
            }
        }
        if !self.selection.cost.fits(budget.draw) {
            return Err(SelectionError::InsufficientRootBudget(self.selection.cost));
        }

        let mut remaining = budget.checks;
        let mut inspected_splits = None;
        loop {
            while remaining > 0 {
                let Some(parent) = self.queue.pop() else {
                    break;
                };
                remaining -= 1;
                self.consider(source, parent, quality, budget, &mut project)?;
            }
            if inspected_splits == Some(self.split_now.len()) {
                break;
            }
            inspected_splits = Some(self.split_now.len());
            self.selection.draws.clear();
            self.selection
                .draws
                .extend(self.frontier.iter().flatten().map(|entry| entry.draw));
            self.support.clear();
            inspect_cut(&self.selection.draws, &mut |key| {
                self.support.insert(key);
            });
            if remaining == 0 || self.support.is_empty() {
                break;
            }
            for (slot, entry) in self.frontier.iter_mut().enumerate() {
                let Some(entry) = entry else { continue };
                if self.support.contains(&entry.draw.key)
                    && let Some(cost) = entry.unqueued_cost.take()
                {
                    self.queue.push(Candidate {
                        draw: entry.draw,
                        cost,
                        slot,
                    });
                }
            }
            if self.queue.is_empty() {
                break;
            }
        }
        self.selection.draws.sort_unstable_by_key(|draw| draw.key);
        while let Some(Reverse(request)) = self.requests.pop() {
            self.selection.requests.push(request.0);
        }
        self.selection.requests.reverse();
        std::mem::swap(&mut self.split_last_frame, &mut self.split_now);
        Ok(&self.selection)
    }

    fn inspect(
        &mut self,
        source: &impl Source<K>,
        key: K,
        project: &mut impl FnMut(K, &Node) -> Option<f64>,
    ) -> Result<Child<K>, SelectionError<K>> {
        if !self.seen.insert(key) {
            return Err(SelectionError::RepeatedKey(key));
        }
        let node = source
            .node(key)
            .ok_or(SelectionError::MissingMetadata(key))?;
        let error_pixels = project(key, &node);
        if !valid_error(node.geometric_error) || error_pixels.is_some_and(|e| !valid_error(e)) {
            return Err(SelectionError::InvalidError(key));
        }
        Ok(Child {
            key,
            cost: node.cost,
            residency: node.residency,
            error_pixels,
        })
    }

    fn insert(&mut self, child: Child<K>, quality: Quality) {
        let Some(error_pixels) = child.error_pixels else {
            return;
        };
        let draw = Draw {
            key: child.key,
            error_pixels,
        };
        let slot = self.frontier.len();
        let threshold = if self.split_last_frame.contains(&child.key) {
            quality.target_pixels * (1.0 - quality.hysteresis)
        } else {
            quality.target_pixels
        };
        self.frontier.push(Some(FrontierEntry {
            draw,
            unqueued_cost: (error_pixels <= threshold).then_some(child.cost),
        }));
        if error_pixels > threshold {
            self.queue.push(Candidate {
                draw,
                cost: child.cost,
                slot,
            });
        }
    }

    fn consider(
        &mut self,
        source: &impl Source<K>,
        parent: Candidate<K>,
        quality: Quality,
        budget: Budget,
        project: &mut impl FnMut(K, &Node) -> Option<f64>,
    ) -> Result<(), SelectionError<K>> {
        self.children.clear();
        let mut improved_cost = self.selection.cost.without(parent.cost);
        for key in source.children(parent.draw.key) {
            let child = self.inspect(source, key, project)?;
            if child.error_pixels.is_some() {
                improved_cost = improved_cost
                    .checked_add(child.cost)
                    .ok_or(SelectionError::CostOverflow)?;
            }
            self.children.push(child);
        }
        if self.children.is_empty() {
            return Ok(());
        }
        if !improved_cost.fits(budget.draw) {
            self.selection.draw_limited |= improved_cost.draws > budget.draw.draws;
            self.selection.triangle_limited |= improved_cost.triangles > budget.draw.triangles;
            return Ok(());
        }

        if self
            .children
            .iter()
            .any(|child| child.residency == Residency::Unavailable)
        {
            return Ok(());
        }
        let ready = self
            .children
            .iter()
            .all(|child| child.residency == Residency::Ready);
        if !ready && budget.requests == 0 {
            return Ok(());
        }
        if self.selection.replacements.len() >= source.replacement_capacity() {
            self.selection.declined += 1;
            return Ok(());
        }
        if ready {
            self.selection.replacements.push(parent.draw.key);
            self.split_now.insert(parent.draw.key);
            self.frontier[parent.slot] = None;
            self.selection.cost = improved_cost;
            for index in 0..self.children.len() {
                self.insert(self.children[index], quality);
            }
        } else {
            // A missing group that loses every request to the priority queue
            // cannot complete this frame. Reserving it would displace a usable
            // split during a turn. Keep pending and partially admitted groups
            // protected, including any siblings outside the frustum.
            let mut reserved = self
                .children
                .iter()
                .any(|c| c.residency == Residency::Pending);
            for child in self
                .children
                .iter()
                .filter(|child| child.residency == Residency::Missing)
            {
                let request = RankedRequest(Request {
                    key: child.key,
                    parent: parent.draw.key,
                    priority_pixels: parent.draw.error_pixels,
                });
                if self.requests.len() < budget.requests {
                    self.requests.push(Reverse(request));
                    reserved = true;
                } else if let Some(mut worst) = self.requests.peek_mut()
                    && request > worst.0
                {
                    *worst = Reverse(request);
                    reserved = true;
                }
            }
            if reserved {
                self.selection.replacements.push(parent.draw.key);
            }
        }
        Ok(())
    }
}

fn valid_error(error: f64) -> bool {
    error.is_finite() && error >= 0.0
}
