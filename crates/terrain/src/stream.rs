use std::io;
use std::sync::{Arc, Mutex, mpsc};

use foldhash::{HashMap, HashMapExt};
use host::HostServices;
use lod::{DrawCost, Node, Residency, Selection, Source, TileKey};

use crate::asset::{Page, child_path, invalid};
use crate::{ElevationAsset, Patch};

/// Limits for retained or reserved height payloads, including the permanent root page.
#[derive(Debug, Clone, Copy)]
pub struct StreamBudget {
    /// Limit for height payload bytes. The host may lower it via the `terrain_elevation`
    /// memory pool. Metadata and host I/O buffers are accounted separately.
    pub height_bytes: usize,
    /// Maximum sibling-page reads simultaneously in progress.
    pub in_flight: usize,
    /// Frames to back off before retrying a failed page.
    pub retry_frames: u64,
}

/// A failed sibling-page read. Coarse coverage remains available for all affected tiles.
#[derive(Debug)]
pub struct PageFailure {
    /// Tile whose children the provider tried to load.
    pub parent: TileKey,
    /// Read or validation error.
    pub error: io::Error,
}

/// Current tile-page counts and height payload reservations (excluding metadata).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamReport {
    /// Reads decoded and made available to the selector this frame.
    pub completed_reads: usize,
    /// Longest successful read from dispatch to CPU residency, in selection frames.
    pub max_read_frames: Option<u64>,
    /// Pages displaced by new reads this frame, excluding expired retries.
    pub page_evictions: usize,
    /// Number of decoded detail pages retained in the cache.
    pub ready_pages: usize,
    /// Number of reads still in progress.
    pub pending_pages: usize,
    /// Number of failed pages in retry backoff.
    pub failed_pages: usize,
    /// Height bytes retained by roots or retained/reserved by cache entries.
    pub reserved_bytes: usize,
}

#[derive(Debug)]
struct Entry {
    state: State,
    last_use: u64,
    // A completion updates last_use even if its ancestors have not been visited.
    path_pinned: u64,
}

#[derive(Debug)]
enum State {
    Pending { started: u64 },
    Ready(Page),
    Failed { retry_at: u64 },
}

type Completion = (TileKey, io::Result<Page>);

/// A host-driven height cache. Sibling pages become available together, and all root samples
/// are permanently resident. It implements the LOD source contract for CPU measurements.
/// A drawing feature should combine this readiness with its own upload completion.
pub struct StreamingElevation {
    asset: Arc<ElevationAsset>,
    host: HostServices,
    budget: StreamBudget,
    max_detail_pages: usize,
    page_bytes: usize,
    root_bytes: usize,
    frame: u64,
    pending: usize,
    failed: usize,
    completed_reads: usize,
    max_read_frames: Option<u64>,
    page_evictions: usize,
    pages: HashMap<TileKey, Entry>,
    tx: mpsc::Sender<Completion>,
    rx: Mutex<mpsc::Receiver<Completion>>,
}

impl StreamingElevation {
    /// Attaches the CPU cache to a loaded asset. Fails if the six roots exceed the memory budget.
    pub fn new(
        asset: Arc<ElevationAsset>,
        host: HostServices,
        budget: StreamBudget,
    ) -> io::Result<Self> {
        let root_bytes = asset.layout().page_bytes(6);
        let page_bytes = asset.layout().page_bytes(4);
        let host_limit = host
            .memory
            .budget("terrain_elevation")
            .map(|bytes| usize::try_from(bytes).unwrap_or(usize::MAX))
            .unwrap_or(usize::MAX);
        let allowed = budget.height_bytes.min(host_limit);
        let detail_bytes = allowed.checked_sub(root_bytes).ok_or_else(|| {
            invalid(format!(
                "terrain_elevation budget {allowed} is smaller than the {root_bytes} byte root page"
            ))
        })?;
        let (tx, rx) = mpsc::channel();
        Ok(Self {
            asset,
            host,
            budget,
            max_detail_pages: detail_bytes / page_bytes,
            page_bytes,
            root_bytes,
            frame: 0,
            pending: 0,
            failed: 0,
            completed_reads: 0,
            max_read_frames: None,
            page_evictions: 0,
            pages: HashMap::new(),
            tx,
            rx: Mutex::new(rx),
        })
    }

    /// Asset metadata, useful when building a GPU-residency adapter for this cache.
    pub fn asset(&self) -> &ElevationAsset {
        &self.asset
    }

    /// Advances the state by one selection frame and drains completed work without waiting on IO.
    /// Reconsider failed pages only when the configured backoff has elapsed.
    pub fn begin_frame(&mut self) -> Vec<PageFailure> {
        self.frame = self.frame.saturating_add(1);
        self.completed_reads = 0;
        self.max_read_frames = None;
        self.page_evictions = 0;
        if self.failed != 0 {
            let before = self.pages.len();
            self.pages.retain(
                |_, page| !matches!(page.state, State::Failed { retry_at } if retry_at <= self.frame),
            );
            self.failed -= before - self.pages.len();
        }
        let mut failures = Vec::new();
        let receiver = self
            .rx
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (parent, result) in receiver.try_iter() {
            let Some(page) = self.pages.get_mut(&parent) else {
                continue;
            };
            let State::Pending { started } = page.state else {
                continue;
            };
            self.pending -= 1;
            page.last_use = self.frame;
            page.state = match result {
                Ok(data) => {
                    self.completed_reads += 1;
                    self.max_read_frames = self.max_read_frames.max(Some(self.frame - started));
                    State::Ready(data)
                }
                Err(error) => {
                    self.failed += 1;
                    failures.push(PageFailure { parent, error });
                    State::Failed {
                        retry_at: self.frame.saturating_add(self.budget.retry_frames),
                    }
                }
            };
        }
        failures
    }

    /// Retains the displayed cut and its fallback ancestors, and sends new requests to the host.
    /// Takes the highest-priority requests first. Several tile requests in the same sibling group
    /// share one read. Returns the number of reads started. Hosts which run jobs inline may do
    /// the read here, but results still become visible at the next `begin_frame`.
    pub fn request(&mut self, selected: &Selection<TileKey>) -> usize {
        // Pin all displayed patches and active refinement paths before admitting any request.
        for draw in &selected.draws {
            self.touch_path(draw.key);
        }
        for request in &selected.requests {
            self.touch_path(request.key);
        }
        self.dispatch(selected)
    }

    // The renderer has already copied displayed patches and their ancestors
    // to independent GPU slots. Retaining them here can pin the entire CPU
    // cache indefinitely. Only pending uploads still need their CPU source.
    pub(crate) fn request_uploads(&mut self, selected: &Selection<TileKey>) -> usize {
        for request in &selected.requests {
            if let Some(page) = self.pages.get_mut(&request.parent) {
                page.last_use = self.frame;
            }
        }
        self.dispatch(selected)
    }

    fn dispatch(&mut self, selected: &Selection<TileKey>) -> usize {
        let mut started = 0;
        for request in &selected.requests {
            if self.pending >= self.budget.in_flight {
                break;
            }
            let parent = request.parent;
            if request.key.parent() != Some(parent) || self.pages.contains_key(&parent) {
                continue;
            }
            if self.start_page(parent) {
                started += 1;
            }
        }
        started
    }

    /// Starts a read of each detail page that is not already cached. Used to bring a path-tracer
    /// skirt into residency without replacing the selector's own request list. Returns how many
    /// reads started.
    pub(crate) fn request_pages(&mut self, pages: impl IntoIterator<Item = TileKey>) -> usize {
        let mut started = 0;
        for parent in pages {
            if self.pending >= self.budget.in_flight {
                break;
            }
            if self.pages.contains_key(&parent) {
                continue;
            }
            if self.start_page(parent) {
                started += 1;
            }
        }
        started
    }

    fn start_page(&mut self, parent: TileKey) -> bool {
        let Some(crc) = self.asset.info(parent).and_then(|info| info.children_crc) else {
            return false;
        };
        if self.pages.len() >= self.max_detail_pages && !self.evict_one() {
            return false;
        }
        self.pages.insert(
            parent,
            Entry {
                state: State::Pending {
                    started: self.frame,
                },
                last_use: self.frame,
                path_pinned: 0,
            },
        );
        self.pending += 1;
        let path = child_path(&self.asset.directory, parent);
        let layout = self.asset.layout();
        let io = Arc::clone(&self.host.io);
        let completion = Notify {
            parent,
            tx: self.tx.clone(),
            sent: false,
        };
        self.host.jobs.spawn(Box::new(move || {
            io.read(
                &path,
                Box::new(move |result| {
                    completion.send(result.and_then(|bytes| Page::decode(bytes, layout, 4, crc)));
                }),
            );
        }));
        true
    }

    /// Provides the samples for one resident patch. The borrow lasts until the cache mutates.
    pub fn patch(&self, key: TileKey) -> Option<Patch<'_>> {
        let Some(parent) = key.parent() else {
            return Some(self.asset.root(key.face()));
        };
        let State::Ready(page) = &self.pages.get(&parent)?.state else {
            return None;
        };
        let (x, y) = key.xy();
        let slot = (x % 2 + 2 * (y % 2)) as usize;
        Some(page.patch(key, slot, self.asset.layout()))
    }

    /// Observes cache usage without waiting for work to complete.
    pub fn report(&self) -> StreamReport {
        StreamReport {
            completed_reads: self.completed_reads,
            max_read_frames: self.max_read_frames,
            page_evictions: self.page_evictions,
            ready_pages: self.pages.len() - self.failed - self.pending,
            pending_pages: self.pending,
            failed_pages: self.failed,
            reserved_bytes: self.root_bytes + self.pages.len() * self.page_bytes,
        }
    }

    fn touch_path(&mut self, mut key: TileKey) {
        while let Some(parent) = key.parent() {
            if let Some(page) = self.pages.get_mut(&parent) {
                if page.path_pinned == self.frame {
                    break;
                }
                page.path_pinned = self.frame;
                page.last_use = self.frame;
            }
            key = parent;
        }
    }

    fn evict_one(&mut self) -> bool {
        let candidate = self
            .pages
            .iter()
            .filter(|(_, page)| {
                page.last_use < self.frame && !matches!(page.state, State::Pending { .. })
            })
            .min_by_key(|(key, page)| (page.last_use, *key))
            .map(|(&key, _)| key);
        let Some(page) = candidate.and_then(|key| self.pages.remove(&key)) else {
            return false;
        };
        self.failed -= usize::from(matches!(page.state, State::Failed { .. }));
        self.page_evictions += 1;
        true
    }
}

impl Source<TileKey> for StreamingElevation {
    fn roots(&self) -> &[TileKey] {
        self.asset.roots()
    }

    fn node(&self, key: TileKey) -> Option<Node> {
        let info = self.asset.info(key)?;
        let residency = match key.parent() {
            None => Residency::Ready,
            Some(parent) => match self.pages.get(&parent).map(|p| &p.state) {
                Some(State::Ready(_)) => Residency::Ready,
                Some(State::Pending { .. }) => Residency::Pending,
                Some(State::Failed { .. }) => Residency::Unavailable,
                None => Residency::Missing,
            },
        };
        let q = u64::from(self.asset.layout().quads());
        Some(Node {
            bounds: info.bounds,
            geometric_error: info.error_metres,
            cost: DrawCost {
                draws: 1,
                triangles: 2 * q * q,
            },
            residency,
        })
    }

    fn children(&self, key: TileKey) -> impl IntoIterator<Item = TileKey> {
        if self.asset.info(key).is_some_and(|tile| tile.has_children()) {
            key.children().into_iter().flatten()
        } else {
            None.into_iter().flatten()
        }
    }
}

/// Emits a failure even if the host discards the job or its read callback.
struct Notify {
    parent: TileKey,
    tx: mpsc::Sender<Completion>,
    sent: bool,
}

impl Notify {
    fn send(mut self, result: io::Result<Page>) {
        self.sent = true;
        let _ = self.tx.send((self.parent, result));
    }
}

impl Drop for Notify {
    fn drop(&mut self) {
        if !self.sent {
            let error = io::Error::new(
                io::ErrorKind::Interrupted,
                "host discarded terrain page work",
            );
            let _ = self.tx.send((self.parent, Err(error)));
        }
    }
}
