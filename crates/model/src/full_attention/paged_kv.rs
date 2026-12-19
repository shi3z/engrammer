//! Paged KV store for the full-attention layers: a fixed pool of physical pages, a per-sequence logical page table,
//! reference counts for copy-on-write sharing, page eviction, and byte-exact page export and import.
//!
//! Layout. A physical page holds `page_size` consecutive logical token positions for every full-attention layer.
//! Its floats are ordered [layer][slot][field], where a slot is one token of one layer and its fields are
//!   K        n_kv_head * head_dim   key after k_norm and RoPE
//!   V        n_kv_head * head_dim   value (no RoPE)
//!   IdxRaw   idx_dim                indexer key before pooling (k_proj output)
//!   IdxPool  idx_dim                pooled indexer key of the block that ends at this slot (meaningful only there)
//!
//! Positions. The logical token position `pos` is the index in the sequence, used for RoPE and for every mask.
//! Logical page `pos / page_size` maps to a physical page through the page table, `pos % page_size` is the slot.
//! A page is never reused while its reference count is above zero. Writes go through `PageTable::prepare_write`,
//! which copies a page that is shared (copy-on-write) before it is written.
//!
//! Ownership. `PagePool` and `PageTable` do not release anything on drop: a table must be given back with
//! `PageTable::evict_all` (or its pages are leaked from the pool), which keeps the pool the only owner of storage.

use std::fmt;
use std::ops::Range;

/// Page sizes accepted by the store (tokens per physical page).
pub const SUPPORTED_PAGE_SIZES: [usize; 4] = [16, 32, 64, 128];

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KvError {
    BadConfig(String),
    OutOfPages { needed: usize, free: usize },
    InvalidPage(u32),
    /// A page's reference count was already zero when it was released.
    RefUnderflow(u32),
    /// The logical page was evicted and cannot be read or written.
    Evicted(usize),
    OutOfRange { pos: usize, len: usize },
    PositionMismatch { expected: usize, got: usize },
    BadImport { expected: usize, got: usize },
}

impl fmt::Display for KvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            KvError::BadConfig(s) => write!(f, "bad KV configuration: {s}"),
            KvError::OutOfPages { needed, free } => write!(f, "out of pages: need {needed}, {free} free"),
            KvError::InvalidPage(p) => write!(f, "invalid or unallocated physical page {p}"),
            KvError::RefUnderflow(p) => write!(f, "release of unreferenced physical page {p}"),
            KvError::Evicted(lp) => write!(f, "logical page {lp} was evicted"),
            KvError::OutOfRange { pos, len } => write!(f, "position {pos} outside [0, {len})"),
            KvError::PositionMismatch { expected, got } => {
                write!(f, "sequence positions must be contiguous: expected start {expected}, got {got}")
            }
            KvError::BadImport { expected, got } => write!(f, "page import: {got} bytes, expected {expected}"),
        }
    }
}

impl std::error::Error for KvError {}

/// One field of a slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Field {
    K,
    V,
    IdxRaw,
    IdxPool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagedKvConfig {
    pub page_size: usize,
    pub n_layers: usize,
    pub n_kv_head: usize,
    pub head_dim: usize,
    /// Indexer key width; 0 when the store holds no indexer keys.
    pub idx_dim: usize,
}

impl PagedKvConfig {
    pub fn new(page_size: usize, n_layers: usize, n_kv_head: usize, head_dim: usize, idx_dim: usize) -> Result<Self, KvError> {
        if !SUPPORTED_PAGE_SIZES.contains(&page_size) {
            return Err(KvError::BadConfig(format!("page size {page_size} not in {SUPPORTED_PAGE_SIZES:?}")));
        }
        if n_layers == 0 || n_kv_head == 0 || head_dim == 0 {
            return Err(KvError::BadConfig("layers, KV heads and head dim must be positive".into()));
        }
        Ok(Self { page_size, n_layers, n_kv_head, head_dim, idx_dim })
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv_head * self.head_dim
    }

    pub fn slot_floats(&self) -> usize {
        2 * self.kv_dim() + 2 * self.idx_dim
    }

    pub fn page_floats(&self) -> usize {
        self.n_layers * self.page_size * self.slot_floats()
    }

    pub fn page_bytes(&self) -> usize {
        4 * self.page_floats()
    }

    /// Range of a field inside a slot.
    pub fn field(&self, f: Field) -> Range<usize> {
        let kv = self.kv_dim();
        let ix = self.idx_dim;
        match f {
            Field::K => 0..kv,
            Field::V => kv..2 * kv,
            Field::IdxRaw => 2 * kv..2 * kv + ix,
            Field::IdxPool => 2 * kv + ix..2 * kv + 2 * ix,
        }
    }
}

/// Fixed-capacity pool of physical pages with reference counts. Host memory for now.
pub struct PagePool {
    cfg: PagedKvConfig,
    capacity: usize,
    data: Vec<f32>,
    refs: Vec<u32>,
    /// Stack of free physical pages; the last entry is handed out first.
    free: Vec<u32>,
}

impl PagePool {
    pub fn new(cfg: PagedKvConfig, capacity: usize) -> Self {
        // lowest id on top, so a fresh pool hands out pages 0, 1, 2, ...
        let free: Vec<u32> = (0..capacity as u32).rev().collect();
        Self { cfg, capacity, data: vec![0.0; capacity * cfg.page_floats()], refs: vec![0; capacity], free }
    }

    pub fn config(&self) -> &PagedKvConfig {
        &self.cfg
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn n_free(&self) -> usize {
        self.free.len()
    }

    pub fn refcount(&self, p: u32) -> Result<u32, KvError> {
        Ok(self.refs[self.live_index(p)?])
    }

    fn index(&self, p: u32) -> Result<usize, KvError> {
        if (p as usize) < self.capacity { Ok(p as usize) } else { Err(KvError::InvalidPage(p)) }
    }

    fn live_index(&self, p: u32) -> Result<usize, KvError> {
        let i = self.index(p)?;
        if self.refs[i] == 0 { Err(KvError::InvalidPage(p)) } else { Ok(i) }
    }

    /// Take a free page, zeroed, with reference count 1.
    pub fn alloc(&mut self) -> Result<u32, KvError> {
        let p = self.free.pop().ok_or(KvError::OutOfPages { needed: 1, free: 0 })?;
        self.refs[p as usize] = 1;
        let pf = self.cfg.page_floats();
        self.data[p as usize * pf..(p as usize + 1) * pf].fill(0.0);
        Ok(p)
    }

    /// Add one reference to an allocated page (sharing).
    pub fn retain(&mut self, p: u32) -> Result<(), KvError> {
        let i = self.live_index(p)?;
        self.refs[i] += 1;
        Ok(())
    }

    /// Drop one reference; the page returns to the free list when the count reaches zero (eviction of storage).
    pub fn release(&mut self, p: u32) -> Result<(), KvError> {
        let i = self.index(p)?;
        if self.refs[i] == 0 {
            return Err(KvError::RefUnderflow(p));
        }
        self.refs[i] -= 1;
        if self.refs[i] == 0 {
            self.free.push(p);
        }
        Ok(())
    }

    /// All floats of an allocated page.
    pub fn page(&self, p: u32) -> Result<&[f32], KvError> {
        let i = self.live_index(p)?;
        let pf = self.cfg.page_floats();
        Ok(&self.data[i * pf..(i + 1) * pf])
    }

    fn slot_range(&self, layer: usize, slot: usize) -> Range<usize> {
        assert!(layer < self.cfg.n_layers && slot < self.cfg.page_size, "slot index out of range");
        let sf = self.cfg.slot_floats();
        let base = (layer * self.cfg.page_size + slot) * sf;
        base..base + sf
    }

    /// One slot (all fields) of one layer in an allocated page.
    pub fn slot(&self, p: u32, layer: usize, slot: usize) -> Result<&[f32], KvError> {
        let i = self.live_index(p)?;
        let r = self.slot_range(layer, slot);
        let pf = self.cfg.page_floats();
        Ok(&self.data[i * pf + r.start..i * pf + r.end])
    }

    pub fn slot_mut(&mut self, p: u32, layer: usize, slot: usize) -> Result<&mut [f32], KvError> {
        let i = self.live_index(p)?;
        let r = self.slot_range(layer, slot);
        let pf = self.cfg.page_floats();
        Ok(&mut self.data[i * pf + r.start..i * pf + r.end])
    }

    /// Copy all floats of `src` into `dst` (both allocated, distinct).
    pub fn copy_page(&mut self, src: u32, dst: u32) -> Result<(), KvError> {
        let s = self.live_index(src)?;
        let d = self.live_index(dst)?;
        if s == d {
            return Ok(());
        }
        let pf = self.cfg.page_floats();
        self.data.copy_within(s * pf..(s + 1) * pf, d * pf);
        Ok(())
    }

    /// Serialize an allocated page to little-endian f32 bytes (bit patterns preserved).
    pub fn export_page(&self, p: u32) -> Result<Vec<u8>, KvError> {
        let mut out = Vec::with_capacity(self.cfg.page_bytes());
        for v in self.page(p)? {
            out.extend_from_slice(&v.to_le_bytes());
        }
        Ok(out)
    }

    /// Import exported bytes into any free physical page and return that page.
    pub fn import_page(&mut self, bytes: &[u8]) -> Result<u32, KvError> {
        if bytes.len() != self.cfg.page_bytes() {
            return Err(KvError::BadImport { expected: self.cfg.page_bytes(), got: bytes.len() });
        }
        let p = self.alloc()?;
        let i = p as usize;
        let pf = self.cfg.page_floats();
        for (dst, c) in self.data[i * pf..(i + 1) * pf].iter_mut().zip(bytes.chunks_exact(4)) {
            *dst = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
        Ok(p)
    }
}

/// Logical page id -> physical page for one sequence. `None` marks an evicted logical page.
/// The table owns one reference on each of its physical pages. It is not `Clone`: use `fork`.
#[derive(Debug, PartialEq, Eq)]
pub struct PageTable {
    page_size: usize,
    pages: Vec<Option<u32>>,
    len: usize,
}

impl PageTable {
    pub fn new(page_size: usize) -> Result<Self, KvError> {
        if !SUPPORTED_PAGE_SIZES.contains(&page_size) {
            return Err(KvError::BadConfig(format!("page size {page_size} not in {SUPPORTED_PAGE_SIZES:?}")));
        }
        Ok(Self { page_size, pages: Vec::new(), len: 0 })
    }

    /// Table over pages that the caller already owns (e.g. pages just imported), covering `len` positions.
    pub fn from_pages(page_size: usize, pages: &[u32], len: usize) -> Result<Self, KvError> {
        let mut t = Self::new(page_size)?;
        if pages.len() != len.div_ceil(page_size) {
            return Err(KvError::BadConfig(format!("{} pages cannot hold {len} tokens", pages.len())));
        }
        t.pages = pages.iter().map(|&p| Some(p)).collect();
        t.len = len;
        Ok(t)
    }

    pub fn page_size(&self) -> usize {
        self.page_size
    }

    /// Number of logical positions in use.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn n_logical_pages(&self) -> usize {
        self.pages.len()
    }

    pub fn physical(&self, lp: usize) -> Option<u32> {
        self.pages.get(lp).copied().flatten()
    }

    /// Physical page and slot of a logical position; `None` past the end or on an evicted page.
    pub fn locate(&self, pos: usize) -> Option<(u32, usize)> {
        if pos >= self.len {
            return None;
        }
        let p = self.physical(pos / self.page_size)?;
        Some((p, pos % self.page_size))
    }

    /// Extend the sequence to `new_len` positions, allocating the pages they need. All-or-nothing.
    pub fn reserve(&mut self, pool: &mut PagePool, new_len: usize) -> Result<(), KvError> {
        if new_len <= self.len {
            return Ok(());
        }
        let need = new_len.div_ceil(self.page_size);
        let n_new = need.saturating_sub(self.pages.len());
        if n_new > pool.n_free() {
            return Err(KvError::OutOfPages { needed: n_new, free: pool.n_free() });
        }
        for _ in 0..n_new {
            let p = pool.alloc()?;
            self.pages.push(Some(p));
        }
        self.len = new_len;
        Ok(())
    }

    /// Make positions [start, end) writable: pages must be resident and privately owned. Shared pages are copied
    /// (copy-on-write) to fresh pages. All-or-nothing: nothing changes if the pool cannot supply the copies.
    pub fn prepare_write(&mut self, pool: &mut PagePool, start: usize, end: usize) -> Result<(), KvError> {
        if end > self.len {
            return Err(KvError::OutOfRange { pos: end, len: self.len });
        }
        if start >= end {
            return Ok(());
        }
        let (lp0, lp1) = (start / self.page_size, (end - 1) / self.page_size);
        let mut n_copy = 0;
        for lp in lp0..=lp1 {
            let p = self.pages[lp].ok_or(KvError::Evicted(lp))?;
            if pool.refcount(p)? > 1 {
                n_copy += 1;
            }
        }
        if n_copy > pool.n_free() {
            return Err(KvError::OutOfPages { needed: n_copy, free: pool.n_free() });
        }
        for lp in lp0..=lp1 {
            let p = self.pages[lp].expect("checked above");
            if pool.refcount(p)? > 1 {
                let q = pool.alloc()?;
                pool.copy_page(p, q)?;
                pool.release(p)?;
                self.pages[lp] = Some(q);
            }
        }
        Ok(())
    }

    /// A second table sharing every resident page (copy-on-write on the first write to either side).
    pub fn fork(&self, pool: &mut PagePool) -> Result<PageTable, KvError> {
        let mut pages = Vec::with_capacity(self.pages.len());
        for &entry in &self.pages {
            if let Some(p) = entry {
                pool.retain(p)?;
            }
            pages.push(entry);
        }
        Ok(PageTable { page_size: self.page_size, pages, len: self.len })
    }

    /// Evict one logical page: its positions become invisible to attention. Its storage is freed unless shared.
    pub fn evict_page(&mut self, pool: &mut PagePool, lp: usize) -> Result<(), KvError> {
        match self.pages.get(lp) {
            None => Err(KvError::OutOfRange { pos: lp * self.page_size, len: self.len }),
            Some(None) => Err(KvError::Evicted(lp)),
            Some(Some(p)) => {
                let p = *p;
                pool.release(p)?;
                self.pages[lp] = None;
                Ok(())
            }
        }
    }

    /// Release every page of the sequence and forget it.
    pub fn evict_all(&mut self, pool: &mut PagePool) -> Result<(), KvError> {
        for entry in self.pages.drain(..) {
            if let Some(p) = entry {
                pool.release(p)?;
            }
        }
        self.len = 0;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(page_size: usize) -> PagedKvConfig {
        PagedKvConfig::new(page_size, 2, 2, 4, 3).unwrap()
    }

    #[test]
    fn config_validates_page_size_and_layout() {
        for ps in [16, 32, 64, 128] {
            assert!(PagedKvConfig::new(ps, 1, 1, 1, 0).is_ok());
        }
        for ps in [0, 8, 20, 256] {
            assert!(matches!(PagedKvConfig::new(ps, 1, 1, 1, 0), Err(KvError::BadConfig(_))));
            assert!(PageTable::new(ps).is_err());
        }
        let c = cfg(16);
        assert_eq!(c.slot_floats(), 2 * 8 + 2 * 3);
        assert_eq!(c.page_floats(), 2 * 16 * (16 + 6));
        assert_eq!(c.field(Field::V), 8..16);
        assert_eq!(c.field(Field::IdxPool), 19..22);
    }

    #[test]
    fn alloc_release_and_exhaustion() {
        let mut pool = PagePool::new(cfg(16), 3);
        let a = pool.alloc().unwrap();
        let b = pool.alloc().unwrap();
        let c = pool.alloc().unwrap();
        assert_eq!((a, b, c), (0, 1, 2));
        assert_eq!(pool.alloc(), Err(KvError::OutOfPages { needed: 1, free: 0 }));
        pool.release(b).unwrap();
        assert_eq!(pool.n_free(), 1);
        assert_eq!(pool.refcount(b), Err(KvError::InvalidPage(b)));
        assert_eq!(pool.alloc().unwrap(), b);
        assert_eq!(pool.release(9), Err(KvError::InvalidPage(9)));
    }

    #[test]
    fn refcount_underflow_is_an_error() {
        let mut pool = PagePool::new(cfg(16), 1);
        let p = pool.alloc().unwrap();
        pool.retain(p).unwrap();
        pool.release(p).unwrap();
        pool.release(p).unwrap();
        assert_eq!(pool.n_free(), 1);
        assert_eq!(pool.release(p), Err(KvError::RefUnderflow(p)));
    }

    #[test]
    fn reserve_maps_positions_to_pages() {
        let mut pool = PagePool::new(cfg(16), 8);
        let mut t = PageTable::new(16).unwrap();
        t.reserve(&mut pool, 33).unwrap();
        assert_eq!(t.len(), 33);
        assert_eq!(t.n_logical_pages(), 3);
        let (p0, s0) = t.locate(0).unwrap();
        let (p2, s2) = t.locate(32).unwrap();
        assert_eq!((s0, s2), (0, 0));
        assert_ne!(p0, p2);
        assert_eq!(t.locate(15).unwrap(), (p0, 15));
        assert_eq!(t.locate(16).unwrap().1, 0);
        assert_eq!(t.locate(33), None);
        assert_eq!(pool.n_free(), 5);
        t.reserve(&mut pool, 40).unwrap();
        assert_eq!(pool.n_free(), 5);
        t.evict_all(&mut pool).unwrap();
        assert_eq!(pool.n_free(), 8);
    }

    #[test]
    fn reserve_is_all_or_nothing() {
        let mut pool = PagePool::new(cfg(16), 2);
        let mut t = PageTable::new(16).unwrap();
        assert_eq!(t.reserve(&mut pool, 40), Err(KvError::OutOfPages { needed: 3, free: 2 }));
        assert_eq!(t.len(), 0);
        assert_eq!(pool.n_free(), 2);
    }

    #[test]
    fn fork_shares_then_copy_on_write_isolates() {
        let mut pool = PagePool::new(cfg(16), 4);
        let mut a = PageTable::new(16).unwrap();
        a.reserve(&mut pool, 10).unwrap();
        let pa = a.physical(0).unwrap();
        pool.slot_mut(pa, 1, 3).unwrap().fill(7.0);

        let mut b = a.fork(&mut pool).unwrap();
        assert_eq!(pool.refcount(pa).unwrap(), 2);
        assert_eq!(b.physical(0), Some(pa));

        b.prepare_write(&mut pool, 3, 4).unwrap();
        let pb = b.physical(0).unwrap();
        assert_ne!(pa, pb);
        assert_eq!(pool.refcount(pa).unwrap(), 1);
        assert_eq!(pool.refcount(pb).unwrap(), 1);
        assert!(pool.slot(pb, 1, 3).unwrap().iter().all(|&v| v == 7.0));
        pool.slot_mut(pb, 1, 3).unwrap().fill(-1.0);
        assert!(pool.slot(pa, 1, 3).unwrap().iter().all(|&v| v == 7.0));

        b.evict_all(&mut pool).unwrap();
        assert_eq!(pool.refcount(pa).unwrap(), 1);
        a.evict_all(&mut pool).unwrap();
        assert_eq!(pool.n_free(), 4);
    }

    #[test]
    fn copy_on_write_failure_leaves_table_unchanged() {
        let mut pool = PagePool::new(cfg(16), 2);
        let mut a = PageTable::new(16).unwrap();
        a.reserve(&mut pool, 16).unwrap();
        let mut b = a.fork(&mut pool).unwrap();
        pool.alloc().unwrap(); // exhaust the pool
        let before = pool.n_free();
        assert!(matches!(b.prepare_write(&mut pool, 0, 1), Err(KvError::OutOfPages { .. })));
        assert_eq!(b.physical(0), a.physical(0));
        assert_eq!(pool.n_free(), before);
    }

    #[test]
    fn evicted_page_hides_positions_and_refuses_writes() {
        let mut pool = PagePool::new(cfg(16), 4);
        let mut t = PageTable::new(16).unwrap();
        t.reserve(&mut pool, 32).unwrap();
        t.evict_page(&mut pool, 0).unwrap();
        assert_eq!(t.locate(5), None);
        assert!(t.locate(20).is_some());
        assert_eq!(pool.n_free(), 3);
        assert_eq!(t.prepare_write(&mut pool, 0, 4), Err(KvError::Evicted(0)));
        assert_eq!(t.evict_page(&mut pool, 0), Err(KvError::Evicted(0)));
        assert_eq!(t.evict_page(&mut pool, 9), Err(KvError::OutOfRange { pos: 144, len: 32 }));
    }

    #[test]
    fn export_import_round_trip_is_bit_identical() {
        let c = cfg(16);
        let mut a = PagePool::new(c, 2);
        let p = a.alloc().unwrap();
        let specials = [f32::NAN, -0.0, f32::MIN_POSITIVE / 2.0, f32::INFINITY, 1.0e-40, -3.25];
        {
            let page = a.slot_mut(p, 1, 15).unwrap();
            for (i, v) in page.iter_mut().enumerate() {
                *v = specials[i % specials.len()] * (1.0 + i as f32 * 0.0001);
            }
        }
        let bytes = a.export_page(p).unwrap();
        assert_eq!(bytes.len(), c.page_bytes());

        let mut b = PagePool::new(c, 3);
        let _skip = b.alloc().unwrap();
        let q = b.import_page(&bytes).unwrap();
        assert_ne!(q, p);
        let orig: Vec<u32> = a.page(p).unwrap().iter().map(|v| v.to_bits()).collect();
        let back: Vec<u32> = b.page(q).unwrap().iter().map(|v| v.to_bits()).collect();
        assert_eq!(orig, back);
        assert_eq!(b.export_page(q).unwrap(), bytes);
        assert_eq!(b.import_page(&bytes[1..]), Err(KvError::BadImport { expected: c.page_bytes(), got: c.page_bytes() - 1 }));
    }

    #[test]
    fn copy_page_and_from_pages() {
        let c = cfg(16);
        let mut pool = PagePool::new(c, 3);
        let a = pool.alloc().unwrap();
        let b = pool.alloc().unwrap();
        pool.slot_mut(a, 0, 0).unwrap()[0] = 42.0;
        pool.copy_page(a, b).unwrap();
        assert_eq!(pool.slot(b, 0, 0).unwrap()[0], 42.0);
        let t = PageTable::from_pages(16, &[a, b], 20).unwrap();
        assert_eq!(t.locate(17), Some((b, 1)));
        assert!(PageTable::from_pages(16, &[a], 20).is_err());
    }
}
