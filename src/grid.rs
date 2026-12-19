//! Uniform bucket grid over the arena's bounding square, updated incrementally.
//!
//! Neither food nor body points move once placed (a snake only adds points at its
//! head and drops them at its tail), so per-tick cost is proportional to what
//! changed, not to the size of the world.

use crate::math::Vec2;

pub trait Positioned: Copy {
    fn pos(&self) -> Vec2;
}

#[derive(Clone, Debug)]
pub struct BucketGrid<T> {
    origin: f32,
    inv_cell: f32,
    n: usize,
    cells: Vec<Vec<T>>,
    len: usize,
}

impl<T: Positioned> BucketGrid<T> {
    /// Covers [-half_extent, half_extent]^2. Out-of-range points clamp to border cells.
    pub fn new(half_extent: f32, cell: f32) -> Self {
        let n = ((2.0 * half_extent / cell).ceil() as usize).max(1);
        BucketGrid {
            origin: -half_extent,
            inv_cell: 1.0 / cell,
            n,
            cells: (0..n * n).map(|_| Vec::new()).collect(),
            len: 0,
        }
    }

    #[inline]
    fn coord(&self, v: f32) -> usize {
        let c = ((v - self.origin) * self.inv_cell).floor();
        (c.max(0.0) as usize).min(self.n - 1)
    }

    #[inline]
    fn cell_index(&self, p: Vec2) -> usize {
        self.coord(p.y) * self.n + self.coord(p.x)
    }

    #[inline]
    fn cell_range(&self, center: Vec2, radius: f32) -> (usize, usize, usize, usize) {
        (
            self.coord(center.x - radius),
            self.coord(center.x + radius),
            self.coord(center.y - radius),
            self.coord(center.y + radius),
        )
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn clear(&mut self) {
        for c in &mut self.cells {
            c.clear();
        }
        self.len = 0;
    }

    #[inline]
    pub fn insert(&mut self, item: T) {
        let c = self.cell_index(item.pos());
        self.cells[c].push(item);
        self.len += 1;
    }

    /// Remove the first item in `pos`'s cell matching `pred`. Returns whether one was found.
    #[inline]
    pub fn remove(&mut self, pos: Vec2, pred: impl FnMut(&T) -> bool) -> bool {
        let c = self.cell_index(pos);
        let cell = &mut self.cells[c];
        if let Some(k) = cell.iter().position(pred) {
            cell.swap_remove(k);
            self.len -= 1;
            true
        } else {
            false
        }
    }

    /// Visit every item in cells overlapping the square of half-size `radius` around
    /// `center`. Callers do their own exact distance test.
    #[inline]
    pub fn query(&self, center: Vec2, radius: f32, mut f: impl FnMut(&T)) {
        let (x0, x1, y0, y1) = self.cell_range(center, radius);
        for cy in y0..=y1 {
            for cell in &self.cells[cy * self.n + x0..=cy * self.n + x1] {
                for it in cell {
                    f(it);
                }
            }
        }
    }

    /// Like `query`, but stops as soon as `f` returns true. Returns whether it stopped early.
    #[inline]
    pub fn any(&self, center: Vec2, radius: f32, mut f: impl FnMut(&T) -> bool) -> bool {
        let (x0, x1, y0, y1) = self.cell_range(center, radius);
        for cy in y0..=y1 {
            for cell in &self.cells[cy * self.n + x0..=cy * self.n + x1] {
                if cell.iter().any(&mut f) {
                    return true;
                }
            }
        }
        false
    }

    /// Keep only items near `center` for which `keep` returns true. Returns how many were removed.
    #[inline]
    pub fn retain_near(&mut self, center: Vec2, radius: f32, mut keep: impl FnMut(&T) -> bool) -> usize {
        let (x0, x1, y0, y1) = self.cell_range(center, radius);
        let mut removed = 0;
        for cy in y0..=y1 {
            for cell in &mut self.cells[cy * self.n + x0..=cy * self.n + x1] {
                let before = cell.len();
                cell.retain(&mut keep);
                removed += before - cell.len();
            }
        }
        self.len -= removed;
        removed
    }

    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.cells.iter().flatten()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq)]
    struct P(Vec2, u32);
    impl Positioned for P {
        fn pos(&self) -> Vec2 {
            self.0
        }
    }

    fn points() -> Vec<P> {
        (0..200)
            .map(|i| P(Vec2::new((i as f32) - 100.0, ((i * 7) % 200) as f32 - 100.0), i))
            .collect()
    }

    #[test]
    fn query_finds_items_in_range_only() {
        let mut g = BucketGrid::new(100.0, 10.0);
        let items = points();
        for p in &items {
            g.insert(*p);
        }
        assert_eq!(g.len(), 200);
        let (c, r) = (Vec2::new(5.0, -3.0), 17.0);
        let mut found = Vec::new();
        g.query(c, r, |it| {
            if it.0.dist_sq(c) <= r * r {
                found.push(it.1)
            }
        });
        found.sort();
        let mut expected: Vec<u32> = items.iter().filter(|it| it.0.dist_sq(c) <= r * r).map(|it| it.1).collect();
        expected.sort();
        assert_eq!(found, expected);
    }

    #[test]
    fn remove_and_retain_keep_len_in_sync() {
        let mut g = BucketGrid::new(100.0, 10.0);
        let items = points();
        for p in &items {
            g.insert(*p);
        }
        assert!(g.remove(items[3].0, |it| it.1 == 3));
        assert!(!g.remove(items[3].0, |it| it.1 == 3));
        assert_eq!(g.len(), 199);
        let removed = g.retain_near(Vec2::ZERO, 30.0, |it| it.0.len() > 30.0);
        assert_eq!(g.len(), 199 - removed);
        assert_eq!(g.iter().count(), g.len());
        assert!(g.iter().all(|it| it.0.len() > 30.0 || it.1 == 3));
    }
}
