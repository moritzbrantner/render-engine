//! First-fit allocation in shared mesh, particle and irradiance volume buffers.

use std::{collections::VecDeque, ops::Range};

/// Free ranges, sorted and never touching.
pub(crate) struct FreeRanges(VecDeque<Range<u32>>);

impl FreeRanges {
    pub(crate) fn new(capacity: u32) -> Self {
        let all = Some(0..capacity).filter(|r| !r.is_empty());
        Self(all.into_iter().collect())
    }

    /// The first free range that fits `len`, taken from its start.
    pub(crate) fn take(&mut self, len: u32) -> Option<u32> {
        self.take_counted(len, &mut 0)
    }

    /// As `take`, counting the free ranges examined by first fit.
    pub(crate) fn take_counted(&mut self, len: u32, probes: &mut u64) -> Option<u32> {
        if len == 0 {
            return Some(0);
        }
        let i = self.0.iter().position(|r| {
            *probes += 1;
            r.len() as u32 >= len
        })?;
        let start = self.0[i].start;
        self.0[i].start += len;
        if self.0[i].is_empty() {
            self.0.remove(i);
        }
        Some(start)
    }

    pub(crate) fn give(&mut self, range: Range<u32>) {
        if range.is_empty() {
            return;
        }
        let i = self.0.partition_point(|r| r.start < range.start);
        self.0.insert(i, range);
        // Join it with its neighbours where they touch.
        if i + 1 < self.0.len() && self.0[i].end == self.0[i + 1].start {
            self.0[i].end = self.0.remove(i + 1).unwrap().end;
        }
        if i > 0 && self.0[i - 1].end == self.0[i].start {
            self.0[i - 1].end = self.0.remove(i).unwrap().end;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn free_ranges_are_taken_first_fit_and_joined_when_given_back() {
        let mut free = FreeRanges::new(100);
        assert_eq!(free.take(10), Some(0));
        assert_eq!(free.take(20), Some(10));
        assert_eq!(free.take(30), Some(30));
        assert_eq!(free.0, vec![60..100]);
        free.give(10..30);
        assert_eq!(free.take(50), None);
        assert_eq!(free.take(15), Some(10));
        free.give(0..10);
        free.give(30..60);
        assert_eq!(free.0, vec![0..10, 25..100]);
        free.give(10..25);
        assert_eq!(free.0, vec![0..100]);
    }
}
