use std::collections::{BTreeMap, VecDeque};

use crate::traits;

/// Releases items in timeline order, even if callers enqueue them out of order.
pub struct ReleaseQueue<T> {
    // A separate FIFO per signal value preserves the order of dependent releases.
    by_release_value: BTreeMap<u64, VecDeque<T>>,
}

impl<T> Default for ReleaseQueue<T> {
    fn default() -> Self {
        Self {
            by_release_value: BTreeMap::new(),
        }
    }
}

impl<T: Send> traits::ReleaseQueue<T> for ReleaseQueue<T> {
    fn enqueue(&mut self, release_value: u64, item: T) {
        self.by_release_value.entry(release_value).or_default().push_back(item);
    }

    fn pop_completed(&mut self, completed_value: u64) -> Option<T> {
        let mut earliest = self.by_release_value.first_entry()?;
        if *earliest.key() > completed_value {
            return None;
        }
        let item = earliest.get_mut().pop_front();
        if earliest.get().is_empty() {
            earliest.remove();
        }
        item
    }
}

#[cfg(test)]
mod tests {
    use super::ReleaseQueue;
    use crate::traits::ReleaseQueue as _;

    #[test]
    fn release_only_ready_items_in_dependency_order() {
        let mut queue = ReleaseQueue::default();
        queue.enqueue(8, "memory");
        queue.enqueue(5, "view");
        queue.enqueue(5, "image");
        assert_eq!(queue.pop_completed(4), None);
        assert_eq!(queue.pop_completed(5), Some("view"));
        assert_eq!(queue.pop_completed(7), Some("image"));
        assert_eq!(queue.pop_completed(7), None);
        assert_eq!(queue.pop_completed(8), Some("memory"));
        assert_eq!(queue.pop_completed(u64::MAX), None);
    }
}
