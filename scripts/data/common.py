"""Compatibility entry points for existing dataset and training scripts."""

from asset_inventory.learning.dataset_io import (
    count_class_images, label_path, load_splits, parse_labels, sha256, source_group, split_fingerprint,
)

__all__ = ["count_class_images", "label_path", "load_splits", "parse_labels", "sha256", "source_group",
           "split_fingerprint"]
