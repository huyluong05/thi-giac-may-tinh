from collections import Counter
from pathlib import Path
import logging
from asset_inventory.vision.cropper import AssetCropper
from asset_inventory.vision.deduplication import AssetDeduplicator
from asset_inventory.vision.detector import AssetDetector
from asset_inventory.config import IMAGE_EXTENSIONS

logger = logging.getLogger(__name__)


class InventoryLimitError(ValueError):
    """A caller-specified matching budget was exceeded."""


class UnionFind:
    """Cấu trúc dữ liệu Disjoint Set Union để nhóm các tài sản trùng lặp."""
    def __init__(self, n, sources=None):
        self.parent = list(range(n))
        self.sources = [{sources[i]} if sources is not None else set() for i in range(n)]
        self.sizes = [1] * n

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, i, j):
        root_i = self.find(i)
        root_j = self.find(j)
        if root_i != root_j:
            if self.sources[root_i] & self.sources[root_j]:
                return False
            if self.sizes[root_i] < self.sizes[root_j]:
                root_i, root_j = root_j, root_i
            self.parent[root_j] = root_i
            self.sources[root_i].update(self.sources[root_j])
            self.sizes[root_i] += self.sizes[root_j]
            return True
        return False


class InventorySystem:
    def __init__(self, model_path, confidence=0.25, imgsz=640, deduplicate=False, similarity_threshold=0.85, device=None, half=False, detector=None):
        """
        Khởi tạo hệ thống kiểm kê tài sản.
        - model_path: đường dẫn mô hình YOLO
        - confidence: ngưỡng tin cậy phát hiện
        - imgsz: kích thước ảnh suy luận (640 hoặc 960 cho ảnh hiện trường)
        - deduplicate: bật/tắt tự động khử trùng lặp qua nhiều góc ảnh
        - similarity_threshold: ngưỡng tương đồng ORB để coi là cùng 1 tài sản
        """
        self.detector = detector if detector is not None else AssetDetector(
            model_path=model_path,
            confidence=confidence,
            imgsz=imgsz, device=device, half=half
        )
        self.deduplicate = deduplicate
        self.cropper = AssetCropper(save_to_disk=False)
        self.deduplicator = AssetDeduplicator(similarity_threshold=similarity_threshold)

    def process_folder(self, folder_path, deduplicate=None, imgsz=None, conf=None, batch_size=1, retain_raw=False, on_image=None, iou=0.5, max_comparisons=None, detail=False):
        """
        Nhận diện và kiểm kê tất cả ảnh trong một thư mục.
        Hỗ trợ khử trùng lặp đa ảnh khi `deduplicate=True`.

        Trả về cấu trúc 100% tương thích ngược:
        {
            "number_of_images": int,
            "images": [...],
            "raw_counts": dict,
            "raw_total": int,
            "inventory_counts": dict,
            "inventory_total": int,
            "duplicates_removed": int
        }
        """
        folder_path = Path(folder_path)
        if not folder_path.is_dir():
            raise FileNotFoundError(f"Không tìm thấy thư mục: {folder_path}")

        extensions = IMAGE_EXTENSIONS
        images = [
            f for f in folder_path.iterdir()
            if f.is_file() and f.suffix.lower() in extensions
        ]
        images.sort()

        if not images:
            raise ValueError(f"Không tìm thấy ảnh trong: {folder_path}")

        run_dedup = self.deduplicate if deduplicate is None else deduplicate
        self.deduplicator.clear_cache()
        all_results = []
        total_counts = Counter()
        all_crops = []
        previous_counts = Counter()
        candidate_comparisons = 0

        logger.info("Processing inventory from %d images", len(images))

        options={"detail":True} if detail else {}
        results = self.detector.detect_many(images, batch_size=batch_size, conf=conf, imgsz=imgsz, iou=iou, retain_raw=True, **options)
        for index, (image_path, result) in enumerate(zip(images, results), start=1):
            logger.debug("Image %d/%d: %s", index, len(images), image_path.name)
            all_results.append(result)

            for class_name, count in result["counts"].items():
                total_counts[class_name] += count

            logger.debug("Detected %d objects", result["total"])

            if run_dedup and result["total"] > 0:
                if max_comparisons is not None:
                    candidate_comparisons += sum(count * previous_counts[name] for name, count in result["counts"].items())
                    if candidate_comparisons > max_comparisons:
                        self.deduplicator.clear_cache()
                        raise InventoryLimitError("Too many candidate matches; use fewer images or disable deduplication")
                    previous_counts.update(result["counts"])
                crops = self.cropper.crop_detections(result, save_to_disk=False)
                # Matching only needs compact ORB features, not all full-size crops.
                for crop in crops:
                    crop["_features"] = self.deduplicator._extract_features(crop)
                    crop.pop("crop_image", None)
                all_crops.extend(crops)
                self.deduplicator.clear_cache()
            if on_image is not None:
                on_image(result)
            if not retain_raw:
                result.pop("_raw_result", None)

        raw_total = sum(total_counts.values())

        # Nếu không bật deduplication, trả về kết quả raw như cũ
        if not run_dedup or len(all_crops) <= 1:
            return {
                "number_of_images": len(images),
                "images": all_results,
                "raw_counts": dict(total_counts),
                "raw_total": raw_total,
                "inventory_counts": dict(total_counts),
                "inventory_total": raw_total,
                "duplicates_removed": 0
            }

        # Khử trùng lặp đa ảnh (Multi-image Deduplication)
        logger.info("Matching detections across source images")

        num_assets = len(all_crops)
        uf = UnionFind(num_assets, [crop["source_image"] for crop in all_crops])
        duplicates_count = 0

        # Phân nhóm theo class để chỉ so sánh cùng class
        by_class = {}
        for idx, crop in enumerate(all_crops):
            by_class.setdefault(crop["class_name"], []).append(idx)

        for class_name, indices in by_class.items():
            for i in range(len(indices)):
                idx1 = indices[i]
                asset1 = all_crops[idx1]
                for j in range(i + 1, len(indices)):
                    idx2 = indices[j]
                    asset2 = all_crops[idx2]

                    # Không gộp vật thể trong cùng 1 ảnh
                    if uf.find(idx1) == uf.find(idx2) or uf.sources[uf.find(idx1)] & uf.sources[uf.find(idx2)]:
                        continue

                    is_dup, score = self.deduplicator.is_duplicate(asset1, asset2)
                    if is_dup:
                        if uf.union(idx1, idx2):
                            duplicates_count += 1
                            logger.debug("Matched %s (%.1f%%): %s / %s", class_name, score * 100,
                                         Path(asset1["source_image"]).name, Path(asset2["source_image"]).name)

        # Đếm số lượng tài sản độc nhất sau khi nhóm
        self.deduplicator.clear_cache()
        unique_groups = set()
        # Failed/degenerate crops still count as detections, never silently disappear.
        inventory_counts = Counter(total_counts)
        inventory_counts.subtract(crop["class_name"] for crop in all_crops)
        for idx, crop in enumerate(all_crops):
            root_id = uf.find(idx)
            if root_id not in unique_groups:
                unique_groups.add(root_id)
                inventory_counts[crop["class_name"]] += 1

        # Đảm bảo tất cả các class đều xuất hiện trong inventory_counts
        final_inventory = {}
        for class_name in self.detector.model.names.values():
            final_inventory[class_name] = inventory_counts[class_name]

        inventory_total = sum(final_inventory.values())

        logger.info("Inventory raw=%d removed=%d unique=%d", raw_total, duplicates_count, inventory_total)

        return {
            "number_of_images": len(images),
            "images": all_results,
            "raw_counts": dict(total_counts),
            "raw_total": raw_total,
            "inventory_counts": final_inventory,
            "inventory_total": inventory_total,
            "duplicates_removed": duplicates_count
        }
