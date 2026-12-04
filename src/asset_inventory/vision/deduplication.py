from pathlib import Path
from collections import OrderedDict
import cv2
import numpy as np
from asset_inventory.vision.cropper import read_image_safe as read_color_image


def read_image_safe(image_path):
    """
    Đọc ảnh an toàn trên Windows hỗ trợ cả đường dẫn có ký tự Unicode / tiếng Việt.
    """
    image = read_color_image(image_path)
    # Match the in-memory BGR -> gray conversion exactly.
    return None if image is None else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


class AssetDeduplicator:
    def __init__(self, similarity_threshold=0.90, nfeatures=1000, max_cache_size=2048, min_matches=8):
        """
        similarity_threshold:
        Ngưỡng để xem hai crop có phải cùng một tài sản hay không.
        Giá trị càng cao -> càng khó bị gộp nhầm.
        """
        if not 0 <= similarity_threshold <= 1 or nfeatures < 1 or max_cache_size < 1 or min_matches < 1:
            raise ValueError("Invalid similarity threshold, feature count, or cache size")
        self.similarity_threshold = similarity_threshold
        self.max_cache_size = max_cache_size
        self.min_matches = min_matches
        self.nfeatures = nfeatures

        # ORB dùng để tìm đặc trưng cục bộ của ảnh
        self.orb = cv2.ORB_create(nfeatures=self.nfeatures)

        # Matcher cho descriptor ORB
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

        # Cache đặc trưng: identifier -> (keypoints, descriptors)
        # Giảm độ phức tạp từ O(N*M) disk I/O & computation xuống O(N+M)
        self._feature_cache = OrderedDict()

    def clear_cache(self):
        """Xóa bộ nhớ đệm đặc trưng khi kiểm kê tập ảnh mới."""
        self._feature_cache.clear()

    def _get_image_gray(self, image_input):
        """
        Lấy ảnh xám từ đường dẫn (str, Path), numpy array, hoặc dict crop.
        """
        if isinstance(image_input, dict):
            if "crop_image" in image_input and image_input["crop_image"] is not None:
                img = image_input["crop_image"]
                if len(img.shape) == 3:
                    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                return img
            elif "crop_path" in image_input and image_input["crop_path"]:
                image_input = image_input["crop_path"]
            else:
                raise ValueError("Crop must contain crop_image or a nonempty crop_path")

        if isinstance(image_input, np.ndarray):
            if len(image_input.shape) == 3:
                return cv2.cvtColor(image_input, cv2.COLOR_BGR2GRAY)
            return image_input

        image_path = Path(image_input)
        img = read_image_safe(image_path)
        if img is None:
            raise ValueError(f"Không thể đọc ảnh: {image_path}")
        return img

    def _extract_features(self, image_input):
        """
        Trích xuất ORB keypoints và descriptors với cơ chế caching.
        """
        if isinstance(image_input, dict) and "_features" in image_input:
            return image_input["_features"]
        if isinstance(image_input, dict):
            crop = image_input.get("crop_image")
            image_input = crop if crop is not None else image_input.get("crop_path")
            if image_input is None or (isinstance(image_input, str) and not image_input):
                raise ValueError("Crop must contain crop_image or a nonempty crop_path")
        if isinstance(image_input, (str, Path)):
            path = Path(image_input).resolve()
            stat = path.stat()
            cache_key = (str(path), stat.st_size, stat.st_mtime_ns)
        elif isinstance(image_input, np.ndarray):
            cache_key = ("array", id(image_input))
        else:
            raise ValueError("Expected crop, array, or image path")

        if cache_key in self._feature_cache:
            self._feature_cache.move_to_end(cache_key)
            return self._feature_cache[cache_key][1]

        gray = self._get_image_gray(image_input)
        resized = cv2.resize(gray, (256, 256))
        keypoints, descriptors = self.orb.detectAndCompute(resized, None)

        feature = (keypoints, descriptors)
        if cache_key:
            # Keep a reference to prevent Python object-id reuse returning stale features.
            self._feature_cache[cache_key] = (image_input, feature)
            if len(self._feature_cache) > self.max_cache_size:
                self._feature_cache.popitem(last=False)

        return feature

    def compare_images(self, image1_input, image2_input):
        """
        So sánh hai crop (nhận đường dẫn ảnh, dict crop hoặc numpy array).
        Return: similarity từ 0.0 -> 1.0
        """
        _, descriptors1 = self._extract_features(image1_input)
        _, descriptors2 = self._extract_features(image2_input)

        if descriptors1 is None or descriptors2 is None:
            return 0.0

        if len(descriptors1) == 0 or len(descriptors2) == 0:
            return 0.0

        matches = self.matcher.match(descriptors1, descriptors2)
        if not matches:
            return 0.0

        # Lọc các điểm match tốt (khoảng cách Hamming <= 50)
        good_matches = [m for m in matches if m.distance <= 50]
        if len(good_matches) < self.min_matches:
            return 0.0

        denominator = min(len(descriptors1), len(descriptors2))
        if denominator == 0:
            return 0.0

        similarity = len(good_matches) / denominator
        return min(float(similarity), 1.0)

    def is_duplicate(self, asset1, asset2):
        """
        Kiểm tra hai detection có phải cùng một tài sản hay không.
        - Khác class -> không gộp
        - Cùng ảnh nguồn -> không gộp (hai ghế trong cùng ảnh là hai tài sản khác nhau)
        - So sánh đặc trưng qua similarity_threshold
        """
        if asset1["class_name"] != asset2["class_name"]:
            return False, 0.0

        if asset1["source_image"] == asset2["source_image"]:
            return False, 0.0

        similarity = self.compare_images(asset1, asset2)
        duplicate = similarity >= self.similarity_threshold

        return duplicate, similarity
