from pathlib import Path
import cv2
import numpy as np


def read_image_safe(image_path):
    """
    Đọc ảnh an toàn trên Windows hỗ trợ cả đường dẫn có ký tự Unicode / tiếng Việt.
    """
    p = Path(image_path)
    if not p.exists():
        return None
    try:
        data = np.fromfile(str(p), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is not None:
            return img
    except Exception:
        pass
    return cv2.imread(str(p))


def write_image_safe(output_path, image):
    """
    Lưu ảnh an toàn trên Windows hỗ trợ cả đường dẫn có ký tự Unicode / tiếng Việt.
    """
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ext = p.suffix if p.suffix else ".jpg"
    success, buffer = cv2.imencode(ext, image)
    if success:
        with open(p, "wb") as f:
            f.write(buffer.tobytes())
        return True
    return cv2.imwrite(str(p), image)


class AssetCropper:
    def __init__(self, output_dir="outputs/crops", save_to_disk=True):
        """
        Khởi tạo AssetCropper.
        - output_dir: thư mục lưu ảnh crop
        - save_to_disk: có ghi file ra đĩa không (mặc định True để tương thích hoàn toàn)
        """
        self.output_dir = Path(output_dir)
        self.save_to_disk = save_to_disk
        if self.save_to_disk:
            self.output_dir.mkdir(parents=True, exist_ok=True)

    def crop_detections(self, detection_result, save_to_disk=None):
        """
        Cắt từng tài sản được YOLO phát hiện thành ảnh riêng.
        Bảo toàn 100% định dạng dữ liệu trả về cũ, đồng thời đính kèm
        `crop_image` (numpy array trong RAM) giúp module Deduplication chạy cực nhanh.
        """
        image_path = Path(detection_result["image"])
        raw = detection_result.get("_raw_result")
        image = raw.orig_img if raw is not None else read_image_safe(image_path)

        if image is None:
            raise ValueError(f"Không thể đọc ảnh: {image_path}")

        height, width = image.shape[:2]
        saved_crops = []
        should_save = self.save_to_disk if save_to_disk is None else save_to_disk

        for index, detection in enumerate(detection_result["detections"], start=1):
            class_name = detection["class_name"]
            confidence = detection["confidence"]
            bbox = detection["bbox"]

            x1 = max(0, int(bbox["x1"]))
            y1 = max(0, int(bbox["y1"]))
            x2 = min(width, int(bbox["x2"]))
            y2 = min(height, int(bbox["y2"]))

            if x2 <= x1 or y2 <= y1:
                continue

            crop = image[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            crop_path_str = ""
            if should_save:
                image_output_dir = self.output_dir / image_path.stem
                filename = f"{index:03d}_{class_name}_{confidence * 100:.2f}.jpg"
                output_path = image_output_dir / filename
                success = write_image_safe(output_path, crop)
                if success:
                    crop_path_str = str(output_path)

            saved_crops.append({
                "crop_path": crop_path_str,
                "source_image": str(image_path),
                "class_id": detection["class_id"],
                "class_name": class_name,
                "confidence": confidence,
                "bbox": bbox,
                "crop_image": crop.copy()  # Do not retain the entire source image through a view.
            })

        return saved_crops
