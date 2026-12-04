from collections import Counter
from pathlib import Path
from threading import RLock
import logging
import numpy as np
import torch
from ultralytics import YOLO
from asset_inventory.config import CLASS_NAMES, project_path
from asset_inventory.vision.cropper import read_image_safe, write_image_safe
from asset_inventory.vision.boxes import clip_boxes, detail_windows, small_object_windows, restore_tile, merge_views, suppress_duplicates, ViewConsensus, draw_boxes

logger = logging.getLogger(__name__)


def select_optimal_device(requested_device=None):
    """
    Tự động chọn thiết bị phù hợp nhất (CUDA GPU nếu có, ngược lại CPU).
    Tránh lỗi crash nếu môi trường không có CUDA.
    """
    if requested_device is not None:
        return requested_device
    return 0 if torch.cuda.is_available() else "cpu"


class AssetDetector:
    def __init__(self, model_path, confidence=0.25, device=None, imgsz=640, half=False, validate_classes=True,
                 max_detections=3000, detail_tile_size=320):
        """
        Khởi tạo model YOLO với khả năng tự chọn thiết bị tối ưu
        và hỗ trợ độ phân giải tùy chỉnh.
        """
        self.model_path = project_path(model_path)
        self._validate_options(confidence, imgsz, 0.5)
        if isinstance(max_detections,bool) or not isinstance(max_detections,int) or not 1<=max_detections<=10000:
            raise ValueError("max_detections must be an integer between 1 and 10000")
        self.max_detections=max_detections
        if isinstance(detail_tile_size,bool) or not isinstance(detail_tile_size,int) or not 64<=detail_tile_size<=1024:
            raise ValueError("detail_tile_size must be an integer between 64 and 1024")
        self.detail_tile_size=detail_tile_size
        self.confidence = confidence
        self.imgsz = imgsz
        self.device = select_optimal_device(device)
        self.half = bool(half and str(self.device).lower() != "cpu" and torch.cuda.is_available())
        self._lock = RLock()

        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Không tìm thấy model: {self.model_path}"
            )

        logger.info("Loading %s on %s", self.model_path, self.device)
        self.model = YOLO(str(self.model_path))
        if validate_classes and self.model.names != CLASS_NAMES:
            raise ValueError(f"Expected 10 asset classes, got {self.model.names}")

    @staticmethod
    def _validate_options(conf, imgsz, iou):
        if not 0 <= conf <= 1 or not 0 <= iou <= 1:
            raise ValueError("conf and iou must be between 0 and 1")
        if not isinstance(imgsz, int) or isinstance(imgsz, bool) or imgsz <= 0:
            raise ValueError("imgsz must be a positive integer")

    @staticmethod
    def _source(image):
        if isinstance(image, (str, Path)):
            path = Path(image)
            if not path.is_file():
                raise FileNotFoundError(path)
            decoded = read_image_safe(path)
            if decoded is None:
                raise ValueError(f"Cannot decode image: {path}")
            return decoded, str(path)
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or not image.size:
            raise ValueError("Expected a nonempty uint8 BGR image with three channels")
        return np.ascontiguousarray(image), "in_memory_image"

    def detect(self, image_path, conf=None, imgsz=None, iou=0.5, augment=False, retain_raw=True, detail=False):
        """
        Nhận diện tài sản trong một ảnh.

        Hỗ trợ:
        - image_path: đường dẫn (str, Path) hoặc mảng ảnh numpy (BGR)
        - conf: ghi đè confidence nếu cần
        - imgsz: ghi đè kích thước ảnh suy luận (khuyên dùng 960 cho ảnh hiện trường)
        - augment: TTA tùy chọn; cần đo riêng độ chính xác và thời gian chạy
        - detail: giữ lượt gốc, bổ sung TTA, vùng ngữ cảnh và tối đa 48 ô ảnh chồng lấp

        Trả về:
        {
            "image": str(image_path),
            "detections": [...],
            "counts": {...},
            "total": ...,
            "_raw_result": YOLO Results object
        }
        """
        target_conf = self.confidence if conf is None else conf
        target_imgsz = self.imgsz if imgsz is None else imgsz
        self._validate_options(target_conf, target_imgsz, iou)

        source, image_name = self._source(image_path)
        with self._lock, torch.inference_mode():
            result = self.model.predict(
                source=source, conf=target_conf, imgsz=target_imgsz, iou=iou,
                max_det=getattr(self,"max_detections",3000),
                augment=augment, device=self.device, quantize=16 if self.half else 32, verbose=False,
            )[0]
            if detail:
                height,width=source.shape[:2]
                base=clip_boxes(self._rows(result),width,height)
                cap=getattr(self,"max_detections",3000)
                additions=np.empty((0,6),dtype=np.float32)
                if min(width,height)>=64:
                    enlarged=self.model.predict(source=source,conf=target_conf,imgsz=max(960,target_imgsz),iou=iou,
                                                max_det=cap,
                                                augment=True,device=self.device,quantize=16 if self.half else 32,verbose=False)[0]
                    additions=clip_boxes(self._rows(enlarged),width,height)
                context_windows=detail_windows(width,height)
                for window in context_windows:
                    x,y,right,bottom=window
                    tile=source[y:bottom,x:right]
                    prediction=self._predict_batch([np.ascontiguousarray(tile)],target_conf,target_imgsz,iou)[0]
                    restored=restore_tile(self._rows(prediction),window,width,height)
                    # Bound candidate memory after every view rather than retaining all crop predictions.
                    additions=suppress_duplicates(np.concatenate((additions,restored)),iou,limit=cap)
                # Preserve the previously supported full/context detections before adding native tiles.
                contextual=merge_views(base,additions,iou,limit=cap)
                consensus=ViewConsensus(iou,limit=cap)
                consensus.add(additions)
                for window in small_object_windows(width,height,tile_size=min(getattr(self,"detail_tile_size",320),target_imgsz)):
                    if window in context_windows:
                        continue
                    x,y,right,bottom=window
                    tile=np.ascontiguousarray(source[y:bottom,x:right])
                    prediction=self._predict_batch([tile],target_conf,target_imgsz,iou)[0]
                    consensus.add(restore_tile(self._rows(prediction),window,width,height))
                result.update(boxes=torch.from_numpy(merge_views(contextual,consensus.confirmed(),iou,limit=cap)))
        return self._format_result(result, image_name, retain_raw)

    @staticmethod
    def _rows(result):
        """Transfer predicted geometry once per view, including empty detections."""
        if result.boxes is None or not len(result.boxes):
            return np.empty((0,6),dtype=np.float32)
        rows=result.boxes.data.detach().cpu().numpy()
        return np.column_stack((rows[:,:4],rows[:,-2:])).astype(np.float32,copy=False)

    def _format_result(self, result, image_name, retain_raw):
        detections = []
        counts = Counter()

        if result.boxes is not None and len(result.boxes) > 0:
            # One GPU -> CPU transfer per image, instead of several per box.
            height,width=result.orig_img.shape[:2]
            rows = clip_boxes(self._rows(result),width,height)
            result.update(boxes=torch.from_numpy(rows))
            for row in rows:
                class_id = int(row[-1])
                confidence = float(row[-2])
                class_name = self.model.names.get(class_id, f"class_{class_id}")
                x1, y1, x2, y2 = map(float, row[:4])

                detection = {
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": round(confidence, 4),
                    "confidence_percent": round(confidence * 100, 2),
                    "bbox": {
                        "x1": round(x1, 2),
                        "y1": round(y1, 2),
                        "x2": round(x2, 2),
                        "y2": round(y2, 2)
                    }
                }
                detections.append(detection)
                counts[class_name] += 1

        # Đảm bảo luôn có đủ các class từ model.names
        inventory = {}
        for class_id, class_name in self.model.names.items():
            inventory[class_name] = counts[class_name]

        payload = {
            "image": image_name,
            "detections": detections,
            "counts": inventory,
            "total": len(detections),
        }
        if retain_raw:
            payload["_raw_result"] = result
        return payload

    def _predict_batch(self, sources, conf, imgsz, iou):
        """Retry an oversized CUDA batch in order without changing resolution."""
        try:
            return self.model.predict(
                source=sources, conf=conf, imgsz=imgsz, iou=iou,
                max_det=getattr(self,"max_detections",3000),
                device=self.device, quantize=16 if self.half else 32, verbose=False,
            )
        except torch.cuda.OutOfMemoryError:
            if len(sources) <= 1 or str(self.device).lower() == "cpu":
                raise
        logger.warning("CUDA batch of %d images exceeded VRAM; retrying smaller batches", len(sources))
        torch.cuda.empty_cache()
        middle = len(sources) // 2
        return (self._predict_batch(sources[:middle], conf, imgsz, iou)
                + self._predict_batch(sources[middle:], conf, imgsz, iou))

    def detect_many(self, images, batch_size=4, conf=None, imgsz=None, iou=0.5, retain_raw=False, detail=False):
        """Yield bounded batches; do not retain decoded images in folder results."""
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        target_conf = self.confidence if conf is None else conf
        target_imgsz = self.imgsz if imgsz is None else imgsz
        self._validate_options(target_conf, target_imgsz, iou)
        if detail:
            for image in images:
                yield self.detect(image,conf=target_conf,imgsz=target_imgsz,iou=iou,retain_raw=retain_raw,detail=True)
            return
        iterator = iter(images)
        from itertools import islice
        while batch := list(islice(iterator, batch_size)):
            decoded = [self._source(image) for image in batch]
            with self._lock, torch.inference_mode():
                results = self._predict_batch([item[0] for item in decoded], target_conf, target_imgsz, iou)
            for result, (_, name) in zip(results, decoded):
                yield self._format_result(result, name, retain_raw)

    def save_result_image(self, image_path, output_path, detection_result=None):
        """
        Vẽ bounding box và lưu ảnh kết quả.
        Vẽ đúng detections được cung cấp, cả khi chỉ còn JSON; không suy luận lại.
        Hỗ trợ an toàn đường dẫn Unicode/tiếng Việt trên Windows.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if detection_result is not None and "detections" in detection_result:
            raw=detection_result.get("_raw_result")
            source=raw.orig_img if raw is not None else self._source(image_path)[0]
            annotated_image=draw_boxes(source,detection_result["detections"])
        elif detection_result is not None and "_raw_result" in detection_result:
            result = detection_result["_raw_result"]
            annotated_image=result.plot()
        else:
            result = self.detect(image_path)["_raw_result"]
            annotated_image=result.plot()

        # Lưu ảnh an toàn trên Windows với ký tự tiếng Việt / Unicode
        if not write_image_safe(output_path, annotated_image):
            raise OSError(f"Cannot write image: {output_path}")

        return str(output_path)
