from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Lock
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image

from asset_inventory.config import CLASS_NAMES
from asset_inventory.server.app import create_app
from asset_inventory.server.config import Settings
from asset_inventory.server.services.inference import ModelProvider, file_digest


def png(width=8, height=6):
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), "white").save(buffer, format="PNG")
    return buffer.getvalue()


class FakeDetector:
    def __init__(self, *args, **kwargs):
        self.model = SimpleNamespace(names=CLASS_NAMES)
        self.calls = 0
        self.fail = False

    def detect(self, path, **kwargs):
        if self.fail:
            raise RuntimeError("private/internal/model/path")
        self.calls += 1
        array = np.asarray(Image.open(path).convert("RGB"))
        counts = {name: int(name == "chair") for name in CLASS_NAMES.values()}
        result = {"image": str(path), "counts": counts, "total": 1,
                  "detections": [{"class_id": 0, "class_name": "chair", "confidence": 0.9,
                                  "confidence_percent": 90, "bbox": {"x1": 1, "y1": 1, "x2": 6, "y2": 5}}]}
        if kwargs.get("retain_raw", True):
            result["_raw_result"] = SimpleNamespace(orig_img=array)
        return result

    def detect_many(self, paths, **kwargs):
        for path in paths:
            yield self.detect(path, **kwargs)

    def save_result_image(self, image, output, result):
        Image.fromarray(result["_raw_result"].orig_img).save(output, "JPEG")
        return str(output)


class ApiTests(unittest.TestCase):
    def test_unloaded_metadata_reuses_checksum_and_invalidates_when_registry_changes(self):
        registry=self.root/"models/registry.json"
        registry.parent.mkdir()
        record={"default_model":"model.pt","sha256":file_digest(self.weights),"observed_test_map50":.3}
        registry.write_text(json.dumps(record),encoding="utf-8")
        with patch("asset_inventory.server.services.inference.PROJECT_ROOT",self.root),patch(
                "asset_inventory.server.services.inference.file_digest",wraps=file_digest) as checksum:
            for _ in range(4):
                response=self.client.get("/api/v1/models/current")
                self.assertEqual(response.status_code,200)
                self.assertFalse(response.json()["loaded"])
            self.assertEqual(checksum.call_count,1)
            record["observed_test_map50"]=.4321
            registry.write_text(json.dumps(record),encoding="utf-8")
            response=self.client.get("/api/v1/models/current")
            self.assertEqual(response.json()["evaluation"]["value"],.4321)
            self.assertEqual(checksum.call_count,2)
            self.assertEqual(self.loads,0)

    def test_balanced_view_reports_cross_view_evidence_and_keeps_primary_result(self):
        original=self.detector.detect

        def predict(source,**kwargs):
            if isinstance(source,np.ndarray):
                return {"detections":[{"class_id":9,"confidence":.9,"bbox":{"x1":2,"y1":1,"x2":7,"y2":5}}]}
            return original(source,**kwargs)

        with patch.object(self.detector,"detect",side_effect=predict):
            uploaded=self.client.post("/api/v1/detections",files={"file":("asset.png",png(),"image/png")},
                                      data={"profile":"balanced"})
        self.assertEqual(uploaded.status_code,201)
        data=uploaded.json()
        self.assertEqual(data["options"]["profile"],"balanced")
        self.assertEqual(data["images"][0]["detections"][0]["class_id"],0)
        self.assertEqual(data["images"][0]["cross_view"]["conflicting"],1)
        self.assertEqual(self.client.get(uploaded.headers["location"]).json(),data)

    def test_saturated_inference_returns_retryable_error_and_recovers(self):
        with self.make_client(inference_queue_timeout=.01) as client:
            payload={"file":("asset.png",png(),"image/png")}
            with self.app.state.service.camera_slot():
                rejected=client.post("/api/v1/detections",files=payload)
                self.assertEqual(rejected.status_code,429)
                self.assertEqual(rejected.json()["error"]["code"],"inference_busy")
            self.assertEqual(client.post("/api/v1/detections",files=payload).status_code,201)

    def test_replacing_published_weights_retires_cache_and_loads_new_model_once(self):
        first=self.upload().json();self.assertEqual(self.loads,1)
        replacement=self.root/"replacement.pt";replacement.write_bytes(b"new approved model version")
        replacement.replace(self.weights)
        metadata=self.client.get("/api/v1/models/current").json()
        self.assertFalse(metadata["loaded"])
        self.assertNotEqual(metadata["model_id"],first["model_id"])
        self.assertEqual(self.loads,1)
        second=self.upload().json()
        self.assertEqual(second["model_id"],metadata["model_id"])
        self.assertEqual(self.loads,2)
        self.upload();self.assertEqual(self.loads,2)

    def test_registry_metadata_refresh_does_not_reload_unchanged_weights(self):
        registry=self.root/"models/registry.json";registry.parent.mkdir()
        record={"sha256":file_digest(self.weights),"observed_test_map50":.4}
        registry.write_text(json.dumps(record),encoding="utf-8")
        with patch("asset_inventory.server.services.inference.PROJECT_ROOT",self.root):
            self.assertEqual(self.upload().status_code,201)
            record["observed_test_map50"]=.55
            registry.write_text(json.dumps(record),encoding="utf-8")
            metadata=self.client.get("/api/v1/models/current").json()
            self.assertTrue(metadata["loaded"])
            self.assertEqual(metadata["evaluation"]["value"],.55)
            self.assertEqual(self.loads,1)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.weights = self.root / "model.pt"
        self.weights.write_bytes(b"mock model for isolated API tests")
        self.loads = 0
        self.detector = FakeDetector()
        self.client = self.make_client()

    def tearDown(self):
        self.client.close()
        self.temp.cleanup()

    def make_client(self, **overrides):
        settings = Settings(output_dir=self.root / "api", model_path=self.weights, **overrides)
        def loader(*args, **kwargs):
            self.loads += 1
            return self.detector
        self.provider = ModelProvider(settings, loader=loader)
        self.app = create_app(settings, self.provider, auth_required=False)
        return TestClient(self.app, raise_server_exceptions=False)

    def upload(self, **kwargs):
        return self.client.post("/api/v1/detections", files={"file": ("ảnh.png", png(), "image/png")}, **kwargs)

    def test_health_metadata_and_docs_do_not_load_model(self):
        self.assertEqual(self.client.get("/health").json(), {"status": "ok"})
        self.assertEqual(len(self.client.get("/api/v1/classes").json()), 10)
        self.assertFalse(self.client.get("/api/v1/models/current").json()["loaded"])
        self.assertEqual(self.client.get("/docs").status_code, 200)
        schema = self.client.get("/openapi.json").json()
        self.assertIn("/api/v1/detections", schema["paths"])
        self.assertIn("/api/v1/inventories", schema["paths"])
        self.assertEqual(self.loads, 0)

    def test_single_detection_persistence_artifacts_and_cache(self):
        response = self.upload(data={"confidence": "0.35"})
        self.assertEqual(response.status_code, 201, response.text)
        body = response.json()
        self.assertEqual(body["options"]["confidence"], 0.35)
        self.assertEqual(body["inventory_total"], 1)
        self.assertEqual(body["images"][0]["width"], 8)
        self.assertEqual(body["images"][0]["filename"], "ảnh.png")
        self.assertNotIn(str(self.root), response.text)
        self.assertNotIn("_raw_result", response.text)
        self.assertEqual(self.client.get(response.headers["location"]).json(), body)
        image = body["images"][0]
        self.assertEqual(self.client.get(image["original_url"]).content, png())
        self.assertTrue(self.client.get(image["annotated_url"]).content.startswith(b"\xff\xd8"))
        self.assertEqual(self.upload().status_code, 201)
        self.assertEqual(self.loads, 1)
        self.assertEqual(self.detector.calls, 2)
        self.assertTrue(self.client.get("/api/v1/models/current").json()["loaded"])

    def test_detail_option_reaches_detector_and_is_saved_in_response(self):
        with patch.object(self.detector,"detect",wraps=self.detector.detect) as detect:
            response=self.upload(data={"detail":"false"})
            self.assertEqual(response.status_code,201,response.text)
            self.assertFalse(response.json()["options"]["detail"])
            self.assertFalse(detect.call_args.kwargs["detail"])
            response=self.upload(data={"detail":"true"})
            self.assertTrue(response.json()["options"]["detail"])
            self.assertTrue(detect.call_args.kwargs["detail"])
            response=self.upload()
            self.assertFalse(response.json()["options"]["detail"])
            self.assertFalse(detect.call_args.kwargs["detail"])
        self.assertEqual(self.upload(data={"detail":"invalid"}).status_code,422)

    def test_inventory_reuses_model_and_predicts_each_image_once(self):
        response = self.client.post("/api/v1/inventories", files=[
            ("files", ("same.png", png(), "image/png")),
            ("files", ("same.png", png(), "image/png")),
        ])
        self.assertEqual(response.status_code, 201, response.text)
        body = response.json()
        self.assertEqual(body["number_of_images"], 2)
        self.assertEqual(body["raw_total"], 2)
        self.assertEqual(body["inventory_total"], 2)
        self.assertEqual(len({row["image_id"] for row in body["images"]}), 2)
        self.assertEqual(self.detector.calls, 2)
        self.assertEqual(self.loads, 1)

    def test_corrupt_image_is_rejected_and_partial_job_removed(self):
        response = self.client.post("/api/v1/detections", files={"file": ("a.jpg", b"bad data", "image/jpeg")})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["error"]["code"], "invalid_image")
        self.assertEqual(self.loads, 0)
        self.assertFalse(any((self.root / "api").iterdir()))

    def test_filename_cannot_select_a_server_path(self):
        response = self.client.post("/api/v1/detections", files={"file": ("../../model.pt", png(), "image/png")})
        self.assertEqual(response.status_code, 201)
        self.assertEqual(self.weights.read_bytes(), b"mock model for isolated API tests")
        self.assertEqual(response.json()["images"][0]["filename"], "model.pt")

    def test_limits_apply_to_file_pixels_count_and_entire_request(self):
        cases = [({"max_file_bytes": 8}, "/api/v1/detections", [("file", ("a.png", png()))]),
                 ({"max_pixels": 16}, "/api/v1/detections", [("file", ("a.png", png()))]),
                 ({"max_images": 1}, "/api/v1/inventories", [("files", ("a.png", png())), ("files", ("b.png", png()))]),
                 ({"max_file_bytes": 8, "max_request_bytes": 32}, "/api/v1/detections", [("file", ("a.png", png()))])]
        for settings, route, files in cases:
            with self.subTest(settings=settings), self.make_client(**settings) as client:
                response = client.post(route, files=files)
                self.assertEqual(response.status_code, 413, response.text)

    def test_chunked_multipart_cannot_bypass_request_limit(self):
        body = b'--boundary\r\nContent-Disposition: form-data; name="file"; filename="a.png"\r\nContent-Type: image/png\r\n\r\n' + png() + b"\r\n--boundary--\r\n"
        with self.make_client(max_file_bytes=64, max_request_bytes=128) as client:
            response = client.post("/api/v1/detections", content=(body[i:i + 32] for i in range(0, len(body), 32)),
                                   headers={"Content-Type": "multipart/form-data; boundary=boundary"})
            self.assertEqual(response.status_code, 413, response.text)

    def test_invalid_options_use_the_same_error_contract(self):
        for value in ("-1", "2", "nan"):
            with self.subTest(value=value):
                response = self.upload(data={"confidence": value})
                self.assertEqual(response.status_code, 422)
                self.assertEqual(response.json()["error"]["code"], "validation_error")

    def test_missing_artifacts_are_404(self):
        self.assertEqual(self.client.get("/api/v1/results/invalid").status_code, 404)
        response = self.upload()
        image_url = response.json()["images"][0]["original_url"]
        self.assertEqual(self.client.get(image_url.replace("0001", "9999")).status_code, 404)

    def test_errors_do_not_expose_internal_paths_and_clean_up(self):
        self.detector.fail = True
        response = self.upload()
        self.assertEqual(response.status_code, 500)
        self.assertNotIn("private/internal", response.text)
        self.assertFalse(any((self.root / "api").iterdir()))

    def test_cors_preflight_and_upload_errors(self):
        origin = "http://localhost:5173"
        response = self.client.options("/api/v1/detections", headers={"Origin": origin, "Access-Control-Request-Method": "POST"})
        self.assertEqual(response.headers["access-control-allow-origin"], origin)
        response = self.client.post("/api/v1/detections", files={"file": ("a.jpg", b"bad", "image/jpeg")}, headers={"Origin": origin})
        self.assertEqual(response.headers["access-control-allow-origin"], origin)

    def test_concurrent_initial_requests_only_load_one_model(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            handles = list(pool.map(lambda _: self.provider.get(), range(8)))
        self.assertEqual(self.loads, 1)
        self.assertTrue(all(handle is handles[0] for handle in handles))

    def test_app_can_be_imported_without_pytorch_in_fresh_process(self):
        completed = subprocess.run([sys.executable, "-c", "import sys;from asset_inventory.server.app import app;assert 'torch' not in sys.modules"],
                                   cwd=self.root, capture_output=True, text=True, timeout=30)
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_parallel_requests_are_bounded_before_image_decoding(self):
        lock = Lock()
        active, peak = 0, 0
        detect = self.detector.detect
        def slow_detect(*args, **kwargs):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            try:
                time.sleep(0.03)
                return detect(*args, **kwargs)
            finally:
                with lock:
                    active -= 1
        self.detector.detect = slow_detect
        def request(_):
            with TestClient(self.app, raise_server_exceptions=False) as client:
                return client.post("/api/v1/detections", files={"file": ("a.png", png(), "image/png")}).status_code
        with ThreadPoolExecutor(max_workers=4) as pool:
            statuses = list(pool.map(request, range(4)))
        self.assertEqual(statuses, [201] * 4)
        self.assertEqual(peak, 1)
        self.assertEqual(self.loads, 1)

    def test_matching_budget_prevents_unbounded_quadratic_work(self):
        with self.make_client(max_match_pairs=1) as client:
            response = client.post("/api/v1/inventories", data={"deduplicate": "true"}, files=[
                ("files", (f"{i}.png", png(), "image/png")) for i in range(3)
            ])
        self.assertEqual(response.status_code, 413, response.text)
        self.assertEqual(response.json()["error"]["code"], "matching_limit")
        self.assertFalse(any((self.root / "api").iterdir()))

    def test_model_metadata_never_uses_average_as_per_class_target(self):
        import json
        model_dir = self.root / "models"
        model_dir.mkdir()
        scores = {name: 0.999 for name in CLASS_NAMES.values()}
        scores["table"] = 0.9
        (model_dir / "registry.json").write_text(json.dumps({
            "sha256": file_digest(self.weights), "observed_test_map50": 0.99,
            "per_class_test_ap50": scores, "target_met": True,
            "per_class_test_images": {name: 1 for name in CLASS_NAMES.values()},
        }))
        with patch("asset_inventory.server.services.inference.PROJECT_ROOT", self.root):
            response = self.client.get("/api/v1/models/current")
        self.assertEqual(response.status_code, 200, response.text)
        evaluation = response.json()["evaluation"]
        self.assertEqual(evaluation["value"], 0.99)
        self.assertEqual(evaluation["minimum_class_ap50"], 0.9)
        self.assertFalse(evaluation["all_classes_target_met"])
