# Asset Studio — Hệ thống Nhận diện và Kiểm kê Tài sản (CVFP26BCPPRJC016)

Hệ thống nhận diện, phân loại và kiểm kê **10 nhóm tài sản cố định** (`chair`, `table`, `computer`, `monitor`, `keyboard`, `mouse`, `printer`, `fan`, `projector`, `cabinet`) từ ảnh đơn, lô nhiều ảnh hiện trường và camera/video cục bộ. Dự án tích hợp trọn vẹn pipeline **Thị giác máy tính (YOLO11s + Tiling Detail + ORB/BFMatcher/Union-Find Deduplication)**, **Backend FastAPI + SQLite**, **Frontend Asset Studio (hai cổng User/Admin)** và **Vòng học liên tục (Continual Learning)**.

---

## 1. Cấu trúc thư mục dự án

| Thư mục / Tệp | Chức năng chính |
| --- | --- |
| `src/asset_inventory/` | Package Python cốt lõi: `vision/` (detector, cropper, boxes, deduplication), `inventory/` (engine kiểm kê đa ảnh), `learning/` (xây dựng dataset, replay, quality gate, continual engine), `runtime/` (registry model), `server/` (FastAPI, SQLite, auth, services). |
| `ai/`, `backend/` | Lớp tương thích ngược (compatibility wrappers) trỏ tới `src/asset_inventory/`, bảo toàn toàn bộ lệnh và import cũ. |
| `frontend/` | Giao diện web Asset Studio (`portals/` cho User/Admin/Auth, `web/` dùng ES Modules & CSS phục vụ cùng origin với FastAPI, `tests/` kiểm thử JS). |
| `configs/` | Khóa danh sách 10 lớp (`classes.yaml`), quy tắc vẽ bounding box (`labeling_guide.md`), ngưỡng pipeline (`pipeline.yaml`, `dataset_5000.yaml`). |
| `contracts/` | Hợp đồng API xuất tự động (`openapi.json`). |
| `scripts/` | Toàn bộ script CLI: `run_ui.py`, `portal_account.py`, `predict.py`, `train*.py`, `audit.py`, `clean.py`, `split.py`, `balance.py`, `smoke.py`, `scripts/data/` (tải & lọc nguồn dữ liệu), `scripts/legacy/` & `scripts/legacy_data/`. |
| `tests/` | Bộ kiểm thử tự động Python (`pytest` & `unittest`) cho vision, dataset, API, SQLite, auth và continual learning. |
| `models/`, `weights/`, `datasets/`, `data/`, `runs/`, `reports/`, `outputs/` | Dữ liệu/model/kết quả cục bộ; bị loại khỏi repository GitHub source-only. |

---

## 2. Yêu cầu môi trường và Cài đặt

* **Python**: `>= 3.12` (đã xác minh trên `Python 3.12.7`).
* **Node.js**: `>= 22` (tùy chọn, dùng để chạy kiểm thử frontend JS).
* **GPU** *(tùy chọn cho huấn luyện)*: NVIDIA GPU hỗ trợ CUDA (ví dụ RTX 3050 Laptop 4GB VRAM với PyTorch CUDA 12.8).

Chạy các lệnh sau trong PowerShell tại thư mục gốc dự án:

```powershell
# 1. Tạo và kích hoạt môi trường ảo
python -m venv .venv

# 2. Cập nhật pip
.\.venv\Scripts\python.exe -m pip install --upgrade pip

# 3. (Tùy chọn GPU NVIDIA CUDA 12.8) Cài PyTorch bản CUDA trước
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128

# 4. Cài toàn bộ thư viện và package asset-inventory ở chế độ editable
.\.venv\Scripts\python.exe -m pip install -r requirement.txt

# 5. Kiểm tra xung đột dependency
.\.venv\Scripts\python.exe -m pip check
```

> `requirement.txt` là entry point theo yêu cầu bàn giao và chuyển tiếp tới `requirements.txt`. `pyproject.toml` là metadata/package configuration.

---

## 3. Model ngoài repository & Chạy ứng dụng

### 3.1. Xác minh trọng số mô hình (`models/best_asset_model.pt`)

Model và dataset không được commit vào repository vì kích thước lớn. Để chạy nhận diện, người dùng cần tự cung cấp file model hợp lệ và đặt biến môi trường:

```powershell
$env:ASSET_MODEL_PATH = "C:\path\to\best_asset_model.pt"
Get-FileHash $env:ASSET_MODEL_PATH -Algorithm SHA256
```

Nếu đặt trọng số ở đường dẫn khác, thiết lập biến môi trường `$env:ASSET_MODEL_PATH` trước khi chạy.

### 3.2. Khởi chạy Web Asset Studio & API

```powershell
# Tạo tài khoản quản trị (chạy 1 lần, mật khẩu tối thiểu 12 ký tự)
.\.venv\Scripts\python.exe -X utf8 -m scripts.portal_account --username admin --name "Quan tri Asset Studio"

# Khởi động máy chủ FastAPI + giao diện web (mặc định dùng CPU để giữ GPU cho train)
.\.venv\Scripts\python.exe -X utf8 -m scripts.run_ui --host 127.0.0.1 --port 8000 --device cpu
```

Các địa chỉ truy cập sau khi khởi động:
* Trang giới thiệu: `http://127.0.0.1:8000/`
* Đăng ký tài khoản User: `http://127.0.0.1:8000/register/`
* Cổng kiểm kê (User): `http://127.0.0.1:8000/ui/`
* Cổng quản trị (Admin): `http://127.0.0.1:8000/admin/login/`
* Tài liệu API (Swagger/OpenAPI): `http://127.0.0.1:8000/docs`
* Kiểm tra sức khỏe server: `http://127.0.0.1:8000/health`

### 3.3. Chạy nhận diện và kiểm kê qua CLI

```powershell
# Nhận diện một ảnh (thêm --detail để quét vật thể nhỏ/che khuất)
.\.venv\Scripts\python.exe -m scripts.predict test_images/phong_01.jpg 0.25 640 --detail

# Kiểm kê cả thư mục ảnh có khử trùng lặp đa góc chụp
.\.venv\Scripts\python.exe -m scripts.predict test_images 0.25 640 --deduplicate

# Các script tương thích cũ
.\.venv\Scripts\python.exe test_detector.py
.\.venv\Scripts\python.exe test_inventory.py
.\.venv\Scripts\python.exe test_cropper.py
.\.venv\Scripts\python.exe test_deduplication.py
```

---

## 4. Tái lập quy trình Dữ liệu & Huấn luyện

Các lệnh huấn luyện/audit bên dưới chỉ chạy sau khi người dùng tự chuẩn bị dataset và model pretrained theo đúng đường dẫn cấu hình. Dataset, checkpoint và kết quả sinh ra không thuộc repository này.

### 4.1. Chuẩn hóa & kiểm định dataset

```powershell
.\.venv\Scripts\python.exe scripts/audit.py --data datasets/asset_inventory_curated_v1/data.yaml --output reports/audit.json
.\.venv\Scripts\python.exe scripts/clean.py
.\.venv\Scripts\python.exe -m scripts.data.filter_semantics
.\.venv\Scripts\python.exe scripts/split.py
.\.venv\Scripts\python.exe scripts/balance.py --allow-undersample
.\.venv\Scripts\python.exe scripts/verify_dataset.py
```

### 4.2. Huấn luyện mô hình

```powershell
# Huấn luyện có kiểm tra audit & fingerprint (bắt buộc audit pass)
.\.venv\Scripts\python.exe -m scripts.train --weights weights/yolo11s.pt --data data/final_standard_v2/data.yaml --audit reports/dataset_audit_standard_v2.json --name run_name --epochs 20 --batch 8

# Hoặc huấn luyện trên tập hợp nhất 10 lớp
.\.venv\Scripts\python.exe -m scripts.train_main_merged10 --help
```

---

## 5. Chạy Kiểm thử (Tests)

```powershell
# Kiểm thử đơn vị pipeline AI (detector, cropper, deduplication, inventory)
.\.venv\Scripts\python.exe -m unittest tests.test_pipeline -v

# Kiểm thử tích hợp nhanh với model thật
.\.venv\Scripts\python.exe -m scripts.smoke

# Toàn bộ bộ test Python (đặt --basetemp nếu môi trường hạn chế quyền TEMP)
.\.venv\Scripts\python.exe -X utf8 -m pytest tests -q

# Kiểm thử hợp đồng Frontend JS
node --test frontend/tests/*.test.mjs
```

---

## 6. Danh sách Datasets cần gom để Upload Google Drive

Để lưu trữ đầy đủ và tái lập được dự án trên Google Drive mà không làm phình dung lượng bởi các file trung gian/cache:

### Nhóm 1 — Bắt buộc (Phục vụ chạy demo, kiểm kê và tái lập nhanh)
1. `models/best_asset_model.pt` và `models/registry.json` (model chính thức 10 lớp + checksum).
2. `data/final_standard_v2/` (12.005 train / 2.687 val / 2.686 test — bản chuẩn hóa cân bằng 10 lớp, đường dẫn tương đối).
3. `data/merged_assets_10/` *(hoặc manifest `data.yaml`, `train.txt`, `val.txt`, `test.txt`, `provenance.json`, `summary.json`, `occlusion_index.csv` nếu chỉ lưu bản nén ảnh nguồn)* — tập hợp nhất 39.644 ảnh duy nhất, phục vụ đánh giá `merged_val` và `merged_test`.
4. `test_images/` và `real_world_eval/` — ảnh phòng học/hiện trường dùng cho demo và đánh giá định tính.
5. `weights/` (`yolo11n.pt`, `yolo11s.pt`, `yolo26n.pt`) — trọng số pretrained khởi tạo huấn luyện.

### Nhóm 2 — Nguồn gốc dữ liệu (Khuyến nghị nén `.zip` vào thư mục `Drive/Datasets_Raw/` để tái tạo pipeline từ đầu)
1. `datasets/coco/` (gồm `annotations/instances_val2017.json`, `images/{train2017,val2017}`, `labels/`).
2. `datasets/e_waste/roboflow.zip` (E-Waste Dataset v1, ~932 MB).
3. `datasets/openimages_extra_yolo/` và `datasets/openimages_extra_yolo_fixed/` (ảnh & nhãn Open Images V7 đã trích xuất).
4. `datasets/sources/lvis/lvis_v1_train.json.zip` (annotation LVIS v1 chính thức, ~350 MB).
5. `data_lan1/` và `data_lan2/` (các gói ảnh & nhãn Roboflow OBB/YOLO bổ sung lần 1 và lần 2).
6. `data/work/sources/objects365/` (ảnh gốc, metadata Parquet và crop trích xuất từ Objects365).
7. `data/final/` (bản cân bằng đầu tiên 8.445/2.854/2.854) và `data/camera_collected/` (nếu cần giữ kho ảnh thu thập từ Camera Studio).

### Không cần upload lên Drive
* `.venv/`, `__pycache__/`, `.pytest_cache/`, `node_modules/`, `outputs/` (ảnh xuất tạm), và các bản backup cũ trong `backups/` nếu đã có bản nguồn ở trên.
