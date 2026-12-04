# Asset Studio

Giao diện web cục bộ để nhận diện và kiểm kê 10 lớp tài sản. FastAPI phục vụ cả giao diện và API cùng một địa chỉ. HTML, CSS và JavaScript ES Modules chạy trực tiếp trên trình duyệt.

## Khởi chạy

Tại thư mục gốc dự án, chạy trong PowerShell:

```powershell
.\.venv\Scripts\python.exe -X utf8 -m scripts.portal_account --username admin --name "Quản trị Asset Studio"
.\.venv\Scripts\python.exe -X utf8 -m scripts.run_ui
```

Mở **http://127.0.0.1:8000/**. Tài khoản ADMIN vào cổng quản trị. Tài khoản USER vào cổng kiểm kê. API dùng CPU mặc định. Có thể chọn cổng khác bằng `--port 8010`. Xem [cổng kiểm kê](../docs/USER_PORTAL_GUIDE.md) và [cổng quản trị](../docs/ADMIN_PORTAL_GUIDE.md).

## Sử dụng

1. Mở **Nhận diện ảnh**, chọn ảnh hoặc dùng ảnh mẫu. Chọn ngưỡng tin cậy, IoU và chế độ dò thêm đối tượng nhỏ rồi chạy.
2. Chọn box hoặc đối tượng để kiểm tra lớp, độ tin cậy và tọa độ. Chuyển giữa ảnh gốc, box tương tác, bản vẽ từ máy chủ và hai ảnh cạnh nhau. Có thể phóng to, kéo ảnh, đặt lại và mở toàn màn hình.
3. Mở **Kiểm kê lô** khi có nhiều ảnh. Dùng tùy chọn gộp trùng nếu các góc chụp chồng lặp. Trang kết quả trình bày riêng số phát hiện gốc và số kiểm kê.
4. Mở **Lịch sử kiểm kê** để tìm phiên, xem ảnh đã lưu hoặc tải ảnh, CSV, JSON. Chọn **Phản hồi ảnh** để báo bỏ sót, hoặc biểu tượng phản hồi bên cạnh một đối tượng để báo nhầm.
5. Xem **Hiệu suất mô hình**, **Dữ liệu huấn luyện** và **Tiến độ huấn luyện** để đọc báo cáo theo nguồn. Mốc 98% áp dụng cho AP50 của từng lớp. Chỉ số 5.000 ảnh lấy từ báo cáo ảnh gốc duy nhất của tập train.
6. Mở **Cài đặt** để lưu chủ đề, mật độ bảng và các tùy chọn nhận diện hoặc xem ảnh cho trình duyệt hiện tại.
7. Mở **Hoàn thiện dữ liệu** ở nhóm **Theo dõi AI** để duyệt ảnh camera, xác nhận ảnh nền, theo dõi ảnh và nguồn còn thiếu theo lớp rồi chạy dry-run hoặc tạo dataset YOLO. Có thể chọn Camera, nhập ảnh điện thoại hoặc mở video ngay từ tập dữ liệu cần thu. [Hướng dẫn benchmark](../docs/REAL_WORLD_EVALUATION.md)
8. Mở **Auto Learning Center** để kiểm tra readiness, chọn chính sách, theo dõi vòng học và xem kết quả phát hành hoặc khôi phục. [Vận hành Auto Learning](../docs/AUTOMATIC_CONTINUAL_LEARNING.md)

## Mã nguồn và kiểm thử

`web/app.js` quản lý điều hướng. `web/api.mjs` xử lý HTTP. `web/viewer.mjs` dùng chung cho nhận diện đơn, kiểm kê lô và kết quả lịch sử. Chi tiết ở [kiến trúc frontend](../docs/FRONTEND_ARCHITECTURE.md) và [hợp đồng API](../docs/API.md).

```powershell
node --test frontend/tests/helpers.test.mjs frontend/tests/workspace.test.mjs
.\.venv\Scripts\python.exe -B -X utf8 -m pytest -q tests/test_api.py tests/test_sqlite_history.py tests/test_frontend.py tests/test_ui_launcher.py tests/test_asset_studio_workspace.py
```

`node scripts/qa/asset_studio_smoke.mjs` dùng Edge DevTools qua cổng 9349 và máy chủ QA qua cổng 8019. Trước khi chạy, dùng một hồ sơ Edge riêng và chỉ định `ASSET_OUTPUT_DIR` cùng `ASSET_DATABASE_PATH` riêng cho máy chủ QA. Có thể đổi các địa chỉ bằng `ASSET_STUDIO_QA_URL`, `ASSET_STUDIO_QA_CDP` và thư mục báo cáo bằng `ASSET_STUDIO_QA_REPORT`. Kiểm thử thực sự gửi ảnh và ghi phản hồi vào kho QA.

Xem [báo cáo triển khai và kiểm thử](../docs/FRONTEND_IMPLEMENTATION_REPORT.md).

Vòng audit hiện tại và các phép kiểm tra trên Edge được mô tả trong [báo cáo audit](../docs/FRONTEND_AUDIT.md). Khi cập nhật mã API, mở một phiên `scripts.run_ui` mới để nạp hợp đồng báo cáo. Có thể dùng cổng riêng để giữ phiên chạy hiện tại phục vụ công việc đang làm.
