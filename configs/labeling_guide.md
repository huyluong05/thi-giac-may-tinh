# Quy tắc gán nhãn 10 lớp

Thứ tự class_id trong `classes.yaml` là cố định. Các nhãn nguồn hiện có chưa
được hai người gán lại độc lập. Kiểm tra tự động không chứng nhận đúng ngữ nghĩa.

| ID | Lớp | Gán nhãn | Loại dễ nhầm cần đưa vào review |
|---|---|---|---|
| 0 | chair | Ghế đơn, ghế văn phòng, ghế đẩu; bao chân và tựa gắn liền | Sofa, ghế dài, hình ghế in trên màn hình |
| 1 | table | Bàn làm việc, bàn ăn; bao mặt và chân bàn | Kệ, mặt bếp gắn tường, tủ có mặt phẳng |
| 2 | computer | Thùng máy tính để bàn, mini PC nhận diện rõ | Laptop, màn hình, máy in, vỏ hộp không nhận diện được |
| 3 | monitor | Màn hình máy tính rời; gồm viền và chân đế | TV và màn hình tích hợp của laptop |
| 4 | keyboard | Bàn phím rời; bao toàn bộ thân bàn phím | Bàn phím tích hợp laptop, đàn piano |
| 5 | mouse | Chuột máy tính; bao thân, không kéo box theo dây | Touchpad, điều khiển từ xa, đồ vật hình chuột |
| 6 | printer | Máy in, máy in đa năng; gồm khay gắn liền | Máy chiếu, máy quét độc lập, hộp giấy |
| 7 | fan | Quạt điện có bộ phận nhận diện được; bao thân, lồng và đế | Điều hòa, họa tiết quạt, bộ phận quá nhỏ không rõ |
| 8 | projector | Máy chiếu; bao thân máy | Màn chiếu, máy in, camera, chùm sáng |
| 9 | cabinet | Tủ có khoang chứa/cửa/ngăn kéo nhận diện rõ | Kệ mở, bàn, hộp rời; nguồn gộp cabinet/shelf cần review |

Áp dụng cho từng lớp: box sát phần vật thể nhìn thấy, có phụ kiện cố định,
không bao bóng đổ, nền, dây cáp và đồ vật đặt cạnh. Ở mép ảnh, box chỉ đến biên ảnh.
Không đoán phần bị che. Chỉ chấp nhận nhãn mới khi nhận diện được lớp và ước lượng
ít nhất 40% vật thể còn thấy; ngữ cảnh chưa rõ phải đưa vào review cả ảnh, không
biến thành ảnh nền. Không tự suy ra mức che khuất thật từ diện tích bounding box.

Ngưỡng kỹ thuật cho crop nguồn mới: cạnh ngắn box ở ảnh nguồn ít nhất 24 px;
cạnh ngắn vùng crop trước padding ít nhất 40 px. Box diện tích dưới 0,1% ảnh là ứng viên review. Với augmentation,
loại box dưới 0,1% hoặc phần diện tích box còn trong ảnh dưới 40% sau biến đổi.
Ngưỡng này không thay cho đánh giá độ rõ bằng mắt.

`examples/` chứa thẻ hướng dẫn cho cả 10 lớp: cột xanh dùng box từ nhãn nguồn,
cột đỏ cố ý thêm nền vào box để minh họa lỗi. Đây là hình minh họa quy tắc,
không phải chứng nhận nhãn nguồn đã được người kiểm tra. Các trường hợp nhầm
lớp trong bảng vẫn phải kiểm tra thủ công.

Định dạng: `class_id x_center y_center width height`, chuẩn hóa theo ảnh.
Với ảnh 1920×1080, góc trái trên (480,270), kích thước 240×162, nhãn đúng là:

```text
2 0.312500 0.325000 0.125000 0.150000
```

Ví dụ trong `dataset.md` có sai số tâm box; pipeline dùng phép tính trên.
Clip chỉ khi tọa độ/cạnh box lệch dưới 1% kích thước ảnh. Sai nhiều hơn cần review.
Không xóa một đối tượng không chắc chắn rồi coi ảnh đó đã được gán nhãn đầy đủ.

Chưa có hai bộ nhãn độc lập nên IoU đồng thuận và tỷ lệ không khớp được ghi
`null`. Người dùng đã cho phép tiếp tục kiểm tra tự động và hoãn review thủ công.
Gói 50 ảnh trong `reports/standard_v2/calibration/` có manifest để gán lại độc lập
khi có người thực hiện; không có nhãn dự đoán giả làm nhãn của người thứ hai.
