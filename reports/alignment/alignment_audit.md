# Kiểm tra liên kết dữ liệu COCO 2014 và Visual Genome

| Hạng mục | Kết quả |
|---|---|
| Nguồn và checksum | PASS |
| Schema ba nguồn | PASS |
| Giao ID và phân hoạch VG | PASS |
| ID và caption trùng | PASS |
| Phân bố số caption | PASS |
| Coverage và caption chưa ghép | PASS |
| Kiểm kê box và ngoại lệ | PASS |
| Kích thước và tỷ lệ | PASS |
| Cách ly nhóm trùng | PASS |
| Truy vết caption và nguồn | PASS |
| Báo cáo và test biên | PASS |
| Đầu vào khớp manifest sau xử lý | PASS |

Đã chạy 9 test biên. PASS chỉ xác nhận việc kiểm kê và đối chiếu dữ liệu.

Trước cách ly có 51192 ID giao nhau giữa cả ba nguồn.

Có 50918 ảnh đơn nhất và 254733 caption. Phân bố số caption mỗi ảnh (số caption → số ảnh) gồm 5 → 50778, 6 → 137, 7 → 3.

Ghép chính xác 25939, chuẩn hóa duy nhất 214934, xung đột 202, chưa khớp 13658.

240869 caption có ít nhất một cụm gắn với detection, 206564 caption có lớp nhiều hộp. Có 4 caption khớp khóa nhưng thiếu grounding.

47 ảnh cần kiểm tra hình học. Xem geometry_review.json. Chưa xác minh xoay/cắt bằng pixel.

Không xác nhận object ID hay gán nhãn. Chi tiết cách đọc và tái chạy nằm trong protocol.md.
