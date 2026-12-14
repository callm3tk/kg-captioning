# Phase 04–05 · Quy trình đối chiếu annotation

Chạy lần lượt tại thư mục gốc bằng Python 3.11, ijson 3.6.0 và curl.exe. Chỉ chạy lệnh tiếp theo sau khi lệnh trước trả về 0. Kết quả dẫn xuất được ghi lại mỗi lần chạy. Không chạy đồng thời các bước.

```powershell
.\.venv\Scripts\python.exe -B scripts/audit_vg_coco_ids.py
.\.venv\Scripts\python.exe -B scripts/prepare_alignment.py
.\.venv\Scripts\python.exe -B scripts/match_vg_coco.py
.\.venv\Scripts\python.exe -B scripts/match_coco_captions_entities.py
.\.venv\Scripts\python.exe -B scripts/verify_dataset_alignment.py
```

Lệnh cuối chạy cả test trong `scripts/test_alignment.py`. Kết quả xem tại [alignment_audit.md](alignment_audit.md) và [verification.json](verification.json). Tệp manifest cố định nguồn và mã băm. Script dừng nếu nguồn đã đổi.

## Nguồn và schema quan sát được

- [Manifest](../../data/manifests/dataset_manifest.json) ghi số byte, SHA-256, phiên bản và nguồn. URL Visual Genome chỉ là tài liệu vì không có nhật ký tải VG ban đầu. Đầu vào có sẵn gồm `data/raw/image_data.json`, `data/raw/scene_graphs.json` và `data/processed/normalized/full/graphs.jsonl`. Metadata là mảng các bản ghi image_id, width, height, url, coco_id, flickr_id. Mỗi dòng đồ thị chứa image_id, source, objects, relationships. Khóa đối tượng là cặp image_id và object_id.
- [COCO 2014](https://cocodataset.org/#download) lấy từ bucket S3 qua HTTPS do lỗi chứng chỉ ở tên miền gốc. Giữ ZIP và chỉ giải nén hai tệp caption. Mã MD5 của ZIP khớp ETag S3. Hai tệp JSON chứa info, licenses, images và annotations. Xem trường thực tế, phân bố và caption trùng trong [coco_statistics.json](coco_statistics.json). Nối annotations.image_id với images.id. Caption có ID riêng và được giữ nguyên văn. Tính số tham chiếu thực theo ảnh vì có cả ảnh 6 và 7 caption.
- [COCO Entities của tác giả](https://github.com/aimagelab/show-control-and-tell#coco-entities-1) là từ điển theo chuỗi ID ảnh rồi theo nội dung caption. Xem mẫu và thống kê [entities_statistics.json](entities_statistics.json). Các trường gồm det_sequences, noun_chunks, detections, split. Một cụm danh từ trỏ đến lớp, lớp trỏ đến danh sách cặp detection ID và hộp xyxy. Ký hiệu _ là cụm chưa ghép. Một detection có thể lặp giữa các caption, nên đếm hộp theo cặp COCO ID và detection ID. Không có khóa VG object_id trong cấu trúc này. Trường split của Entities được giữ riêng với train2014/val2014.
- SHA-256 là dấu vân tay tính tại máy trước phép ghép và kiểm tra lại sau xử lý. Không có chữ ký độc lập của tác giả cho COCO Entities.

## Đối chiếu và ngoại lệ

[Thống kê ảnh](matching_statistics.json) và [coverage](caption_coverage.json) dùng COCO ID duy nhất trong VG sau khi cách ly [290 nhóm trùng](repeated_coco_ids.csv). Tệp matched_images xác nhận ghép metadata. Ảnh có spatial_status unknown vẫn giữ caption. Tỷ lệ khung hình được so sánh bằng max(r1/r2,r2/r1). Ngưỡng 1,01 chỉ là phép sàng lọc cho sai số resize, chưa xác minh pixel. So sánh thêm với tỷ lệ đảo để phát hiện khả năng xoay.

[47 ảnh cần kiểm tra](geometry_review.json) gồm COCO 410573 có kích thước VG 500×375 và COCO 375×500. 46 ảnh còn lại lệch tỷ lệ, chưa thể kết luận crop. Không tính IoU. Hộp VG xywh được đổi thành xyxy rồi chia theo chiều rộng và chiều cao của VG. Hộp Entities chia theo kích thước COCO. Kiểm tra hữu hạn, diện tích dương và biên. Không cắt hộp lỗi. Ba object VG vượt biên gồm 4380087, 4600166 và 3517171. Chưa xác minh cùng nội dung ở mức pixel ngay cả với ảnh cùng kích thước.

Ghép trong cùng COCO ID. Ưu tiên trùng nguyên văn, sau đó NFC, casefold, thay các chuỗi ký tự ngoài nhóm chữ, số và dấu gạch dưới bằng khoảng trắng, thu gọn khoảng trắng. Chỉ ghép khóa chuẩn hóa không rỗng và duy nhất ở cả hai nguồn. Trùng nguyên văn vẫn giữ từng caption ID cùng số lần xuất hiện khóa chuẩn hóa. Mọi phép ghép văn bản chỉ cung cấp ứng viên. Dấu câu bị bỏ có thể làm thay đổi nghĩa. Không gán 0 khi thiếu bằng chứng.

Có 4 caption ID khớp khóa nhưng không có cụm liên kết detection, gồm 334213, 574654, 230481 và 655208. Tỷ lệ caption có grounding chỉ đo sự hiện diện của ít nhất một cụm có detection. Không dùng làm độ chính xác gán nhãn.

## Danh sách tệp

Năm script mới là bốn lệnh cuối và test_alignment.py. Script audit_vg_coco_ids.py và hai báo cáo vg_metadata.json, repeated_coco_ids.csv có sẵn. Các báo cáo mới là tệp này và các báo cáo đã liên kết ở trên, trừ repeated_coco_ids.csv. Dữ liệu tải mới gồm `data/raw/coco/annotations_trainval2014.zip`, `captions_train2014.json`, `captions_val2014.json` trong cùng thư mục và `data/raw/coco_entities/coco_entities_release.json`.

Trong `data/processed/alignment/` có các tệp JSONL sau.

| Tệp | Nội dung |
|---|---|
| matched_images | Cặp ID, kích thước, split COCO, kiểm tra Flickr, trạng thái hình học |
| unresolved_images | VG thiếu COCO ID, trùng nhóm hoặc không có trong trainval |
| duplicate_groups | Toàn bộ VG ID thuộc từng nhóm trùng |
| matched_captions | Tất cả caption tham chiếu của ảnh ghép đơn nhất, kể cả các dòng không khớp |
| unresolved_captions | Tập con không có khóa Entities phù hợp hoặc xung đột |
| unused_entity_keys | Khóa Entities chưa dùng sau đối chiếu với toàn bộ COCO trainval |
| vg_box_issues | Các object VG có hộp không hợp lệ trong nhóm ghép đơn nhất |
| entity_issues | Lỗi hộp hoặc xung đột detection ID trong toàn bộ Entities, rỗng nếu không phát hiện |

Không tải ảnh, đặc trưng HDF5 hoặc mô hình. Không có nhãn thực thể đã xác nhận, tập train mới hay kết quả huấn luyện.
