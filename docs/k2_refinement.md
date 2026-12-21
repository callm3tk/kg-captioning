# K2 v1 · Tinh chỉnh caption tiếng Anh

K2 đọc kết quả K1 đã đóng băng. Cài project ở chế độ editable như README, bật Ollama Local với model `qwen3:4b-instruct-2507-q4_K_M` có sẵn và chạy từ thư mục gốc.

```powershell
python scripts/run_k2.py --limit 20 --seed 42 --output runs/k2_pilot_20
python scripts/run_k2.py --manifest runs/k2_pilot_20/manifest.json --resume --output runs/k2_pilot_20
python scripts/run_k2.py --manifest runs/k2_pilot_20/manifest.json --output runs/k2_repeat
python -m unittest discover -s tests -p "test*.py"
```

Lần chạy mới cần thư mục chưa tồn tại. Mặc định đọc `data/processed/k1/selection_ablation/S5`. Đổi bằng `--source` trỏ đến thư mục có summary.json và k1_captions.jsonl. Runner kiểm tra các cờ S5, trọng số OR5I, schema k1-complete/2.0 và toàn bộ ID dev. Chỉ chọn generation_status ok có aggregated_caption khác rỗng. Không có manifest thì lấy mẫu không hoàn lại trên ID tăng dần bằng random.Random(seed), mặc định 20. Manifest chứa vg_image_ids duy nhất theo thứ tự muốn chạy, --limit lấy phần đầu. Seed điều khiển cả lấy mẫu và sinh.

[Prompt cố định](../src/kg_captioning/refinement/prompts.py) chỉ nhận aggregated_caption sau tiền tố `Caption: `. Không chuyển graph, ảnh, ID, facts, lịch sử hay COCO vào request. Client kiểm tra /api/version và /api/tags trước khi gọi tuần tự http://127.0.0.1:11434/api/generate. Không tải model. Mặc định stream false, keep_alive 10m, temperature 0, num_ctx 2048, num_predict 96, seed 42, --timeout 120 giây. Ollama tự phân bổ CPU/GPU.

## Kết quả và phục hồi

- manifest.json lưu ID và seed. config.json lưu cấu hình, prompt, Git HEAD lúc bắt đầu, phiên bản Ollama, digest và SHA-256 của tệp K1. HEAD không bao gồm mã chưa commit.
- warmup.json lưu riêng lần làm nóng gần nhất khi còn mẫu cần chạy. Dùng ID hợp lệ nhỏ nhất ngoài mẫu nếu có. Warm-up lỗi thì dừng trước pilot.
- results.jsonl lưu một dòng mỗi ảnh, thay tệp nguyên tử sau từng mẫu. raw_response là văn bản response chưa trim. Chỉ success có k2_caption. Caption đầu vào rỗng là skipped, done_reason length là truncated, lỗi HTTP, JSON, timeout hoặc câu trả về rỗng là failed. K1 luôn được giữ nguyên. Thời lượng Ollama đổi từ ns sang ms bằng phép chia cho 1.000.000. Trường thiếu dùng null.
- --resume đối chiếu đầu vào, manifest và cấu hình, bỏ qua success, thử lại các mẫu khác. Chỉ chạy một tiến trình mỗi thư mục. Nếu cấu hình thay đổi, dùng thư mục mới.
- comparison.csv và summary.json tổng hợp sau khi chạy xong. So sánh chuỗi, số từ tách theo khoảng trắng và tốc độ tổng token trên tổng giây giải mã dùng các cặp thành công. Latency đo phía client trên các request đã gửi, P95 theo hạng ceil(0,95 × n). Ngoại suy từ trung bình nhân số caption hợp lệ. Tất cả loại warm-up.
- Thành công kỹ thuật chưa đảm bảo đúng nghĩa. Đọc từng cặp sau sinh, đối chiếu selected facts khi cần và ghi riêng đánh giá của người hoặc agent. report.md trong lần pilot là đánh giá riêng, không do CLI tự sinh. Các tệp trong runs/ được Git bỏ qua.
