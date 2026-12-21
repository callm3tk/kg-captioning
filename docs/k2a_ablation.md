# K2a v1 · Tách tác động của chỉ dẫn bổ sung

K2a dùng đúng 20 caption tiếng Anh của K1, theo thứ tự trong `reports/k2/pilot_v1/manifest.json`. Mỗi lần gọi chỉ có một chuỗi K1. ID dùng để ghép kết quả ở máy cục bộ. Model không nhận facts, đồ thị, ID, ảnh, nhãn, tham chiếu COCO hay câu do các phương pháp khác sinh ra.

## Thiết kế

- `src/kg_captioning/refinement/k2a_refiner.py` dùng lại `OllamaClient` và `refine`. Phần system bắt đầu bằng toàn bộ K2, tiếp theo là phần áp dụng được khi chỉ có văn bản của K2b. Phần user giữ `Caption: {k1_caption}`. Phiên bản là `k2a-v1`.
- `scripts/run_k2a.py` xác minh manifest, K1 và thiết lập K2. Cấu hình lưu prompt, Git HEAD, SHA-256 của hai tệp nguồn K2a, đầu vào và digest của model. Khi chạy thật, script kiểm tra digest tại Ollama. Warm-up dùng một câu ngoài pilot từ S5 cục bộ. Mọi thống kê loại warm-up.
- `experiments/evaluation/evaluate_k2a.py` chuyển tên trường ứng viên sang định dạng Evaluation v1.1 trong thư mục tạm và đối chiếu inventory với K1. Nhãn K2a được lập riêng trước khi so sánh. Đối chiếu với 94 object, 63 attribute, 54 relation và 9 number. Fact còn mơ hồ vẫn ở mẫu số.
- `experiments/evaluation/compare_k2_ablation.py` ghép đúng ID, kiểm tra cấu hình và checksum, tính lại điểm của cả ba nhánh và xác minh với điểm đã lưu. Tệp `prompt_diff.md` chứa nguyên văn từng prompt và ba bản diff. Phép K2b − K2a bao gồm cả cách trình bày và hướng dẫn dùng ngữ cảnh.

## Pilot v1 đã đóng băng

- [K2a](../reports/k2a/pilot_v1/) giữ nguyên byte của config, manifest, kiểm tra đầu vào, warm-up riêng, kết quả sinh, thống kê, nhãn agent và điểm Evaluation v1.1. Config chứa prompt, model digest và SHA-256 của mã sinh. Manifest trùng byte với K2, dùng chung một Git blob.
- [Bảng chỉ số](../reports/k2_ablation/pilot_v1/metrics.csv) có 31 dòng và ba cột chênh lệch. [Chuyển trạng thái](../reports/k2_ablation/pilot_v1/paired_transitions.csv) có 60 cặp, gồm 20 ID cho mỗi phép đối chiếu.
- [Kết quả ghép cặp](../reports/k2_ablation/pilot_v1/metrics.json) lưu ba ma trận trong `transitions`, các nhóm sửa câu, điểm ngôn ngữ, thời gian, token và thông tin lần chạy. Trong từng ma trận, hàng là trạng thái trước và cột là trạng thái sau. Ví dụ `K2b-K2a` đọc từ K2a sang K2b. Trường `score_sources` dẫn đến các khối điểm chi tiết có sẵn theo cú pháp đường dẫn tương đối từ gốc repo và JSON Pointer.
- Các tệp gốc ghi HEAD tại lúc đo và trạng thái cây làm việc lúc đó. Trong metadata của điểm K2a, các đầu vào mang tiền tố `runs/k2a_pilot_20/` nằm tại `reports/k2a/pilot_v1/`. Checksum trong hai tệp `sha256.json` và đường dẫn đầu vào của bản so sánh đều tính từ gốc kho.

| Kết quả trên 20 ID | K2 | K2a | K2b |
|---|---:|---:|---:|
| Fact được bảo toàn | 198/220 | 208/220 | 215/220 |
| PASS / FAIL / AMBIGUOUS | 8 / 7 / 5 | 11 / 5 / 4 | 16 / 2 / 2 |
| Trùng K1 / chỉ sửa mạo từ | 2 / 0 | 5 / 1 | 6 / 4 |
| Độ trôi chảy trên 5 | 4,10 | 3,85 | 3,75 |

Đây là kết quả của coding agent, có biết phương pháp. K2a được đánh giá riêng trước khi ghép ba nhánh. K2b có nhiều PASS nhất, đồng thời một nửa số câu của K2b trùng K1 hoặc chỉ thay mạo từ. K2 đạt điểm trôi chảy cao nhất. Pilot nhỏ và chưa có đánh giá của người chấm.

## Tái lập ngoại tuyến

Chạy từ gốc bản clone đã cài dự án ở chế độ editable. Có thể kiểm tra SHA-256 bằng PowerShell trước khi chấm lại.

```powershell
foreach ($arm in 'k2a', 'k2b', 'k2_ablation') {
    $checks = Get-Content -Raw "reports/$arm/pilot_v1/sha256.json" | ConvertFrom-Json
    foreach ($entry in $checks.PSObject.Properties) {
        $actual = Get-FileHash -LiteralPath $entry.Name -Algorithm SHA256 -ErrorAction Stop
        if ($actual.Hash -ne $entry.Value) { throw "Sai SHA-256 $($entry.Name)" }
    }
}
```

Các lệnh dưới đây chỉ đọc kết quả sinh và nhãn đã commit. Không cần Ollama, dataset, thư mục runs ban đầu hay nhãn của người chấm. Dùng thư mục đầu ra mới nếu đã chạy trước đó.

```powershell
python -m experiments.evaluation.evaluate_k2a --pilot reports/k2a/pilot_v1 --review reports/k2a/pilot_v1/agent_review.jsonl --output runs/k2a_eval_replay
python -m experiments.evaluation.compare_k2_ablation --pilot reports/k2a/pilot_v1 --evaluation runs/k2a_eval_replay --output runs/k2_ablation_replay
```

So sánh khối `coding_agent` trong điểm K2a, khối `transitions` trong điểm ghép cặp và nội dung hai CSV đã đóng băng. Metadata thời điểm, HEAD, đường dẫn đầu vào và trạng thái Git có thể khác. Lần chạy tạo lại bảng bốn caption, bản diff prompt và cặp tệp chấm mù trong thư mục đầu ra mới. Không đưa biểu mẫu hay bảng ánh xạ vào Git.

## Chạy mới hoặc tiếp tục khi cần

```powershell
python scripts/run_k2a.py --dry-run --output runs/k2a_check
python scripts/run_k2a.py --output runs/k2a_new
python scripts/run_k2a.py --resume --output runs/k2a_new
```

Dry-run chỉ kiểm tra đầu vào và giới hạn context. Lần chạy mới cần S5 cục bộ, Ollama và đúng model trong config. Resume kiểm tra cấu hình, manifest và các dòng đã lưu rồi tiếp tục từ dòng thiếu. Khi đánh giá kết quả mới, chỉ dùng nhãn được lập cho chính các cặp K1/K2a đó. Có thể dùng `--pilot` để chỉ thư mục pilot ở cả hai lệnh đánh giá.

## Chấm mù

Chỉ giao `human_review.csv` cho người chấm. Giữ riêng `private_mapping.csv`, bảng đối chiếu, báo cáo và đánh giá của agent. Seed 42 xáo trộn các khối ứng viên. Mỗi mã có nhiều dòng fact cùng một caption. Đánh dấu một trong bốn trạng thái cho mỗi fact. Ghi nội dung bổ sung không được K1 hỗ trợ và điểm ngôn ngữ một lần trên dòng đầu của mỗi mã.

Năm điểm từ 1 đến 5 lần lượt là độ đúng ngữ pháp, độ trôi chảy, mạch lạc, mức tránh lặp và độ tự nhiên. Điểm 5 là tốt nhất ở cả năm tiêu chí. Chấm mức trung thành với K1 riêng với chất lượng diễn đạt. Không suy đoán từ ảnh hoặc dữ liệu ngoài K1.

Kết quả chấm mù hiện để trống. `coding_agent` là nguồn đánh giá của pilot. Tỷ lệ PASS phản ánh mức giữ thông tin trong K1. Việc một câu giữ nguyên K1 cũng có thể giữ nguyên lỗi chính tả và lặp từ.
