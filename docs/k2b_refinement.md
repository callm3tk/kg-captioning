# K2b v1 · Tinh chỉnh có dữ kiện K1

K2b kiểm tra liệu biểu diễn cấu trúc đi kèm hướng dẫn về dữ kiện có giúp giữ nghĩa khi viết lại K1. Đối chứng K2 đã đóng băng tại af4974c. Thiết kế này thay đổi cả ngữ cảnh và chỉ dẫn nên không tách được hiệu ứng riêng của hai thành phần.

## Ranh giới dữ liệu và phép kiểm tra trước sinh

- Đầu vào là reports/k2/pilot_v1/k1.jsonl và manifest.json theo đúng thứ tự. Dùng cấu hình pilot_v1_config_portable.json và checksum pilot_v1_sha256_portable.json. Runner kiểm tra hash snapshot và manifest. K1 S5 đầy đủ ở máy chỉ cần để lấy warm-up riêng theo quy tắc K2 (ID hợp lệ nhỏ nhất ngoài mẫu).
- Serializer duyệt selected_facts.facts theo thứ tự K1, lấy covered_fact_ids trừ uncovered_fact_ids. Cạnh phải khớp triple có hướng trong fact_provenance. Kiểm tra bề mặt nhãn, thuộc tính và predicate trong câu, cho phép dạng từ của template K1. Thiếu căn cứ thì dừng trước sinh, không tự cắt fact. Cách kiểm tra từ này là rào chắn cho pilot, chưa xử lý hết biến thể cú pháp hay gắn đúng vai nếu metadata K1 sai.
- Mỗi ID được gán E1, E2… theo lần đầu gặp. Một cạnh đăng ký chủ thể trước đích. Mỗi mảng entities bắt đầu bằng nhãn nguyên văn rồi đến từng thuộc tính đã chọn. Mỗi bộ ba có thứ tự chủ thể, predicate, đích. PLURAL được ghi bằng khóa JSON chữ thường plural nếu có căn cứ từ hình thái K1 hoặc hòa hợp động từ. Giữ dạng danh từ, không suy số cá thể từ ID. Không tách thuộc tính nhúng thủ công.
- Mapping gốc và ID fact chỉ nằm trong provenance. Payload chỉ có system, prompt và cấu hình K2. Không chuyển ảnh, box, graph, ranking, COCO, caption K2, nhãn review hay file inventory_review. Module generation không import evaluation. Review được chạy ngoại tuyến sau khi đã ghi kết quả.
- K2b dùng lại OllamaClient, refine, các tiện ích ghi nguyên tử và thống kê của K2. Mỗi request độc lập, tuần tự. Không tự retry. Resume kiểm tra manifest, thứ tự, K1, facts, mapping, phiên bản prompt, hash code, cấu hình, digest và commit. Mọi lần thử đã ghi đều được giữ, kể cả lỗi. Một tiến trình cho một thư mục. Kết quả được lưu sau từng mẫu.
- Qwen3 dùng byte-level BPE. Cận trên bảo thủ lấy tổng byte UTF-8 của system và user cộng 48 token dự phòng cho role, dấu phân cách và xuống dòng của template Qwen không tools. Thêm 96 token đầu ra rồi kiểm tra với 2048 trước HTTP. Không dùng cận này để báo cáo số token thực. dry_run.json chứa lỗi context overflow nếu có. Cận có thể từ chối một câu dài mà tokenizer thực tế vẫn chấp nhận.
- Model qwen3:4b-instruct-2507-q4_K_M, digest 0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0. Ollama 0.40.25, endpoint http://127.0.0.1:11434/api/generate, timeout 120 s, stream false, keep_alive 10m, seed 42, temperature 0, num_ctx 2048, num_predict 96. Không cấu hình num_gpu.

## Prompt chính xác k2b-v1

Phần đầu là SYSTEM của K2 v1 nguyên văn. Sau hai ký tự xuống dòng, phần bổ sung bắt đầu từ “Additional factual context”. Không có ví dụ trong prompt. User template đổi cách xuống dòng và thêm khối JSON compact. Mỗi mẫu giữ duy nhất một caption trong request.

~~~text
You are an image caption refinement assistant.

Rewrite the provided image caption into natural,
grammatically correct and fluent English.

Requirements:
- Preserve every original object, attribute,
  quantity and relationship.
- Preserve the original meaning and spatial relations.
- Do not introduce new information.
- Do not infer actions, emotions, locations or context.
- Do not remove existing facts.
- Do not change the subject or object of a relationship.
- Correct grammatical and spelling errors.
- Reduce redundant wording only when no information
  is lost.
- Keep the caption concise and natural.
- Return only the rewritten caption.
- Do not provide explanations, comments or alternatives.

Additional factual context is provided as a
structured representation of the original caption.

Use these facts only to preserve the original
meaning during rewriting.

Entity identifiers are internal references.
Repeated identifiers refer to the same entity.
Different identifiers represent separate references
whose identity should not be assumed to be the same
or necessarily different in the real image.

Preserve the direction and meaning of relationships.
Do not infer a more specific action, ownership,
location or relationship than the provided facts.

Preserve explicit singular and plural distinctions.

Do not include entity identifiers, structured data
or explanations in the final answer.

Return only the rewritten English caption.
~~~

~~~text
Caption:
{k1_caption}

Structured facts:
{serialized_facts}
~~~

Ví dụ request đã gửi cho VG 2326018, trích sau sinh để kiểm tra.

~~~text
Caption:
A man holding a baby is sitting at a table. The man is wearing a white shirt.

Structured facts:
{"entities":{"E1":["man"],"E2":["baby"],"E3":["table"],"E4":["shirt","white"]},"relationships":[["E1","hold","E2"],["E1","sitting at","E3"],["E1","wear","E4"]]}
~~~

Mapping ngoài prompt là `{"E1":3291391,"E2":3291390,"E3":3291392,"E4":2876364}`.

## Chạy từ thư mục gốc

Python 3.11 và cài đặt editable theo README. Chạy lệnh dry-run và generation vào thư mục mới. Chỉ lệnh generation và resume cần Ollama Local. Một lần chạy mới cần K1 S5 local đúng checksum. Để tái tính điểm chỉ dùng các kết quả đã lưu.

~~~powershell
python scripts/run_k2b.py --dry-run --output runs/k2b_repeat_dry
python scripts/run_k2b.py --output runs/k2b_repeat
python scripts/run_k2b.py --resume --output runs/k2b_repeat
python -m unittest discover -s tests -p "test*.py"
~~~

Chạy lại đánh giá ngoại tuyến với [pilot K2b đã đóng băng](../reports/k2b/pilot_v1). Không cần thư mục runs gốc. Tệp config.json chứa prompt và model digest. Các tệp config.json và metrics.json giữ provenance tại thời điểm đo, kể cả HEAD cũ, trạng thái dirty và tên đầu vào trong runs. Tệp sha256.json liệt kê đường dẫn tương đối để kiểm tra bản đã lưu cùng dữ liệu K2 dùng chung. Các bảng CSV và mẫu chấm mù được tạo lại khi chạy lệnh sau.

~~~powershell
python -m experiments.evaluation.compare_k2b --pilot reports/k2b/pilot_v1 --review reports/k2b/pilot_v1/agent_review.jsonl --output runs/k2b_scored_repeat
~~~

Với candidate mới, bỏ --review để tạo chẩn đoán và mẫu chấm mù. Tạo review độc lập trước khi chấm điểm vào thư mục khác.

~~~powershell
python -m experiments.evaluation.compare_k2b --pilot runs/k2b_repeat --output runs/k2b_repeat_diagnostics
~~~

## Đánh giá

Áp dụng [Evaluation v1.1](semantic_preservation_v1_1.md). Chỉ bước offline mới đọc inventory_review và review K2 đã đóng băng. So khớp 94 object, 63 attribute, 54 relation và 9 number, so toàn bộ fact ID và provenance hai nhánh. Adapter tạm thời đặt câu K2b vào trường candidate tên k2_caption của evaluator v1.1. Các tệp xuất dùng tên k2b_caption. Khi có request lỗi, xem coverage trong metrics.json. Các chỉ số đối chứng tính trên giao ID thành công, không chấm câu thay thế.

Mỗi dòng agent_review.jsonl chứa image_id, k1_caption, k2b_caption, source coding_agent, evidence, facts, additions theo quy tắc v1.1. Nhãn mới phải khớp nguyên văn cặp câu. Khối language gồm K1, K2 và K2b, mỗi phương pháp có năm điểm theo thứ tự grammar, fluency, coherence, non_redundancy và naturalness, kèm note chung. Chấm ngôn ngữ độc lập với fidelity. Điểm cao nghĩa là tốt hơn, kể cả mức ít lặp. Mốc 1 là lỗi hoặc khó đọc nghiêm trọng, 3 là hiểu được nhưng còn gượng, 5 là tự nhiên và rõ ở tiêu chí đó. Điểm 2 và 4 dùng cho các mức trung gian. Trung bình chỉ để mô tả. Agent biết phương pháp và đã tiếp xúc báo cáo K2 trước pilot. Không có người chấm trong số liệu này.

Chỉ chuyển human_review.csv cho người chấm. Mỗi mã tương ứng một candidate, đánh dấu đúng một cột trạng thái cho từng fact. Ghi claim thêm và điểm ngôn ngữ trên dòng đầu cùng mã. Giữ private_mapping.csv và các nhãn agent riêng. Xáo trộn theo khối bằng seed 42. Cờ blind_human_template chỉ áp dụng với CSV này.

P95 dùng hạng ceil(0,95 × n). Throughput bằng tổng eval_count chia tổng eval_duration tính bằng giây. prompt_eval_count và prompt_eval_cached_count là hai thống kê riêng của Ollama, không cộng lại. Unchanged là trùng nguyên văn sau khi bỏ khoảng trắng ngoài response. Phân nhóm thay đổi mạo từ chỉ là phân tích mô tả sau sinh. Không gán ý nghĩa thống kê hay suy ra độ đúng với ảnh.
