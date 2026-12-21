# Đánh giá bảo toàn ngữ nghĩa v1

Đây là bộ chỉ số đề xuất nội bộ. Fidelity đo mức độ giữ các khẳng định đã diễn đạt của K1. Đúng với ảnh cần kiểm chứng bằng ảnh, tương đồng COCO cần tham chiếu, còn chất lượng ngôn ngữ cần thang chấm riêng. Cả ba nằm ngoài phép đo này. Một lỗi chính tả giữ nguyên vẫn có thể đạt fidelity.

## Tái lập ngoại tuyến

Chạy từ thư mục gốc sau khi cài editable. Mỗi lệnh ghi vào thư mục mới.

~~~powershell
$p = "reports/k2/pilot_v1"
python -m experiments.evaluation.evaluate_semantic_preservation --output runs/k2_diagnostics_only
python -m experiments.evaluation.evaluate_semantic_preservation --review "$p/agent_review.jsonl" --output runs/k2_semantic_eval_repeat
python -m experiments.evaluation.evaluate_semantic_preservation --pilot $p --k1 "$p/k1.jsonl" --review "$p/agent_review.jsonl" --output runs/k2_snapshot_repeat
~~~

Hai lệnh đầu đọc runs/k2_pilot_20 và K1 S5 gốc. Lệnh cuối chỉ dùng [bản lưu gọn](../reports/k2/pilot_v1) gồm manifest, cấu hình, kết quả gốc, warm-up, thống kê, phần K1 cần thiết và nhãn agent tách riêng. Hai tệp pilot_v1_sha256_portable.json và pilot_v1_config_portable.json trong reports/k2 dùng đường dẫn tương đối. Checksum của các tệp gốc chỉ kiểm tra được khi có dữ liệu local tương ứng. HEAD khi chạy K2 chưa chứa mã refinement. Digest model lấy từ log, không truy vấn lại Ollama.

Để đánh giá biến thể khác, cung cấp manifest.json có vg_image_ids và results.jsonl đúng thứ tự, mỗi dòng gồm image_id, k1_caption, k2_caption (câu ứng viên) và status success. Từ chối cặp lỗi, thiếu, trùng hoặc khác K1 để tránh thay đổi mẫu số ngầm. Chọn tập hợp lệ và báo cáo riêng lỗi sinh trước khi chạy. Không chuyển nhãn giữa các biến thể.

## Đơn vị đánh giá

- Duyệt selected_facts.facts. Mỗi object ID làm đầu mút hoặc được chọn trực tiếp tạo một object. Giữ nguyên nhãn ghép như smiling woman. Không tự sinh thuộc tính thứ hai từ bên trong nhãn. Mỗi phần tử của attributes tạo một thuộc tính gắn ID, kể cả cụm nhiều từ. small và miniature là hai mô tả đã chọn, có thể phân biệt kích thước và loại mô hình.
- Mỗi cạnh là bộ ba có hướng. Khóa khử trùng trong một ảnh gồm loại, ID chủ thể, predicate chuẩn hóa chữ thường và khoảng trắng, ID đích. Gộp các nguồn trùng khóa. Với object, attribute và number, subject_id là ID thực thể mang đặc điểm. sources chứa các fact ID ban đầu và fact_provenance, kể cả triple và alias nếu có. ID riêng chỉ là các neo văn bản. Không suy ra số cá thể vật lý. Các cách diễn đạt tương đương ngoài chuẩn hóa cần kiểm tra khi review.
- Tách một claim plural cho danh từ có dấu hiệu số nhiều, gồm bất quy tắc và sheep đi cùng are. Loại các dạng như pants và jeans. Không suy số đếm từ mạo từ hay số ID. Từ chỉ lượng như triple đã là attribute, không đếm lại. Đây là quy tắc tiếng Anh giới hạn, phải so với câu thực khi review.
- Dùng covered_fact_ids trừ uncovered_fact_ids, câu K1 không rỗng và ít nhất một nguồn đã phủ. Đây là tín hiệu từ generator. Đọc lại câu để loại lỗi coverage bằng K1_UNCOVERED, kể cả khi metadata ghi đã phủ. Không gán OMITTED cho phần này. Provenance thiếu được gắn cờ để rà soát. Không dùng toàn đồ thị.
- Đối chiếu từng fact với K2 theo vai nghĩa. PRESERVED khi được diễn đạt hoặc suy ra trực tiếp, OMITTED khi không còn thông tin, CONTRADICTED khi có khẳng định xung đột, AMBIGUOUS khi có nhiều cách hiểu hoặc thiếu căn cứ. Chuyển số nhiều sang số ít rõ trên cùng vai là xung đột về biểu đạt, mất hẳn cụm số nhiều là omission. Không suy ra mâu thuẫn thực tế trong ảnh.
- Liệt kê riêng từng nội dung tăng thêm có thể kiểm tra. SUPPORTED nếu được K1 bảo chứng, UNSUPPORTED nếu thêm cam kết thiếu căn cứ, AMBIGUOUS nếu phụ thuộc cách gắn nghĩa. Không thêm bản diễn đạt lại thuần túy. Quan hệ mạnh hơn có thể vẫn giữ quan hệ yếu và tạo một claim mới cho phần tăng thêm. Không cộng claim này vào tập K1. Mẫu số phụ thuộc việc reviewer tìm đủ claim mới.

## Chẩn đoán và review

Automatic tách từ, chuẩn hóa số và dạng động từ, dùng bảng đồng nghĩa ngắn, kiểm tra dấu hiệu thuộc tính, đối tượng và predicate. Đảo thứ tự có thể là bị động. Thiếu lượt nhắc cùng danh từ có thể là đại từ. Từ mới có thể chỉ là cách viết khác. LEXICAL_MATCH không xác nhận vai nghĩa. Tất cả vẫn là NEEDS_REVIEW cho tới khi có nhãn riêng. Các cờ có thể chồng lấn.

Đọc fact_inventory.jsonl, diagnostics.jsonl và hai CSV review. Xem từng nguồn, hai câu và các claim mới trước khi gán nhãn. Dùng [agent_review.jsonl](../reports/k2/pilot_v1/agent_review.jsonl) làm ví dụ schema. Khi chấm độc lập, bắt đầu từ kết quả chưa gán nhãn để tránh thiên lệch. Mỗi dòng JSON phải có image_id, k1_caption, k2_caption, source, evidence, facts và additions. facts ánh xạ từng fact_id tới chuỗi nhãn chính kèm mã lỗi cách nhau bằng khoảng trắng. additions là danh sách các object có claim, label, errors (mảng). Ghi dẫn chứng theo cặp trong evidence, chỉ rõ cụm gốc và cụm mới cho từng vấn đề. Dùng source coding_agent cho nhận xét agent. Chỉ người đã thực sự xác minh toàn bộ mới ghi human_verified trong bản riêng. CLI kiểm tra tính đầy đủ và nguồn đồng nhất, không xác thực danh tính người chấm. Chỉ báo cáo human_verified như kết quả chính thức. Không có review thì chỉ có chẩn đoán.

## Taxonomy và độ chắc chắn

Dùng cặp K1 → K2 làm evidence. Mức cao khi thể hiện trực tiếp ở câu, vừa khi dựa trên hàm ý thông thường, thấp khi còn nhiều cách gắn nghĩa. Với mã đi kèm AMBIGUOUS chỉ ghi nghi vấn. Cột ví dụ để trống bằng dấu — khi không thấy trường hợp phù hợp.

| Mã | Điều kiện ghi nhận | Loại trừ | Ví dụ pilot | Mức |
|---|---|---|---|---|
| OBJECT_OMISSION | Mất tham chiếu đối tượng | Đại từ rõ | 2357082 Giraffes → mất nhóm | Cao |
| ATTRIBUTE_OMISSION | Mất mô tả trên thực thể còn lại | Mô tả đồng nghĩa | — | Cao |
| RELATION_OMISSION | Mất cạnh đã diễn đạt | Đổi thể, giữ vai | 2357082 Giraffes are eating hay → mất cả mệnh đề | Cao |
| OBJECT_ADDITION | Xuất hiện đối tượng mới | Tên gọi khác cùng vật | — | Cao |
| ATTRIBUTE_ADDITION | Thêm đặc điểm không được bảo chứng | Tính từ đã có trong nhãn | — | Cao |
| RELATION_ADDITION | Thêm hành động, liên hệ hay vị trí | Quan hệ đã hàm chứa | 2390803 woman and pond → stands by | Cao |
| RELATION_DRIFT | Đổi nghĩa hoặc độ mạnh predicate | Đổi từ tương đương | 1592091 near → adjacent | Vừa |
| RELATION_REVERSAL | Đảo vai tác thể và đích | Bị động đúng vai như 2379999 | — | Cao |
| ENTITY_MERGING | Nhiều lượt nhắc riêng bị quy về một cụm, chưa có đồng tham chiếu rõ | Cùng chủ thể đã xác định như 2326018 | 1591845 hai a woman → một woman | Cao về văn bản, thấp về định danh |
| ENTITY_SPLITTING | Một thực thể thành nhiều vai độc lập | Lặp danh từ cùng tham chiếu | — | Vừa |
| NUMBER_DRIFT | Đổi hoặc mất số lượng có bằng chứng | Pluralia tantum | 2334766 shoes → the shoe | Cao |
| ATTRIBUTE_DRIFT | Thay giá trị hoặc gắn sai thực thể rõ ràng | Biến thể hình thái | — | Cao |
| UNSUPPORTED_INFERENCE | Câu mới khẳng định điều K1 không bảo chứng | Hệ quả trực tiếp | 2322916 a helmet → their helmet | Vừa |
| AMBIGUOUS_ALIGNMENT | Không quyết định được cách gắn hoặc đồng tham chiếu | Thay đổi cú pháp rõ nghĩa | 2335426 beams supporting bridge → supported by beams | Thấp về kết luận nghĩa |

## Công thức

Với ảnh i, Rᵢ là các fact nguyên tử K1 đã diễn đạt. Pᵢ, Oᵢ, Cᵢ, Aᵢ chia Rᵢ thành bốn tập preserved, omitted, contradicted và ambiguous. Rᵢᵗ và Pᵢᵗ giới hạn theo loại t. Bᵢ là các claim mới, Uᵢ và Dᵢ lần lượt là phần unsupported và ambiguous của Bᵢ. N là số cặp đã review. Dấu | | biểu thị số phần tử.

| Chỉ số | Tử số mỗi ảnh | Mẫu số mỗi ảnh |
|---|---|---|
| Object Preservation Rate | số Pᵢ thuộc object | số Rᵢ thuộc object |
| Attribute Preservation Rate | số Pᵢ thuộc attribute | số Rᵢ thuộc attribute |
| Relationship Preservation Rate | số Pᵢ thuộc relation | số Rᵢ thuộc relation |
| Number Preservation Rate bổ sung | số Pᵢ thuộc number | số Rᵢ thuộc number |
| Fact Preservation Rate | số Pᵢ | số Rᵢ |
| Fact Omission Rate | số Oᵢ | số Rᵢ |
| Unsupported Fact Rate | số Uᵢ | số Bᵢ |
| Contradiction Rate | số Cᵢ | số Rᵢ |
| Caption-level Semantic Preservation Rate | 1 nếu Rᵢ không rỗng, Pᵢ = Rᵢ và mọi claim mới đều supported, còn lại 0 | 1 |
| Entity Merging Rate | 1 nếu có ít nhất một mã ENTITY_MERGING ở mức văn bản, còn lại 0 | 1 |
| Ambiguity Rate | số Aᵢ | số Rᵢ |
| Ambiguity trên claim mới | số Dᵢ | số Bᵢ |

Với tử nᵢ và mẫu dᵢ, micro = Σnᵢ / Σdᵢ. Macro = Σ(nᵢ / dᵢ) / m trên m ảnh có dᵢ > 0. Mẫu số tổng bằng 0 hoặc m = 0 cho null. Chỉ số cấp câu có mẫu N và hai cách tính bằng nhau. Ambiguous ở lại mẫu số, không tính vào preserved. FAIL khi có omission, contradiction hoặc unsupported. Nếu không có lỗi chắc chắn nhưng còn ambiguous hoặc không có tham chiếu, câu là AMBIGUOUS. Còn lại PASS. Đếm mỗi mã lỗi tối đa một lần mỗi ảnh, không cộng các tỷ lệ đó.

## Đọc kết quả pilot

218 fact tham chiếu gồm 94 object, 61 attribute, 54 relation và 9 dấu hiệu số nhiều. Coding agent đánh dấu 196 preserved, 3 omitted, 1 contradicted và 18 ambiguous. Trong 12 claim mới, 6 unsupported và 6 ambiguous. Không có nhãn người. Có 8 PASS, 5 AMBIGUOUS và 7 FAIL. Tổng tình cờ bằng phân nhóm cũ nhưng bốn ảnh đổi nhóm. 2340944 và 1591845 chuyển sang chưa rõ do đồng tham chiếu. 2408011 và 1592091 chuyển thành FAIL theo quy tắc tách mức độ mạnh hơn của adjacent khỏi near. Cần người chấm phân xử quy ước này trước khi dùng làm tiêu chuẩn.
