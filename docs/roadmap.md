# Lộ trình nghiên cứu

**Đã hoàn thành** pipeline đến **K1** (`KG Template → KG Normalization → Object Ranking → Content Selection → Template Rule → Fragment Generation → Content Aggregation → K1`). **Bước tiếp theo** là triển khai `LLM Refinement → Fact Verification → Evaluation`.

| Thứ tự | Công việc | Trạng thái & kết quả |
|---|---|---|
| 1 | Xác định ý nghĩa Object Ranking | Đã xong. Tách biệt độ nổi bật theo KG khỏi xác suất nhắc đến của con người. Chỉ dùng dữ kiện KG và kích thước ảnh VG. |
| 2 | Khảo sát Spatial & Graph Features | Đã xong ([feature_survey_report.md](../reports/k1/feature_survey_report.md)): đo phân phối, tương quan, hộp lỗi, nút cô lập, đồng hạng trên 108.077 VG và 50.918 ảnh evaluable. |
| 3 | Đặc tả & triển khai OR0–OR5 & OR5I | Đã xong ([kg_ranking.py](../src/kg_captioning/graph/kg_ranking.py)): `OR0–OR5` và bản cải tiến `OR5I` (`area_salience`, `center`, `relative_degree`, `fg_prior`) giảm thiên lệch bối cảnh. |
| 4 | Entity Deduplication & Ranked KG | Đã xong ([entity_dedup.py](../src/kg_captioning/graph/entity_dedup.py)): gom cụm box đồng sở chỉ bảo thủ (`1,518` cụm trên `dev_500`, `0` unsafe merges), bảo toàn ID gốc và `sources[]`. |
| 5 | Content Selection (Action Salience) | Đã xong ([content_selection.py](../src/kg_captioning/selection/content_selection.py)): chọn đối tượng chính, tối đa 3 quan hệ ưu tiên hành động động, lọc thuộc tính lặp và gán `fact_id`. |
| 6 | Template Rule Library & Fragment Generation | Đã xong ([template_rules.py](../src/kg_captioning/generation/template_rules.py), [rule_generator.py](../src/kg_captioning/generation/rule_generator.py)): 21 template tổng quát và quy tắc hình thái (bao gồm sửa lỗi *pluralia tantum*). |
| 7 | Content Aggregation & K1 Baseline (`v0.1.0-k1`) | Đã xong ([content_aggregator.py](../src/kg_captioning/generation/content_aggregator.py)): tổng hợp mệnh đề/đa câu với đồng sở chỉ theo `object_id`, kiểm chứng ablation `E0–E4` và `K1_final` ([ablation_e0_e4_report.md](../reports/k1/ablation_e0_e4_report.md), [final_implementation_report.md](../reports/k1/final_implementation_report.md)). |
| 8 | Content Selection Refinement (`S0–S5`) & Validation | Đã xong ([content_selection.py](../src/kg_captioning/selection/content_selection.py), [content_selection_refinement.md](../reports/k1/content_selection_refinement.md)): phạt trùng lặp ngữ nghĩa (`S1`), phạt lặp bộ phận (`S2`), thưởng chủ thể thích nghi (`S3`), đa dạng/IG (`S4`), phối hợp `with` & chuẩn hóa từ vựng bề mặt (`S5`), kiểm chứng trên `dev_500` và tập độc lập `val_500`. |
| 9 | LLM Refinement | Chờ triển khai: tinh chỉnh diễn đạt câu K1 mà không thêm dữ kiện ngoài KG. |
| 10 | Fact Verification & Evaluation | Chờ triển khai: đối chiếu dữ kiện sau LLM và đánh giá K1 vs câu cải thiện trên MS COCO. |

Xem [thiết kế nghiên cứu](research.md) và [hợp đồng dữ liệu](architecture.md).
