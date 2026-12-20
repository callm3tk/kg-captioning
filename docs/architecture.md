# Kiến trúc và ranh giới dữ liệu

| Bước | Nhận | Trả |
|---|---|---|
| KG Template | Một scene graph gốc từ Visual Genome | Quy ước ID ảnh, đối tượng, thuộc tính, hộp và cạnh có hướng |
| KG Normalization | Graph gốc | Graph chuẩn hóa, nguồn của từng cạnh, danh sách lỗi |
| Object Ranking | Graph chuẩn hóa và kích thước VG | Ranked KG (`OR0–OR5`, `OR5I`) có điểm, thứ hạng và đặc trưng |
| Entity Deduplication | Ranked KG | Ranked KG đã gom cụm box đồng sở chỉ (`alias_object_ids`, `dedup_summary`), remap cạnh và bảo toàn `sources[]` |
| Content Selection | Ranked KG (sau Dedup) | Tập dữ kiện đa quan hệ (`S0` hoặc `S1–S4`: phạt trùng ngữ nghĩa, phạt lặp bộ phận, thưởng chủ thể thích nghi, Information Gain & đa dạng thực thể, `score_breakdown`, `candidate_trace`), thuộc tính sạch và thứ tự diễn đạt |
| Template Rule | Loại dữ kiện và điều kiện ngữ pháp | Thư viện 21 mẫu tổng quát, điều kiện áp dụng và quy tắc hình thái |
| Fragment Generation | Kế hoạch nội dung và Template Rule | Các câu/cụm thành phần (`generated_fragments`) kèm `rule_id` và `fact_ids` |
| Content Aggregation | Các fragment thành phần | Câu ghép/đa câu mạch lạc, đồng sở chỉ theo `object_id`, bảo toàn toàn bộ dữ kiện |
| K1 | Đầu ra Content Aggregation | Caption K1 bằng tiếng Anh, `applied_rules`, `covered_fact_ids`, `fact_provenance`, `processing_time` |
| LLM Refinement | K1, dữ kiện có nguồn, ảnh gốc nếu cấu hình đa phương thức | Caption cải thiện cùng phiên bản mô hình và prompt |
| Fact Verification | Caption cải thiện và `fact_provenance` của K1 | Kiểm tra đối chiếu dữ kiện, phát hiện sai lệch hoặc thêm thông tin ngoài KG |
| Evaluation | Caption đã đóng băng, cặp ID, caption gốc MS COCO | So sánh K1 và câu cải thiện trên cùng ảnh |

## Schema đang dùng

KG Template là quy ước dữ liệu trong [normalize_graph.py](../src/kg_captioning/graph/normalize_graph.py). Mỗi dòng `data/processed/normalized/full/graphs.jsonl` chứa `image_id, source, objects, relationships`. Object có `object_id, label, names, raw_names, attributes, raw_attributes, synsets, bbox`. Hộp dạng `x,y,w,h` theo pixel VG hoặc null. Quan hệ có `subject_id, predicate, object_id, sources`. Mỗi nguồn lưu ID, predicate gốc và synsets. Các cạnh trùng sau chuẩn hóa được gộp nhưng giữ nguồn. Giữ chiều cạnh dù object đích xếp cao hơn chủ thể.

Kích thước được lấy từ `data/raw/image_data.json` theo `image_id`. Chỉ chuyển width và height sang tính đặc trưng. Không dùng kích thước COCO để chuẩn hóa hộp VG.

## Ranked KG và K1 Schema

Mỗi dòng Ranked KG ứng với một cặp `(image_id, method)` trong [kg_ranking.py](../src/kg_captioning/graph/kg_ranking.py) (`schema_version="ranked-kg/1.0"`). Giữ nguyên graph chuẩn hóa và thêm các trường sau.

| Trường | Quy ước |
|---|---|
| schema_version, method, config_hash | Phiên bản schema nội bộ, `OR0–OR5`/`OR5I`, checksum cấu hình |
| width, height | Kích thước ảnh VG |
| ranking[] | Một bản ghi cho mỗi object_id trong ảnh, không bỏ đối tượng cô lập |
| ranking[].features | `area`, `center`, `distinct_neighbors`, `in_degree`, `out_degree`, `graph_score`, `predicate_diversity` (cùng `area_salience`, `relative_degree`, `fg_prior` cho `OR5I`). Dữ liệu thiếu dùng null |
| ranking[].score, rank, flags | Điểm hữu hạn, hạng bắt đầu ở 1, cờ thiếu hộp, không có cạnh hoặc fallback |
| ranking[].contributions | Đóng góp của từng đặc trưng sau chuẩn hóa, để tính lại điểm |

Đồng điểm nhận cùng hạng, sắp theo `object_id` để tái lập.

Mỗi dòng K1 trong [content_aggregator.py](../src/kg_captioning/generation/content_aggregator.py) (`schema_version="k1-complete/2.0"`, đọc từ `selected-facts/2.0` và `k1-fragments/2.0`) lưu đầy đủ `image_id`, `ranking_method`, `ranked_objects`, `selected_facts`, `applied_rules`, `generated_fragments`, `aggregated_caption`, `covered_fact_ids`, `uncovered_fact_ids`, `fact_provenance`, `generation_status` và `processing_time`. Ảnh không sinh được câu ghi rõ `generation_status="error"` và `error_reason`.

## Cô lập Evaluation

- `prepare_alignment.py` quản lý đường dẫn và checksum. `match_vg_coco.py` dựng bảng ghép một-một. `verify_dataset_alignment.references` chỉ đọc annotation COCO gốc và cặp ID ảnh đã chọn để dựng danh sách tham chiếu. Không cần file COCO Entities khi chạy các bước này.
- `data/processed/alignment/matched_images.jsonl` là bảng đối chiếu ảnh. Khi cần giới hạn danh sách ảnh, chỉ truyền ID VG cho bộ sinh. Không dùng `caption_count`, `entity_key`, văn bản, detection hay thống kê caption để tính điểm, lập kế hoạch, điền mẫu, tổng hợp hoặc tạo prompt.
- Chỉ ghép văn bản sau khi đã lưu các câu dự đoán. `matched_captions.jsonl` là bản lịch sử để kiểm tra. Không nối thêm `unresolved_captions.jsonl` vì trùng ID. Không lấy `region_descriptions.json` làm nguồn diễn đạt.
- Các script sinh câu không được import module đánh giá hay đọc kho lưu trữ. Kiểm thử cô lập bằng `tests/test_k1_pipeline.py` và `tests/test_alignment.py`.
