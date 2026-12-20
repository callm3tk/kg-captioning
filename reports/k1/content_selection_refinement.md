# K1 Content Selection Refinement & Semantic Redundancy Reduction (`S0–S5`)

> **Phạm vi thực nghiệm:** Triển khai trên nhánh `feat/content-selection-refinement` xuất phát từ checkpoint `v0.1.0-k1` (`bc89a88`). Bảo toàn nguyên vẹn `E0_baseline`, `E1–E4` và `K1_final` (`data/processed/k1/K1_final/`). Toàn bộ quá trình xếp hạng, lựa chọn nội dung, sinh câu và tổng hợp đều hoạt động **100% bằng luật**, **không sử dụng LLM** và **không đọc caption tham chiếu MS COCO** khi sinh câu.

Toàn bộ kết quả định lượng và ví dụ chi tiết được lưu tại [selection_ablation_metrics.json](selection_ablation_metrics.json), [selection_regression_cases.json](selection_regression_cases.json) và thư mục [charts/](charts/).

---

## 1. Cơ sở khoa học & Chuẩn hóa Metric

### 1.1. Cơ sở khoa học tham khảo (Đã xác minh nguồn)
1. **Dale & Reiter (1995)** — *"Computational interpretations of the Gricean maxims in the generation of referring expressions"*, *Cognitive Science*, 19(2), 233–263, DOI: [10.1016/0364-0213(95)90018-7](https://doi.org/10.1016/0364-0213(95)90018-7):
   - Hỗ trợ nguyên lý **tiết kiệm thông tin (Brevity / Quantity)** khi lựa chọn dữ kiện và thuộc tính phân biệt: chỉ giữ bổ ngữ thực sự phân biệt giữa các thực thể (`walking small bear` vs `standing dark brown bear`), tránh lặp lại cùng khái niệm khi phần thêm vào không đem lại thông tin phân biệt (`burner` vs `gas burner`).
2. **Carbonell & Goldstein (1998)** — *"The Use of MMR, Diversity-Based Reranking for Reordering Documents and Producing Summaries"*, *SIGIR '98*, pp. 335–336, DOI: [10.1145/290941.291025](https://doi.org/10.1145/290941.291025):
   - Hỗ trợ nguyên lý **Maximal Marginal Relevance (MMR)**: ở bước chọn tuần tự $t \ge 2$, giá trị của ứng viên $r$ cần cân bằng giữa độ liên quan nội tại và **độ mới (novelty)** so với tập $S$ đã chọn. Các trọng số cụ thể dưới đây là tham số heuristic do nhóm khóa luận thiết kế riêng cho Scene Graph và được kiểm chứng bằng ablation, **không** tuyên bố lấy từ hai bài báo gốc.

### 1.2. Chuẩn hóa mẫu số & Đối chiếu `213` vs `237`
- **Tổng quan `dev_500`:** `500` ảnh `val2014` (`dev_vg_ids.json`) → **`497` graph hợp lệ** (`ok_images`), **`3` empty graphs** (`2331582, 2392218, 2399515`), **`484` graph có cạnh** (`edged_denom`), `13` graph không cạnh.
- **Đối chiếu `213` vs `237`:** `237` là số ảnh có ít nhất 1 cạnh có `classify_predicate_salience(pred)[0] == 'dynamic_action'` với 2 đầu mút không thuộc `PLACEHOLDER_LABELS` (`205` ảnh không tính `hold/holding` + `32` ảnh chỉ có `hold/holding`). Định nghĩa `ACTION_VERBS` cũ chỉ phủ `157` ảnh (hoặc `213` ở bộ đếm thủ công kiểm toán ban đầu trước khi có `classify_predicate_salience`). Tất cả metric `S0–S5` khóa cố định mẫu số `dyn_denom = 237` trên `dev_500` (và `233` trên `val_500`).
- **Quy tắc mẫu số sạch:** Metric về đa dạng cạnh (`primary_only_rate`, `mean_unique_entity_type_count`, `mean_unique_predicate_count`, `top3_coverage`) chỉ tính trên **`edged_denom`** (`484` ở `dev_500`, `482` ở `val_500`), **không** đưa 13 graph không cạnh vào mẫu số.
- **Cải tiến chỉ số *Dynamic Action Realization*:** Giữ nguyên chỉ số 4 ký tự cũ (`dynamic_action_realization_4char_rate`, bị bỏ sót `ride` → `"is riding"`) đồng thời bổ sung `dynamic_action_realization_morph_rate` nhận diện biến hình thái chuẩn tắc (`ride/riding/rides`).

---

## 2. Thiết kế thuật toán `S1–S5` (Công thức & Tham số thực tế)

Với mỗi quan hệ ứng viên $r = (s, p, o)$ tại bước chọn tuần tự khi tập quan hệ đã chọn là $S$:

$$\text{FinalScore}(r \mid S) = \text{BaseScore}(r) + \text{AdaptivePrimaryBonus}(r, S) + \text{InformationGain}(r, S) + \text{DiversityBonus}(r, S) - \text{SemanticRedundancyPenalty}(r, S) - \text{PartWholePenalty}(r, S)$$

Trong đó `BaseScore(r)` tách hoàn toàn phần thưởng `primary_object_id` để tránh cộng trùng.

1. **`S1` — Canonical Semantic Redundancy Penalty (`_sem_redundancy_pen` trong [content_selection.py](../../src/kg_captioning/selection/content_selection.py)):**
   - Sử dụng khóa ngữ nghĩa quy chuẩn không nhúng thuộc tính:
     - Nhánh 1 — Cùng `(subject_id, canon_pred, canon_obj_label)` (ví dụ `stove --with--> burner` & `gas burner`): phạt `-3.5` nếu `IoU(obj_1, obj_2) >= 0.45`; `-2.8` nếu thuộc tính bao hàm nhau (`∅ ⊆ {gas}`); chỉ phạt nhẹ `-0.7` nếu box rời (`IoU < 0.45`) và có thuộc tính phân biệt trái nghĩa/khác biệt thực sự (`walking small bear` vs `standing dark brown bear` trên `2414669`).
     - Nhánh 2 — Cùng `(canon_subj_label, loose_pred, object_id)` (`2370718` `cable box on tv`): phạt `-3.2` (`IoU >= 0.45`), `-2.2` (bao hàm thuộc tính), hoặc `-0.6` (phân biệt thuộc tính).
     - Nhánh 3 — Cùng mẫu ba `(canon_subj_label, canon_pred, canon_obj_label)` khác cả hai ID (`2357082`): `-0.5` nếu có thuộc tính đối lập (`red car` vs `blue car`), `-2.0` nếu trùng khít mô tả.
2. **`S2` — Part–Whole Repetition Penalty (`_pw_pen`):**
   - Phân loại quan hệ (`_relation_semantic_kind`): tách riêng `part_whole` (`has/with/of/part of` nối vào danh từ bộ phận `PART_COMPONENT_NOUNS` như `burner, knob, wing, belly, handle, wheel, head, water line`), **không** phạt nhầm `clothing` (`wear shirt`), `social_association` (`bear with bear`), hay quan hệ không gian phân biệt vị trí (`wheel on front of motorcycle` vs `wheel on back of motorcycle`).
   - Áp dụng suy giảm biên khi cùng một thực thể cha `whole_id` đã có $k \ge 1$ quan hệ bộ phận được chọn: $\text{PartWholePenalty} = 2.2 \times k$.
3. **`S3` — Adaptive Primary Object Bonus (`_adaptive_prim_bonus`):**
   - Thay khoản thưởng cứng `+1.5 / +0.7` của `S0` bằng hệ số theo loại vị từ: `dynamic_action = 1.0`, `posture/verbal/passive/finite = 0.75`, `specific_spatial = 0.60`, `apparel_state = 0.55`, `general_spatial = 0.45`, `possessive_assoc = 0.25`, và **`part_whole = 0.10`** (`+0.15` thay vì `+1.5`).
   - Áp dụng suy giảm theo số lần `primary_id` đã xuất hiện trong $S$: hệ số `1.0` ($m=0$), `0.70` cho `dynamic_action` / `0.35` cho loại khác ($m=1$), và `0.40` / `0.0` ($m \ge 2$). Không thay đổi điểm `OR5I`.
4. **`S4` — Entity Diversity & Information Gain (`diversity_gain=True`):**
   - Chỉ thưởng Information Gain khi cạnh đủ giá trị mô tả (`cat_base >= 2.2` và không phải `part_whole`): tối đa `+0.50` cho thực thể nền-trước chưa xuất hiện (`+0.30` nếu Top-10, `+0.15` ngoài Top-10) + `+0.35` khi mở ra `canonical_entity_type` mới.
   - Giữ điều kiện chống lạc hướng (ngắt kết nối ngoài Top-5 trừ `-3.0` cho non-dynamic), không double-count phạt `-1.2` cho `(sid, canon_p)` khi `sem_pen > 0`, và đặt ngưỡng utility `< 1.2` để không ép đủ 3 cạnh khi phần còn lại là dư thừa.
5. **`S5` — Coordinated `with` Aggregation & Grounded Lexical Fix ([content_aggregator.py](../../src/kg_captioning/generation/content_aggregator.py), [rule_generator.py](../../src/kg_captioning/generation/rule_generator.py)):**
   - Cho phép `_try_merge_pair` gộp các fragment `special_mode='with'`: (a) phối hợp hai thực thể phân biệt cùng chủ thể (`"There is a large brown bear with a walking small bear and a standing dark brown bear."` qua `TR_AGG_SHARED_PRED_COORD`), (b) gắn modifier tiền/hậu danh từ cho chủ thể (`"Cabinets with silver handles are under a white ceramic sink."` qua `TR_2REL_SUBJ_MOD_ACTION`), và (c) mở rộng bổ ngữ cho tân ngữ (`"A tv is above a black piano with white keys."` qua `TR_2REL_OBJ_LOC_EXT`), kèm sắp xếp 3 mảnh để không bỏ sót câu `"is with"`.
   - **Tách riêng Lexical Fix (`lexical_fix=True`):** Chỉ áp dụng trên chuỗi hiển thị tiếng Anh tại `format_np`/`resolve_surface_label` (`halfeaten` → `half-eaten`, `camoflaged` → `camouflaged`, bỏ dấu chấm thừa cuối thuộc tính như `white.`), giữ nguyên 100% giá trị trong `selected_attributes` để không phát sinh `unsupported_facts`.

---

## 3. Kết quả Ablation `S0–S5` trên `dev_500` (và tách riêng `S5_agg_only`)

| Cấu hình | `ok/500` | B. Sem Rel Dup (`same_subj`) ↓ | F. PW Overdesc ↓ | E. Sent Red ↓ | Unnatural `is with` ↓ | Grammar Err ↓ | `Primary-Only` (`n=484`) ↓ | Unique Types ↑ | Dyn Action Sel (`n=237`) ↑ | `BG Prim` ↓ | Unsup / Dir | Avg Words | Avg Time (`ms`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| **`S0` (`K1_final`)** | 497 | 30 (`8`) | 5 | 10 | 9 | 1 | 169 (34.9%) | 4.229 | 236 (99.6%) | **4** | `0 / 0` | 20.17 | **9.18** |
| **`S1` (+ Sem Penalty)** | 497 | **12 (`1`)** | 5 | 8 | 10 | 1 | 164 (33.9%) | 4.271 | 236 (99.6%) | **4** | `0 / 0` | 20.16 | 11.26 |
| **`S2` (+ PW Penalty)** | 497 | **12 (`1`)** | **3** | 8 | 9 | 1 | 163 (33.7%) | 4.275 | 236 (99.6%) | **4** | `0 / 0` | 20.17 | 19.84 |
| **`S3` (+ Adapt Bonus)** | 497 | 14 (`1`) | 5 | 8 | 4 | 1 | 91 (18.8%) | 4.372 | **237 (100%)** | 7 | `0 / 0` | 20.49 | 11.28 |
| **`S4` (+ IG & Div)** | 497 | **12 (`1`)** | 5 | **7** | 3 | 1 | **68 (14.1%)** | **4.494** | **237 (100%)** | 7 | `0 / 0` | 20.61 | 14.75 |
| **`S5_agg_only`** | 497 | **12 (`1`)** | 5 | **7** | **0** | 1 | **68 (14.1%)** | **4.494** | **237 (100%)** | 7 | `0 / 0` | 20.60 | 10.53 |
| **`S5` (Full + LexFix)** | **497** | **12 (`1`)** | 5 | **7** | **0** | **0** | **68 (14.1%)** | **4.494** | **237 (100%)** | 7 | **`0 / 0`** | 20.60 | 9.58 |

*Lưu ý minh bạch:* Tất cả cấu hình `S0–S5` đều đạt **`Selected Fact Coverage = 100.0%`**, **`Provenance Coverage = 100.0%`**, **`Exact Rel Dup (A) = 0`**, **`Unsupported Facts = 0`**, và **`Relationship Direction Errors = 0`**. Riêng 1 trường hợp `same_subj` còn lại ở `S1–S5` là VG `2414669` (2 chú gấu con có thuộc tính đối lập hợp lệ). `BG Primary` tăng nhẹ từ `4` lên `7` do 3 ảnh cảnh ngoài trời (`2342275`, `2354137`, `2413142`) chọn cạnh không gian `building near road` / `trees near road` làm cạnh #1 thay vì `legs` / `sign` / `lightpole`.

![Semantic Redundancy S0-S5](charts/s0_s5_semantic_redundancy.png)
![Part-Whole S0-S5](charts/s0_s5_part_whole_overdesc.png)
![Content Diversity S0-S5](charts/s0_s5_content_diversity.png)
![Dynamic Action Preservation S0-S5](charts/s0_s5_dynamic_action_preservation.png)
![Primary Object Concentration S0-S5](charts/s0_s5_primary_concentration.png)
![Sentence Redundancy and Unnatural With](charts/s0_s5_sentence_redundancy_and_with.png)

---

## 4. Phân tích Regression (`S5` vs `S0` trên `dev_500`)

- **Số ảnh thay đổi caption / facts / primary:** `258` caption thay đổi (`261` chọn lại tập facts), `30` ảnh đổi `primary_object_id`, `242` ảnh giữ nguyên hoàn toàn (`unchanged`).
- **Tăng/giảm proxy định lượng:** `19` ảnh giảm chỉ số dư thừa, `10` ảnh cải thiện ngôn ngữ/grammar (`is with` & `white.`), `3` ảnh gắn cờ `potentially_degraded_proxy` (`2355948, 2396789, 2409653`), `8` `mixed_proxy`, `217` `requires_inspection`.
- **Dynamic Action Loss = `0` ảnh (`dyn_lost_ids = []`):** Không mất bất kỳ ảnh hành động động nào; trái lại **tăng +1 (`2326240`)** đưa tỷ lệ lên **`237/237` (100.0%)** và **100% Morphological Realization**.
- **Kiểm tra 3 ca `potentially_degraded_proxy`:**
  - `2409653`: `S0` mô tả trùng `car has small rounded glass window` + `car has side window`, `S5` đa dạng thành `wheel on car. car has back. side of truck has reflection` (cờ bị bật chỉ vì đếm 2 cạnh `has` trên hai thực thể khác nhau `car` và `truck`).
  - `2355948`: xuất hiện chuỗi `"stop light light"` có sẵn từ nhãn VG của nút đèn giao thông mới chọn.
  - `2396789`: xuất hiện `"laptop screen screen"` do thuộc tính `"laptop screen"` không bị `select_attributes` coi là trùng khi `label="screen"`.

![Regression Analysis](charts/s0_s5_regression_analysis.png)
![Processing Time](charts/s0_s5_processing_time.png)

---

## 5. Kiểm chứng trên Tập Độc lập (`val_500`)

- **Phương pháp lấy mẫu (`data/manifests/val_vg_ids.json`):** Lấy mẫu ngẫu nhiên với seed cố định `20261214` từ nhóm `train2014` ghép một-một trong `matched_images.jsonl`, **0% giao thoa** VG ID và COCO ID với `dev_500`, `first_100`, toàn bộ ảnh case study, và giữ nguyên **100% 16,749 ảnh `val2014` còn lại chưa đụng tới**. Chốt tham số `S5` trước khi chạy.

| Metric (`val_500`: `498` ok, `2` empty, `482` edged) | `val_S0` (`K1_final`) | `val_S5` (Recommended) | Chênh lệch |
|---|---:|---:|---|
| **Successful / Empty** | 498 / 2 | **498 / 2** | 0 |
| **Semantic Rel Dup (`same_subj`) ↓** | 24 (`8`) | **10 (`1`)** | **`-58.3%`** (`-87.5% same_subj`) |
| **Part–Whole Overdescription ↓** | 13 (`2.61%`) | **2 (`0.40%`)** | **`-84.6%`** |
| **Sentence-level Redundancy ↓** | 8 (`1.61%`) | **7 (`1.41%`)** | `-12.5%` |
| **Unnatural `"is/are with"` ↓** | 4 (`0.80%`) | **0 (`0.00%`)** | **`-100%`** |
| **Grammar Heuristic Errors ↓** | 3 (`0.60%`) | **2 (`0.40%`)** | `-1` (còn 2 ca `"An an..."` từ nhãn VG) |
| **Repeated Subject Rate ↓** | 14.06% (`70`) | **10.24% (`51`)** | `-27.1%` |
| **Primary-Only Images (`n=482`) ↓** | 151 (31.3%) | **73 (15.1%)** | **`-51.7%`** |
| **Mean Unique Entity Types ↑** | 4.288 | **4.537** | **`+0.249`** |
| **Top-3 Object Coverage ↑** | 65.28% | **70.19%** | `+4.91 điểm %` |
| **Dynamic Action Selection (`n=233`) ↑** | 233/233 (100%) | **233/233 (100%)** | `0` mất mát |
| **Unsupported / Direction Errors** | `0 / 0` | **`0 / 0`** | Bảo toàn 100% |

![Dev vs Val Comparison](charts/dev_vs_val_comparison.png)

---

## 6. Đối chiếu Case Studies Bắt buộc (`S0` → `S5`)

| VG ID | Caption `S0` (`v0.1.0-k1`) | Caption `S5` (Recommended) | Tác động chính |
|---|---|---|---|
| **`2410647`** | A young boy is eating a halfeaten hotdog. A man is writing with a green pen. Spectators are watching a game. | A young boy is eating a **half-eaten** hotdog. A man is writing with a green pen. Spectators are watching a game. | Bảo toàn nguyên vẹn hành động ăn + sửa `halfeaten → half-eaten` |
| **`2410985`** | There is a white gas stove with a burner. The stove is with a gas burner. A shiny silver teakettle is on the stove. | **Dishes are next to a steel sink. A shiny silver teakettle is on a white gas stove. A green potted plant is top of a white refrigerator.** | Khử lặp `burner`, loại `"The stove is with..."`, phủ đa dạng thực thể |
| **`2349545`** | There is a perched alone bird with a yellow wing. The bird is with a black belly. A red mane is on the bird. | **A red mane is on a perched alone bird with a yellow wing. A red bird has a red head.** | Gộp `with` tự nhiên, giảm lặp `part_whole` |
| **`2361074`** | A player holding a black bat is casting a shadow. The player is holding a bat. | **A player holding a black bat is casting a shadow. A net is bordering a field.** | Loại bản sao `player hold bat`, bổ sung `net bordering field` |
| **`2340944`** | A light is falling in a plate. Cooked orange food is on a clear round plate. The food is on a clear plate. | **A light is falling in a plate. A clear round plate is under a toasted cheese browned sandwich. Melted cheese is inside the sandwich.** | Khử lặp `food on plate` ×2, chọn nội dung sandwich chi tiết |
| **`2353356`** | A white happy dog is on a giant blue chair. The dog has a head and a black. | **A white happy dog is on a giant blue chair. A girl is on the chair. A sitting woman has the dog.** | Loại `"has head and black"`, mở rộng mô tả `girl` & `woman` |
| **`2323372`** | A tissue is on top of an open white toilet. The toilet has a handle and a water line. | **A tissue is on top of an open white toilet. A white sink is in a bathroom. The toilet has a handle.** | Giảm overdescription bộ phận, bổ sung `sink in bathroom` |
| **`2414669`** | There is a large brown bear with a walking small bear. The bear is with a standing dark brown bear. | **There is a large brown bear with a walking small bear and a standing dark brown bear.** | Bảo toàn 2 gấu phân biệt & gộp câu mượt không lặp chủ ngữ |
| **`2385306`** | A wheel is on the front of a parked blue motorcycle near a fence. A wheel is on the back of the motorcycle. | **A wheel is on the front of a parked blue motorcycle. A wheel is on the back of the motorcycle. A mirror is on left side of the motorcycle.** | Giữ trọn bánh trước + bánh sau, thêm `mirror` |
| **`2357082`** | A brown giraffe is eating hay. A giraffe is eating the hay. Giraffes are eating hay. | A brown giraffe is eating hay. Giraffes are eating hay. A giraffe is eating the hay. | Trung thực với ảnh đàn hươu cao cổ khi KG chỉ có hành động ăn |
| **`2392372`** | A man is waiting for a white arriving bus. People are waiting for the bus. A person is waiting for the bus. | **A man is waiting for a white arriving bus. People are waiting for the bus. Signs are facing the bus.** | Loại lặp thứ 3, bổ sung `Signs are facing the bus` |

---

## 7. Kết luận & Lựa chọn Cấu hình

- **Cấu hình được chọn:** **`S5`** (`S4` + `coord_with_fix` + `lexical_fix` tách bề mặt) thỏa mãn mọi tiêu chí ưu tiên ở Mục 17: bảo toàn `0` lỗi unsupported, `0` lỗi đảo chiều, `100%` provenance trên cả `dev_500` và `val_500`; giữ nguyên `100%` Dynamic Action Selection (`237/237` và `233/233`); giảm `60%` / `58.3%` Semantic Rel Dup; triệt tiêu `100%` câu gượng `"is/are with"` (`9 → 0` và `4 → 0`); giảm mạnh tỷ lệ phụ thuộc chỉ Primary Object (`34.9% → 14.1%` và `31.3% → 15.1%`).
- **Hạn chế còn tồn tại:**
  1. Một số nhãn/thuộc tính nhiễu từ VG gốc (`"stop light light"`, `"laptop screen screen"`, `"an owl face"` → `"An an owl face"`, hay giới từ khuyết `"top of"` → `"is top of"`).
  2. Các cảnh thuần tĩnh nhiều người/con vật cùng làm một việc có sẵn trong KG (`2357082`) vẫn giữ nhiều thực thể giống nhau nếu thiếu cảnh phụ thay thế.
  3. Khó tránh việc tăng nhẹ `background_primary_count` (`4 → 7`) nếu giữ cơ chế nâng cấp `primary_id` theo cạnh đầu tiên ở những ảnh không gian ngoại cảnh.
- **Sẵn sàng cho bước tiếp theo:** K1 đã được kiểm chứng kỹ trên tập phát triển và validation độc lập, đủ điều kiện kỹ thuật để giữ nguyên làm nền đầu vào sạch cho giai đoạn **LLM Refinement & Fact Verification** (với điều kiện người dùng kiểm tra diff và phê duyệt tạo checkpoint kế tiếp).
