# Semantic Redundancy & Content Diversity Audit (`K1_final` trên `dev_500`)

> **Phạm vi thực hiện:** Chỉ audit và phân tích định lượng (read-only) trên nhánh `feat/content-selection-refinement` xuất phát từ checkpoint `v0.1.0-k1` (`bc89a88`). Không thay đổi thuật toán chính thức (`OR5I`, `entity_dedup`, `content_selection`, `rule_generator`, `content_aggregator`), không sửa Web Demo, không dùng LLM và không dùng caption tham chiếu MS COCO để lựa chọn nội dung.

Toàn bộ số liệu và ví dụ được xuất trực tiếp bởi [audit_semantic_redundancy.py](file:///d:/KLTN%202026-2027/vietnamese-kg-captioning/scripts/audit_semantic_redundancy.py) vào [semantic_redundancy_metrics.json](file:///d:/KLTN%202026-2027/vietnamese-kg-captioning/reports/k1/semantic_redundancy_metrics.json) và [semantic_redundancy_cases.json](file:///d:/KLTN%202026-2027/vietnamese-kg-captioning/reports/k1/semantic_redundancy_cases.json).

---

## 1. Phân tích cơ chế mã nguồn hiện tại & lỗ hổng kỹ thuật

Qua rà soát trực tiếp [kg_ranking.py](file:///d:/KLTN%202026-2027/vietnamese-kg-captioning/scripts/kg_ranking.py), [entity_dedup.py](file:///d:/KLTN%202026-2027/vietnamese-kg-captioning/scripts/entity_dedup.py), [content_selection.py](file:///d:/KLTN%202026-2027/vietnamese-kg-captioning/scripts/content_selection.py), [rule_generator.py](file:///d:/KLTN%202026-2027/vietnamese-kg-captioning/scripts/rule_generator.py), [content_aggregator.py](file:///d:/KLTN%202026-2027/vietnamese-kg-captioning/scripts/content_aggregator.py), [evaluate_k1_ablation.py](file:///d:/KLTN%202026-2027/vietnamese-kg-captioning/scripts/evaluate_k1_ablation.py) và [run_k1_pipeline.py](file:///d:/KLTN%202026-2027/vietnamese-kg-captioning/scripts/run_k1_pipeline.py):

1. **`_edge_score` & Primary Object Bonus (`content_selection.py` L273–304):**
   - Trong chế độ `salience`, điểm cạnh gồm: `cat_base` (`dynamic_action=6.0..6.9`, `posture=4.4`, `verbal_says=4.4`, `apparel=3.6`, `specific_spatial=3.5`, `general_spatial=2.2`, `possessive=1.5`) + `+1.5` nếu `subject_id == primary_id` (hoặc `+0.7` nếu `object_id == primary_id` là foreground, `0.0` nếu background) + `1.2*s_norm + 0.8*o_norm` + `+0.5` nếu cả hai là foreground (trừ `-1.0` nếu đích nền + `general_spatial`, `-4.0` nếu nhãn meta, `-1.5` nếu cùng nhãn).
   - **Điểm chưa xử lý được:** Trong cảnh tĩnh không có `dynamic_action`, khoản `+1.5` cho mọi cạnh xuất phát từ `primary_id` + `1.2*s_norm` + `0.8*o_norm` nâng hàng loạt quan hệ sở hữu/bộ phận yếu (`with`, `has`, `cat_base=1.5`) lên `5.2–5.4`, thắng các quan hệ mô tả thực thể độc lập khác (`4.5–4.9`).
2. **`_surface_sig` (`content_selection.py` L473–480):**
   - Khóa chống trùng lặp gồm `(' '.join([*s_attrs, s_lbl]), p_clean, ' '.join([*o_attrs, o_lbl]))`.
   - **Điểm chưa xử lý được:** Việc nhúng danh sách thuộc tính (`*o_attrs`, `*s_attrs`) vào khóa khiến hai cạnh cùng `(subject_id, predicate, object_label)` nhưng khác một modifier hoặc khác `object_id` (như `stove --with--> burner` vs `stove --with--> gas burner`, `player --hold--> black bat` vs `player --hold--> bat`, `clock --on--> tower` vs `lighted clock --on--> tower`) **không bị bắt trùng lặp**.
3. **Vòng chọn lặp `_adj_score` & Diversity (`content_selection.py` L543–595):**
   - Hàm chỉ phạt `-1.8` khi trùng `object_id` nền (`chosen_bg_targets`), `-1.4` khi lặp `apparel_state`, và phạt `-3.0` nếu cạnh ứng viên **không `connected`** với thực thể đã chọn VÀ không có đầu mút nào trong top-5 (`cat != 'dynamic_action'`).
   - **Điểm chưa xử lý được:** Không có bất kỳ khoản phạt nào cho: (a) lặp cặp `(subject_id, predicate, object_label)`, (b) lặp `(subject_id, predicate)` ở các cạnh không phải hành động động, (c) tập trung quá mức `>= 2` quan hệ bộ phận/sở hữu (`has/with/of`) trên cùng một thực thể, hay (d) nhiều chủ thể khác ID lặp cùng hành động trên cùng đích (`man/people/person waiting for bus`). Ngược lại, phạt `-3.0` với cạnh không `connected` ngoài top-5 có xu hướng khóa vòng lặp 2–3 quanh thực thể chính.
4. **`Predicate Classification` (`classify_predicate_salience` L140–177) & `Attribute Selection` (`select_attributes` L194–257):**
   - Tách tốt động từ động vs tư thế vs trang phục, nhưng `has`/`with` đồng mức `1.5` bất kể tân ngữ là bộ phận hiển nhiên (`head`, `wheel`, `burner`) hay đồ vật đáng chú ý.
   - `select_attributes` lọc tốt nhóm `size`/`color`/`age_diminutive`, nhưng vẫn còn vài ca `attr` trùng token với `label` khi khác chính tả Mỹ/Anh (`gray` + `grey hat` trên `2315818`), hoặc thuộc tính trạng thái + vị từ gần nghĩa.
5. **`_try_merge_pair` (`content_aggregator.py` L26–121):**
   - Dòng 28 thoát sớm khi `special_mode is not None` (`with`, `of`, `and`, `says`), khiến hai mảnh cùng `(subject_id, 'with')` như trên VG `2410985` hoặc `2349545` không thể phối hợp mà rơi xuống `_render_single_fragment`, sinh cặp câu gượng: `"There is ... with ... . The ... is with ... ."`.

---

## 2. Phân nhóm `dev_500` & đối chiếu mẫu số `213` vs `237`

Kiểm kê toàn bộ **500 ảnh** trong `dev_vg_ids.json`:

| Nhóm dữ liệu trên `dev_500` | Số lượng | Tỷ lệ | Ghi chú đối chiếu |
|---|---:|---:|---|
| Graph hợp lệ (`valid_graph`) | **497** | 99.4% | Đủ ít nhất 1 node hợp lệ |
| Empty graph (`empty_graph`) | **3** | 0.6% | IDs: `2331582`, `2392218`, `2399515` |
| Graph có cạnh (`edged_graph`) | **484** | 96.8% | Có ≥ 1 cạnh chuẩn hóa |
| Graph không có cạnh (`no_edge_graph`) | **13** | 2.6% | Fallback sang `TR_EXIST_PAIR` / `TR_EXIST_SINGLE` |
| Có `dynamic_action` (định nghĩa chuẩn `salience`) | **237** | 47.4% (47.7% / 497) | `238` nếu tính cả node `PLACEHOLDER_LABELS` (`2330854`) |
| Không có `dynamic_action` theo bộ phân loại | **260** | 52.0% | Gồm 13 no-edge + 247 có cạnh (`posture`, `spatial`, `apparel`, `has/with`, `passive/finite`) |
| ↳ *Nhưng vẫn có tín hiệu tư thế/hành động ngữ nghĩa trong KG* | **125 / 260** | **48.1%** | Vd `laying flat on`, `hanging on`, `parked on`, `sitting in`, `stopped at`, `attr:walking/flying/standing` (`712952, 1159450, 2317764, 2318532...`) |
| Ảnh có nhiều thực thể cùng loại (`canonical_label >= 2`) | **449** (raw) → **443** (sau dedup) | 90.3% → 89.1% | Đa phần là nhiều thực thể rời rạc hợp lệ (`trees`, `people`, `burners`, `knobs`) |
| Ảnh có nhiều quan hệ cùng normalized predicate | **464** | 93.4% / 497 | Chủ yếu `on`, `in`, `has`, `with` |
| Ảnh có nhiều quan hệ bộ phận–toàn thể (`>= 2` / `>= 4`) | **322** (`>=2`) / **217** (`>=4`) | 64.8% / 43.7% | Chứa các chuỗi `with/has/of/part of` hoặc bộ phận trên thân |

### Giải thích chênh lệch mẫu số `213` vs `237`
- **`critical_audit_2410647_and_dev500.md` (trước đây báo cáo `213`)** sử dụng bộ từ vựng hành động kiểm toán thủ công (thuộc tập con của `ACTION_VERBS` trừ trang phục/tư thế), bỏ sót nhóm `hold` đứng độc lập (`32` ảnh chỉ có `hold` trong danh sách dynamic) hoặc một số động từ V-ing mới mở rộng trong `INTERACTION_ACTION_VERBS` / phân nhánh `endswith('ing')`.
- **`evaluate_k1_ablation.py` (mẫu số `237`)** gọi trực tiếp hàm chuẩn `classify_predicate_salience(pred)[0] == 'dynamic_action'` trên tất cả cạnh có đầu mút không thuộc `PLACEHOLDER_LABELS`: gồm `INTERACTION_ACTION_VERBS`, `MANNER_ACTION_VERBS`, `hold/holding` (`205` ảnh không tính `hold` + `32` ảnh chỉ có `hold` = **`237`**; thêm `2330854` có object là `"object"` thành `238`).

---

## 3. So sánh Semantic Redundancy, Content Diversity & Primary Bias (`E0–K1_final`)

Đánh giá trên **497 ảnh hợp lệ** (`ok_images`) và **484 ảnh có cạnh** (`edged_ok`):

### 3.1. Bảng chỉ số Semantic Redundancy (A–F)

| Metric (và mẫu số) | E0 Baseline | E1 (`OR5I`) | E2 (Salience) | E3 (Dedup) | E4 Combined | **K1_final** |
|---|---:|---:|---:|---:|---:|---:|
| **A. Exact Rel Dup** (`0 / 484`) | `0` (0.0%) | `0` (0.0%) | `0` (0.0%) | `0` (0.0%) | `0` (0.0%) | **`0` (0.0%)** |
| **B. Semantic Rel Dup** (`/ 497`) | `30` (6.04%) | `32` (6.44%) | `31` (6.24%) | `39` (7.85%) | `30` (6.04%) | **`30` (6.04%)** |
| ↳ *Same `(subj_id, pred, obj_lbl)` kiểu `2410985`* | `4` | `6` | `6` | `3` | **`8`** | **`8`** |
| ↳ *B-dup box IoU ≥ 0.45 (nghi trùng annotation) / < 0.45 (box rời)* | `3 / 1` | `2 / 4` | `3 / 3` | `2 / 1` | `4 / 4` | `4 / 4` |
| ↳ *B-dup trên nhóm Dynamic (`237`) vs Non-Dynamic (`260`)* | `6.33% / 5.77%` | `6.75% / 6.15%` | `7.59% / 5.00%` | `7.59% / 8.08%` | `7.59% / 4.62%` | **`7.59% / 4.62%`** |
| **C. Repeated Rel Pattern** (`/ 497`) | `143` (28.77%) | `146` (29.38%) | `121` (24.35%) | `150` (30.18%) | `120` (24.14%) | **`120` (24.14%)** |
| ↳ *C-pattern trên nhóm Dynamic vs Non-Dynamic* | `23.2% / 33.8%` | `24.5% / 33.8%` | `18.6% / 29.6%` | `23.2% / 36.5%` | `17.7% / 30.0%` | **`17.7% / 30.0%`** |
| **D. Attribute Redundancy** (`/ 497`) | `7` (1.41%) | `10` (2.01%) | `6` (1.21%) | `9` (1.81%) | `6` (1.21%) | **`4` (0.80%)** |
| **E. Sentence-level Redundancy** (`/ 497`) | `5` (1.01%) | `7` (1.41%) | `9` (1.81%) | `10` (2.01%) | `11` (2.21%) | **`10` (2.01%)** |
| **F. Part–Whole >=2 / Overdescription** (`/ 497`) | `17 / 14` (2.82%) | `25 / 20` (4.02%) | `29 / 26` (5.23%) | `16 / 12` (2.41%) | `25 / 20` (4.02%) | **`25 / 20` (4.02%)** |
| ↳ *F-multi trên Dynamic vs Non-Dynamic* | `1.27% / 5.38%` | `2.53% / 7.31%` | `2.11% / 9.23%` | `1.69% / 4.62%` | `1.27% / 8.46%` | **`1.27% / 8.46%`** |

![Semantic Redundancy E0-K1_final](charts/semantic_redundancy_e0_k1.png)
![Dynamic vs Non-Dynamic](charts/dynamic_vs_nondynamic_groups.png)

### 3.2. Bảng chỉ số Content Diversity & Primary Object Bias (và Counterfactual No-Bonus)

| Metric & Công thức (trên `ok=497` hoặc `edged=484`) | E0 | E1 (`OR5I`) | E2 (`Salience`) | E3 (`Dedup`) | E4 | **K1_final** |
|---|---:|---:|---:|---:|---:|---:|
| **Mean Unique Entity Count** (`len(used_oids) / 497`) | `4.364` | `4.360` | `4.658` | `4.300` | `4.557` | **`4.557`** |
| **Mean Unique Entity Type Count** (`len(canon_labels) / 497`) | `3.996` | `4.024` | `4.157` | `3.990` | `4.169` | **`4.169`** |
| **Mean Unique Predicate Count** (`len(canon_preds) / 484`) | `2.178` | `2.215` | `2.370` | `2.211` | `2.401` | **`2.401`** |
| **Selected Relationship Diversity** (`uniq_preds / len(rels)`) | `0.7896` | `0.7662` | `0.8413` | `0.7855` | `0.8271` | **`0.8271`** |
| **Primary Object Rel Ratio** (`rels chạm prim_id / len(rels)`) | `70.45%` | **`79.44%`** | `59.37%` | `73.11%` | `66.36%` | **`66.36%`** |
| **Non-Primary Rel Ratio** (`1 - Primary Object Rel Ratio`) | `29.55%` | **`20.56%`** | `40.63%` | `26.89%` | `33.64%` | **`33.64%`** |
| **Top-3 Ranked Object Coverage** (`|top3 ∩ used| / |top3|`) | `60.26%` | `61.91%` | `53.86%` | `60.33%` | `64.46%` | **`64.46%`** |
| **Top-5 Ranked Object Coverage** (`|top5 ∩ used| / |top5|`) | `50.87%` | `50.75%` | `47.44%` | `51.29%` | `53.60%` | **`53.56%`** |
| **Repeated Object Label Rate** (`ảnh dùng >=2 box cùng nhãn / 484`) | `30.37%` | `27.27%` | `37.19%` | `26.45%` | `30.99%` | **`30.99%`** |
| **Repeated `(subject_id, pred)` Rate** (`/ 484`) | `12.19%` | **`17.56%`** | `11.36%` | `12.81%` | `12.60%` | **`12.60%`** |
| **Ảnh có 100% quan hệ chạm Primary Object** (`/ 484`) | `222` (45.9%) | **`287` (59.3%)** | `135` (27.9%) | `231` (47.7%) | `169` (34.9%) | **`169` (34.9%)** |
| **Ảnh bỏ qua rank #2 hoặc #3 dù có cạnh hợp lệ** (`/ 484`) | `247` (51.0%) | **`363` (75.0%)** | `264` (54.6%) | `265` (54.8%) | `340` (70.2%) | **`340` (70.2%)** |
| **Ảnh có thể tăng diversity mà không mất động từ chính** (`/ 484`) | `88` (18.2%) | **`114` (23.6%)** | `81` (16.7%) | `100` (20.7%) | `83` (17.2%) | **`83` (17.2%)** |
| **Counterfactual: Rank #1 - Rank #2 Score Margin** | `0.0816` | `0.1573` | `0.0816` | `0.0890` | `0.1702` | **`0.1702`** |
| **Counterfactual: % ảnh đổi Top-1 edge khi bỏ Primary Bonus** | `47.31%` | `47.11%` | `21.90%` | `46.69%` | `20.45%` | **`20.45%`** |
| **Counterfactual: % ảnh đổi Top-3 edge set khi bỏ Bonus** | `58.68%` | `67.56%` | `29.34%` | `62.81%` | `34.92%` | **`34.92%`** |
| **Counterfactual: số ảnh có cạnh non-primary rớt khỏi Top-3** | `350` | `332` | `256` | `331` | `214` | **`215`** |

![Content Diversity E0-K1_final](charts/content_diversity_e0_k1.png)
![Primary Concentration](charts/primary_object_concentration.png)
![Repeated Pattern Distribution](charts/repeated_pattern_distribution.png)

### Giải đáp 5 câu hỏi so sánh cấu hình (Mục 7)
1. **`OR5I` có làm tăng Semantic Redundancy không?** Có mức nhẹ khi chạy đơn lẻ (`E1` so với `E0`: `B_sem` tăng từ `30` lên `32`, `F_part_whole_overdesc` tăng từ `14` lên `20`, `all_primary_only` vọt từ `222` lên `287 = 59.3%`, `missed_rank2_3` tăng từ `51.0%` lên `75.0%`) vì `OR5I` tạo khoảng cách điểm #1–#2 lớn gấp đôi (`0.1573` vs `0.0816`) và đẩy phần tử trung tâm giàu cạnh lên `#1`, khiến cơ chế `baseline` + thưởng neo hút nhiều cạnh quanh `#1`. Khi kết hợp `salience` (`E4`/`K1_final`), `B_sem` quay về bằng mốc `E0` (`30` = `6.04%`), nhưng riêng tiểu nhóm lỗi **`same_subj_same_pred_obj_lbl` kiểu `2410985` vẫn tăng từ `4` (`E0`) lên `8` (`K1_final`)**.
2. **`Relationship Importance (salience)` có làm giảm diversity trên nhóm non-dynamic không?** **Không giảm** ở mức tổng thể (`C_repeated_pattern` trên non-dynamic thực tế giảm từ `33.85%` ở `E0` xuống `30.00%` ở `K1_final`, `all_primary_only` trên non-dynamic giảm từ `45.77%` xuống `38.85%`). Tuy nhiên, trên nhóm **non-dynamic**, tỷ lệ dính nhiều quan hệ bộ phận (`F_pw_non_dynamic`) lại tăng từ `5.38%` (`E0`) lên `9.23%` (`E2`) / `8.46%` (`K1_final`) vì khi thiếu động từ, `salience` cộng `+1.5` neo vào *foreground* `primary_id`, đẩy các cạnh `has/with` của vật thể chính lên trên cảnh nền (`in kitchen/room`).
3. **`Entity Deduplication` ảnh hưởng như thế nào?** Làm tăng nhẹ `C_repeated_pattern` ở `E3` (`143 -> 150`) và `B_sem` (`30 -> 39`) do hợp nhất nhiều quan hệ từ các box alias về một `canonical_id` (làm lộ thêm các cạnh song song gắn cùng thực thể cha), nhưng lại **giảm** `B_same_subj_same_pred_obj_lbl` khi đứng một mình (`4 -> 3`) và **tăng** mạnh nhất `Top-3 Object Coverage` khi đi cùng `OR5I` (`53.86%` ở `E2` → `64.46%` ở `E4`).
4. **`E2` và `E4` khác nhau như thế nào?** `E2` (`OR5 + salience`) có nồng độ Primary Object thấp nhất (`all_primary_only = 27.9%`), nhưng trả giá bằng `Top-3 Object Coverage` thấp nhất (`53.86%`) và vẫn còn `11/497` ca `bg_primary`. `E4` (`OR5I + Dedup + salience`) giảm `bg_primary` xuống `4/497 (0.80%)`, tăng `Top-3 Coverage` lên `64.46%`, tăng `Rank #1 - #2` margin lên `0.1702`, nhưng làm `all_primary_only` tăng từ `27.9%` lên `34.9%` (và `skipped rank #2/#3` từ `54.6%` lên `70.2%`).
5. **Có sự đánh đổi giữa Action Selection và Content Diversity không?** Ở cấp hành động, **không có đánh đổi tiêu cực đáng kể**: `E2/E4/K1_final` đạt `99.58%` Action Selection đồng thời có `Selected Rel Diversity = 0.827–0.841` và `Unique Entity Types = 4.16–4.17` cao hơn `E0` (`0.790` và `3.996`). Điểm đánh đổi thật sự nằm ở **nhóm non-dynamic (52% dev_500)**: khi đẩy *foreground* `primary_id` lên #1, nếu thiếu hình phạt cho các cặp bộ phận (`with/has`) trùng loại, caption thu hẹp quanh phần phụ kiện của #1 thay vì phủ thêm vật thể #2/#3.

---

## 4. Độ tin cậy của Metric (`redundancy_errors = 0` cũ vs thực tế)

Báo cáo ablation trước đây ghi nhận **`K1_final` đạt `redundancy_count = 0` (`0.00%`)**, nhưng ảnh `2410985` vẫn xuất hiện `"There is a white gas stove with a burner. The stove is with a gas burner."`. Lý do:
- **Metric cũ trong [evaluate_k1_ablation.py](file:///d:/KLTN%202026-2027/vietnamese-kg-captioning/scripts/evaluate_k1_ablation.py#L137-L138) chỉ kiểm tra:**
  `len(sents) != len(set(sents))` (hai câu **giống hệt từng ký tự** sau khi lowercase) HOẶC regex `\byoung little\b`.
- **Vì sao metric cũ bỏ lọt `2410985`:** Hai câu `"There is a white gas stove with a burner."` và `"The stove is with a gas burner."` **khác cấu trúc bề mặt hoàn toàn** (một bên `"There is ... with a burner"`, bên kia `"The stove is with a gas burner"`), nên phép so sánh chuỗi nguyên câu hoàn toàn mù trước sự lặp ngữ nghĩa.
- **Metric mới khắc phục được gì:** Metric `B_semantic_rel_dup`, `C_repeated_pattern`, `F_part_whole_overdesc`, và `repeated_subj_pred` kiểm tra trực tiếp ở **tầng cấu trúc KG đã chọn** (cùng `canonical_label`, cùng `canonical_predicate`), nên bắt chính xác `2410985`, `2349545` (`bird with wing/belly`), `2361074` (`player hold bat` ×2), `2392372` (`waiting for bus` ×3), `2357082` (`giraffe eating hay` ×3).
- **Giới hạn cần phân biệt rõ (False Positives & False Negatives):**
  - *False Positive của heuristic mới:* Các ảnh đa thực thể có chủ đích để tả số lượng hoặc đối lập không gian, như `2414669` (`large brown bear with walking small bear... standing dark brown bear`), `2385306` (`wheel on front of motorcycle` + `wheel on back of motorcycle`), hoặc hai người thực sự khác nhau làm hai việc khác nhau có cùng vị từ (`2316009`: 2 kayakers chèo thuyền khác nhau).
  - *False Negative:* Trường hợp lặp qua từ đồng nghĩa khác gốc nhưng cùng loại (`person wear jeans` + `person wearing shorts` chỉ bắt được ở `C_repeated_pattern`, hoặc `food --in--> plate` vs `food --on--> plate` khác preposition).

---

## 5. Tổng hợp Case Studies tiêu biểu (chi tiết đầy đủ trong JSON)

1. **VG `2410647` *(bắt buộc — Đạt)*:** `E0` bỏ sót hành động, chọn `stadium`; `K1_final` đạt `"A young boy is eating a halfeaten hotdog. A man is writing with a green pen. Spectators are watching a game."` (`boy 212746` hạng #1, 3 quan hệ hành động tách biệt). *(Region descriptions xác nhận cảnh tập trung vào cậu bé ăn hotdog và người đàn ông ghi điểm).*
2. **VG `2410985` *(bắt buộc — Lỗi dư thừa `with` + thiếu đa dạng)*:** `K1_final`: `"There is a white gas stove with a burner. The stove is with a gas burner. A shiny silver teakettle is on the stove."` (`E0`: có `refrigerator`, `stove`, `kitchen`). Region descriptions (50 vùng) ghi nhận rõ `plant on top of refrigerator`, `magnets on refrigerator door`, `dirty dishes in sink`, `teakettle on stove` — nhiều thực thể nổi bật bị `stove --with--> burner` (2 lần: `5.4048`, `5.3857`) đẩy khỏi top-3 (`primary_bonus=+1.5`).
3. **Các trường hợp `semantic_redundancy` nổi bật (10 ảnh trích từ [semantic_redundancy_cases.json](file:///d:/KLTN%202026-2027/vietnamese-kg-captioning/reports/k1/semantic_redundancy_cases.json)):**
   - `2349545`: `"There is a perched alone bird with a yellow wing. The bird is with a black belly. A red mane is on the bird."` — **song sinh y hệt lỗi `2410985`** (`bird --with--> wing` `5.2846`, `bird --with--> belly` `5.2231`, đẩy `bird --on--> tree` xuống dưới).
   - `2361074`: `"A player holding a black bat is casting a shadow. The player is holding a bat."` — lặp `(player, hold, bat)` 2 lần vì khác attribute `black`, bỏ `player wear shirt`.
   - `2340944`: `"A light is falling in a plate. Cooked orange food is on a clear round plate. The food is on a clear plate."` — lặp `(food, on, plate)` chỉ khác `'round'`.
   - `2353356`: `"A white happy dog is on a giant blue chair. The dog has a head and a black."` — 2 cạnh `has` mô tả bộ phận (`head` + nhãn nhiễu `black`).
   - `2317764`: `"A sitting white cat is laying in a white porcelain sink. The cat has a white chest and a white."` — 2 cạnh `cat has part/color`.
   - `2323372`: `"A tissue is on top of an open white toilet. The toilet has a handle and a water line."` — 2 cạnh `has` phụ kiện của `toilet` thay vì mô tả `sink` ở rank cao trong phòng tắm.
   - `2361479`: `"A lighted clock is on a large white tower. A flag is on top of a building. The clock is on a tower."` — lặp `(clock, on, tower)`.
   - `2362321`: `"People are walking on a beach. A yellow opened umbrella is over lounges. The umbrella is over a lounge."` — lặp `(umbrella, over, lounge/lounges)`.
   - `2374667`: `"A letter x is above a metal bell. The letter x is above a black metal bell. The bell is above a clock."` — lặp `(letter x, above, bell)`.
   - `2329197`: `"A man is wearing a blue shirt. A batter has a black belt and red shoes."` — gom 2 `has` phụ kiện trang phục trên `batter` (ít nặng hơn vì gộp câu thành công).
4. **Nhóm `low_diversity` & `primary_bias` tiêu biểu:**
   - `2357082`: `"A brown giraffe is eating hay. A giraffe is eating the hay. Giraffes are eating hay."` (cả 3 cạnh đều lặp mẫu `giraffe eating hay`).
   - `2392372`: `"A man is waiting for a white arriving bus. People are waiting for the bus. A person is waiting for the bus."` (3 lần `waiting for bus`).
   - `2370718`: `"A cable box is sitting on top of a large black tv on a black tv stand. A cable box is on top of the tv."` (lặp `cable box on top of tv` từ 2 box box `cable box`, bỏ sót `spongebob wear hat`).
   - **Lặp hợp lệ / có chủ đích (đối chứng để tránh over-penalty):** `2414669` (`large brown bear` với 2 con gấu con `walking small bear` & `standing dark brown bear`), `2385306` (`wheel on front of motorcycle` + `wheel on back of motorcycle`).

*(42 ca đầy đủ kèm top-5 ranking, điểm counterfactual, notable dropped edges, provenance, region descriptions và MS COCO references đối chứng nằm tại [semantic_redundancy_cases.json](file:///d:/KLTN%202026-2027/vietnamese-kg-captioning/reports/k1/semantic_redundancy_cases.json).)*

---

## 6. Đề xuất phương pháp cải tiến (Chưa triển khai trong đợt audit)

Dựa trên số liệu thực tế trên `dev_500`, phần lớn lỗi lặp (`B_semantic_rel_dup = 30`, `B_same_subj = 8`, `C_repeated = 120`, `F_part_whole_overdesc = 20`, `improvable_diversity = 83`) xảy ra do `_surface_sig` nhạy với modifier, `_edge_score` neo quá cứng vào `primary_id`, `_adj_score` thiếu phạt suy giảm biên (*diminishing returns*), và `_try_merge_pair` bỏ qua `special_mode='with'`. Các phương pháp nên áp dụng theo thứ tự ưu tiên đơn giản → tổng quát:

| Phương pháp | Đánh giá mức độ cần thiết & Cơ sở khoa học | Đề xuất thiết kế áp dụng cho Ablation tiếp theo |
|---|---|---|
| **1. Canonical Semantic Redundancy Key & Soft Penalty** | **RẤT CẦN THIẾT (Ưu tiên #1).** Giữ nguyên nguyên lý tiết kiệm thông tin (*Dale & Reiter, Cognitive Science 1995 — Referring Expression Generation*): không chặn cứng nếu vật thể khác nhau (như 2 con gấu có thuộc tính khác ở `2414669`), mà áp dụng soft penalty (`-2.5` đến `-3.5`) nếu đã có cạnh cùng `(subject_id, canonical_predicate, canonical_object_label)` HOẶC cùng `(canonical_subject_label, canonical_predicate, canonical_object_label)` (đặc biệt khi 2 object có IoU cao hoặc không mang thuộc tính phân biệt). | Thêm **Semantic Dup Penalty** trong vòng lặp `_adj_score` ở `content_selection.py`; hoàn toàn không làm giảm điểm cạnh hành động đầu tiên. |
| **2. Maximal Marginal Relevance (MMR) / Information Gain nhẹ ở vòng 2–3** | **CẦN THIẾT (Ưu tiên #2).** Theo *Carbonell & Goldstein (SIGIR 1998)* (MMR — cân bằng giữa độ liên quan và mức độ mới so với tập đã chọn): mỗi cạnh $e$ ở bước $t \ge 2$ chịu phạt tỉ lệ với mức trùng thực thể/vị từ đã chọn (`+0.8` nếu mở ra `canonical_entity_type` mới chưa xuất hiện; `-1.8` nếu lặp `(subject_id, canonical_predicate)` trên các cạnh `non-dynamic` hoặc `part_whole`). | Chỉ kích hoạt giảm điểm ở vòng 2–3 khi đồ thị vẫn còn cạnh khác đạt ngưỡng tối thiểu (`cat_base >= 2.2`), bảo vệ 100% hành động chính ở vòng 1. |
| **3. Part–Whole Relationship Penalty (Non-dynamic scenes)** | **CẦN THIẾT (Ưu tiên #3).** Trên `2410985`, `2349545`, `2353356`, `2323372`, 20 ảnh bị overdescription bộ phận (`F_part_whole_overdesc = 20`, `8.46%` ở non-dynamic). Khi đồ thị đã chọn ≥ 1 quan hệ `with/has/part` cho cùng chủ thể, cạnh bộ phận thứ 2 trên cùng chủ thể chịu phạt mạnh (trừ khi toàn đồ thị không còn quan hệ độc lập nào). | Phạt mạnh `>= 2` quan hệ `has/with` trên cùng chủ thể trong vòng lặp chọn. |
| **4. Adaptive Primary Object Bonus** | **CẦN THIẾT CÓ KIỂM SOÁT.** Hiện `primary_subject_bonus = +1.5` cố định khiến cả vị từ yếu `with` (`cat_base=1.5`) cũng nhảy lên top khi là cảnh tĩnh (`top3_edgeset` đổi `34.92%` khi bỏ bonus). Nên nhân bonus theo hệ số nhóm vị từ (vd `+1.5` cho `dynamic_action`, `+0.6` cho `spatial/posture`, chỉ `+0.2` cho `has/with`). | Không đụng `OR5I`, chỉ điều chỉnh tỷ trọng `primary_bonus` theo `predicate_category` ở `content_selection.py`. |
| **5. Coordinated `with` Aggregation** | **CẦN THIẾT (Fix độc lập ở `content_aggregator.py`).** Khi hai mảnh có cùng `(subject_id, 'with')` thực sự được chọn (như 2 thực thể phân biệt `wheel on front` / `with small bear`), hỗ trợ phối hợp thay vì thoát sớm ở `special_mode is not None` để tránh `"The stove is with a gas burner."`. | Tách riêng như một bước sửa aggregation sau khi chốt Content Selection (dễ giải thích trong khóa luận). |
| **OR5I** | **KHÔNG CẦN SỬA NGAY.** `OR5I` đưa `bg_primary` từ `37.42%` xuống `0.80%` (`4/497`) và xếp đúng `stove #1, refrigerator #2, plant #3` trên `2410985`. | Giữ nguyên `OR5I`; chỉnh `Content Selection` trước rồi mới kiểm chứng lại xem có cần tinh chỉnh `OR5I` hay không. |

---

## 7. Kết luận trực tiếp (Trả lời 10 câu hỏi trọng tâm)

1. **Vấn đề `2410985` là cá biệt hay phổ biến?**
   - Không hoàn toàn cá biệt mà là biểu hiện điển hình của nhóm lỗi **Semantic Duplication + Part–Whole Overdescription + Primary Concentration** trên `Content Selection`. Theo số liệu trực tiếp trên `dev_500`: có **`30/497` ảnh (`6.04%`)** có `Semantic Relationship Duplication` (trong đó **`8` ảnh** rơi đúng vào mẫu `same (subject_id, predicate, canonical_object_label)` như `2410985`, như `2349545`, `2361074`, `2317764`, `2353356`); **`20/497` ảnh (`4.02%`)** bị `Part–Whole Overdescription`; **`120/497` ảnh (`24.14%`)** lặp mẫu quan hệ (`Repeated Pattern`); và **`83/484` ảnh có cạnh (`17.15%`)** có dấu hiệu cải thiện rõ rệt độ đa dạng nội dung mà không mất hành động chính.
2. **Nhóm ảnh nào bị ảnh hưởng nhiều nhất?**
   - Nhóm **cảnh không có `dynamic_action` (`n = 260`)** chịu ảnh hưởng nặng nhất về lặp mẫu và overdescription bộ phận (`Repeated Pattern = 30.00%` vs `17.72%`; `Part–Whole >= 2 = 8.46%` vs `1.27%`; `100% Primary-Only = 38.85%` vs `28.69%`; `Repeated (subject, predicate) = 16.15%` vs `8.02%`). Trong khi đó, trên nhóm `dynamic_action` (`n = 237`), `B_semantic_rel_dup` lại nhỉnh hơn (`7.59%` vs `4.62%`) chủ yếu do lặp cùng hành động với các thực thể khác ID (`giraffes eating hay` ×3, `people waiting for bus` ×3, `player holding bat` ×2).
3. **Nguyên nhân chính thuộc module nào?**
   - **Module chính:** `content_selection.py` (`_edge_score` cộng bonus cố định `+1.5` ngay cả cho vị từ `with/has`, `_surface_sig` nhúng modifier làm lọt trùng `burner` vs `gas burner`, và thiếu MMR/Diversity penalty chống lặp loại cạnh/bộ phận ở vòng 2–3).
   - **Module phụ (diễn đạt bề mặt):** `content_aggregator.py` (`_try_merge_pair` chặn hợp nhất mọi fragment có `special_mode='with'`, sinh câu gượng `"The stove is with a gas burner."`).
   - `entity_dedup.py` và `kg_ranking.py` (`OR5I`) **không** phải nguyên nhân gốc trên `2410985`.
4. **Có cần sửa trước khi triển khai LLM Refinement không?**
   - **Có, rất nên sửa trước.** Theo nguyên tắc khóa luận *"toàn bộ nội dung phải được lựa chọn, sinh và tổng hợp bằng luật trước khi đưa vào LLM; LLM chỉ cải thiện diễn đạt mà không thêm dữ kiện ngoài KG"*: nếu K1 gửi vào LLM bộ `selected_facts` toàn `stove with burner` ×2 hoặc `bird with wing + bird with belly` thay vì `plant on top of refrigerator` hay `bird on tree`, LLM không được phép tự bịa lại `refrigerator` hay `tree` vì chúng không có trong `selected_facts`!
5. **Phương pháp cải tiến nào nên ưu tiên?**
   - Ưu tiên theo chuỗi: (1) **Canonical Semantic Redundancy Penalty** (tách khỏi modifier) + **Part–Whole Repetition Penalty**, (2) **Adaptive Primary Object Bonus** (theo bậc vị từ), (3) **MMR / Entity-Type Diversity bonus** ở vòng chọn 2–3, và (4) sửa **Coordinated `with` Aggregation** riêng biệt.
6. **Có nguy cơ làm giảm `Dynamic Action Selection` không?**
   - Nguy cơ **rất thấp (~0%)** nếu thiết kế đúng: giữ nguyên bậc cao `6.0–6.9` + bonus `+1.5` cho `dynamic_action`, chỉ hạ `primary_bonus` ở vị từ yếu (`with/has/spatial`), và chỉ phạt khi một cặp `(subject, predicate, obj_type)` **đã được chọn trước đó**. Tuy nhiên vẫn phải chạy lại full `dev_500` để xác minh con số thực nghiệm.
7. **Có cần thay đổi `OR5I` không?**
   - **Chưa cần.** `OR5I` đã thực hiện đúng nhiệm vụ hạ `bg_primary` (`37.42% -> 0.80%`) và đặt đúng thực thể trung tâm lên top-3 (`stove #1, refrigerator #2, plant #3` trên `2410985`; `boy #1` trên `2410647`). Nên cố định `OR5I` làm hằng số trong các thí nghiệm `Content Selection` tiếp theo để cô lập biến số nghiên cứu.
8. **Đề xuất Ablation Study cho giai đoạn tiếp theo (`S0–S3` trên nhánh `feat/content-selection-refinement`):**
   - `S0`: `K1_final` hiện tại (`v0.1.0-k1`, đối chứng).
   - `S1`: `S0` + Semantic Redundancy & Part–Whole Overdescription Penalty.
   - `S2`: `S1` + Adaptive Primary Object Bonus + Entity-Type Diversity (MMR nhẹ ở vòng 2–3).
   - `S3`: `S2` + Coordinated `with` Aggregation Fix (tách riêng kiểm tra ngữ pháp & cấu trúc bề mặt).
   - Đo đồng thời cả hai bộ metric: **bộ `evaluate_k1_ablation.py`** (`Background Primary`, `Dynamic Action Selection` ≥ 99%, `Unsupported=0`, `Dir Errors=0`) và **bộ `audit_semantic_redundancy.py`** (`Semantic Rel Dup`, `Part–Whole Overdesc`, `Top-3 Coverage`, `100%-Primary-Only Rate`), plus kiểm tra hồi quy bắt buộc trên cả **`VG 2410647` lẫn `VG 2410985`**.
