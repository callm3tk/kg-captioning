# Báo cáo Thực nghiệm Ablation E0–E4 & Chốt cấu hình K1_final

Báo cáo này trình bày nguyên nhân gốc của các lỗi trong Object Ranking và Content Selection (điển hình trên ảnh VG `2410647` và tập `dev_500`), chi tiết thiết kế các phương án cải tiến `E1–E4`, kết quả so sánh định lượng trên cùng điều kiện phát triển, và việc tách riêng bước sửa lỗi ngữ pháp/dư thừa thuộc tính cho `K1_final`.

> [!NOTE]
> Các chỉ số định lượng bên dưới là **chỉ số chẩn đoán tự động (automated diagnostic proxies)** dựa trên dữ liệu KG chuẩn hóa và quy tắc hình thái; báo cáo không tuyên bố đây là độ chính xác ngữ nghĩa được con người xác nhận, và **không** sử dụng caption tham chiếu MS COCO để xếp hạng, chọn quan hệ hoặc sinh caption K1.

---

## 1. Bảo vệ dữ liệu gốc, Split phát triển và Baseline E0

- **Nhánh Git & Bảo toàn baseline:** Hệ thống chạy trên nhánh `feat/dataset-exploration` (commit gốc `e43b936544653c28cb66967c318a00d760aced7e`). Dữ liệu gốc Visual Genome và MS COCO được giữ nguyên hoàn toàn (`prepare_alignment.py --check` xác nhận toàn vẹn).
- **Đóng băng `E0_baseline/`:** Đã sao chép nguyên trạng kết quả K1 OR5 ban đầu sang [E0_baseline/](file:///d:/KLTN%202026-2027/vietnamese-kg-captioning/data/processed/k1/E0_baseline/k1_captions.jsonl) với mã băm SHA-256:
  `52F4848AFCD6570542C8E21C62CCA56B2CAB1959F6AB5EF9586F98490172E2AA`.
- **Tập phát triển (`dev_500`):** Sử dụng danh sách cố định 500 ID thuộc tập `val2014` trong [dev_vg_ids.json](file:///d:/KLTN%202026-2027/vietnamese-kg-captioning/data/manifests/dev_vg_ids.json). Ảnh kiểm thử bắt buộc VG `2410647` **không nằm trong `dev_500`** (và không có cặp VG–COCO duy nhất tương ứng), nên hoàn toàn độc lập dùng cho kiểm thử hồi quy.

---

## 2. Nguyên nhân gốc (Root Cause Analysis)

Từ phân tích trực tiếp trên `dev_500` và ảnh hồi quy VG `2410647`, thuật toán `E0` tồn tại 4 nguyên nhân gốc kết hợp nhau:

1. **Thiên lệch bối cảnh và chuẩn hóa bậc đồ thị yếu (`OR5` trong `E0`):**
   - Trong [kg_ranking.py](file:///d:/KLTN%202026-2027/vietnamese-kg-captioning/scripts/kg_ranking.py), `OR5` (với `α = 0.5`) gán trọng số `area = 0.25`, `center = 0.25`, `graph_score = 0.50`, trong đó `graph_score = degree / max(1, N - 1)`.
   - Khi đồ thị có nhiều nút (`N = 40` trên `2410647`), `graph_score` bị co nhỏ xuống mức `0.05–0.13`, khiến tổng điểm bị chi phối bởi `area` và `center`. Hậu quả trên `2410647`: `stadium` (`area=0.8519`, `center=0.9321`, chỉ có `in_degree=2`) đạt hạng **#1 (`0.4716`)**, bỏ xa `man` (**#2**, `0.2927`), `boy` (**#3**, `0.2888`), `child` (**#4**, `0.2740`) và `hotdog` (**#19**, `0.1586` dù `in_degree=5, out_degree=1`).
   - Trên toàn `dev_500`, `E0` chọn đối tượng nền (*stuff/scene/surface*) làm thực thể chính trên **`186/497` ảnh có caption (`37.42%`)**.
2. **Đánh giá quan hệ phẳng theo nhóm thô & thưởng neo vào đối tượng hạng 1 quá lớn (`Content Selection` trong `E0`):**
   - Hàm `classify_predicate` gộp chung mọi động từ có chữ cái/tính từ hành động vào cùng bậc, không phân biệt hành động tương tác giàu thông tin (`eating`, `riding`, `playing`, `holding`) với động từ mặc/trang phục (`wear`) hay trạng thái tĩnh/tư thế (`sitting`).
   - Quan hệ chạm `primary_object_id` được cộng điểm neo lớn; khi `primary_object_id` là `stadium`, các cạnh tĩnh (`spectators sitting in stadium`, `boy at stadium`) đánh bại `child eating hotdog`, khiến K1 sinh câu mô tả bối cảnh và bỏ sót hành động trung tâm (`E0` bỏ sót hành động động ở **`79/237` ảnh có hành động trong KG**, chỉ chọn được **`66.67%`**).
3. **Phân mảnh thực thể qua nhiều bounding box (`Entity Split`):**
   - Trong Visual Genome, cùng một thực thể thường được chú thích chồng lấn bằng nhiều box (như `boy` `#212746` gắn thuộc tính `young, little` và `child` `#212727` thực hiện cạnh `eating -> hotdog` trên `2410647`, `IoU = 0.5642`). Khi không gom cụm đồng sở chỉ, bậc đồ thị và thuộc tính bị chia đôi khiến đối tượng chính tụt hạng hoặc thiếu thông tin.
4. **Lỗi hình thái danh từ *pluralia tantum* và lặp ngữ nghĩa thuộc tính:**
   - Chuẩn hóa singular trong [normalize_graph.py](file:///d:/KLTN%202026-2027/vietnamese-kg-captioning/scripts/normalize_graph.py) có thể giữ dạng số ít cho danh từ luôn ở số nhiều (ví dụ `raw_names=['short', 'shorts']` → `label="short"`), sinh `"a white short"` hoặc `"A khaki pant"`.
   - Thuộc tính VG chứa cặp đồng nghĩa kích thước/tuổi (`young` + `little` trên `boy`/`child`/`girl`), hoặc gán trùng bộ phận/vai trò người (`hand`, `head`) sau khi gom cụm box.

---

## 3. Thiết kế các thành phần cải tiến (E1–E4)

### 3.1. E1 — Object Ranking cải tiến (`OR5I`)
Giữ nguyên `OR0–OR5` để tái lập `E0`; bổ sung phương pháp `OR5I` trong [kg_ranking.py](file:///d:/KLTN%202026-2027/vietnamese-kg-captioning/scripts/kg_ranking.py) gồm 4 đặc trưng:
$$\text{OR5I}(v) = w_{\text{area}} \cdot \text{area\_salience}(v) + w_{\text{center}} \cdot \text{center}(v) + w_{\text{deg}} \cdot \text{relative\_degree}(v) + w_{\text{fg}} \cdot \text{fg\_prior}(v)$$
Với cấu hình khởi tạo có giải thích cơ sở vật lý–đồ thị: `(0.15, 0.15, 0.40, 0.30)`:
- **`area_salience(v)` (biến đổi bão hòa):** Khuyến khích vật thể có kích thước hợp lý (đỉnh `1.0` quanh vùng `area ∈ [0.18, 0.45]`) và bão hòa giảm nhẹ cho box nền chiếm gần toàn ảnh (`area > 0.50`, ví dụ `stadium` `area=0.8519` → `area_salience=0.6383`) thay vì thưởng tuyến tính.
- **`relative_degree(v)` (bậc tương đối nội bộ ảnh):** $\text{deg}(v) / \max_{u \in V} \text{deg}(u)$ giúp đặc trưng kết nối đồ thị giữ nguyên thang `[0, 1]` bất kể số nút `N` lớn hay nhỏ (`stadium` `relative_degree=0.40`, `hotdog=1.0`, `man=0.80`).
- **`fg_prior(v)` (tiền nghiệm *Things vs. Stuff* có kiểm soát):** Gán `1.0` cho *Things* (người, động vật, vật thể cầm nắm/tương tác), `0.40` cho bề mặt/nội thất trung gian (`SURFACE_FURNITURE_LABELS`), và `0.15` cho bối cảnh/chất liệu (`SCENE_STUFF_LABELS` như `stadium, sky, wall, ground, water, grass`). Không gán `0` và không loại bỏ đối tượng nền — nếu ảnh chỉ có cảnh vật, các đối tượng cảnh quan vẫn được xếp hạng bình thường theo độ nổi bật đồ thị và không gian.

### 3.2. E2 — Relationship Importance & Action-aware Content Selection
Bổ sung `selection_mode='salience'` trong [content_selection.py](file:///d:/KLTN%202026-2027/vietnamese-kg-captioning/scripts/content_selection.py):
- **Phân tầng vị từ (`classify_predicate_salience`):**
  - `dynamic_action` (trọng số `6.9` cho động từ tương tác trực tiếp như `eating, riding, playing, hitting, throwing, nudging...`; `6.5` cho động từ V-ing chuẩn tắc; `6.0` cho `hold/holding`).
  - `posture` (`4.4`: `sitting, standing, lying, kneeling...`).
  - `apparel` (`3.6`: `wear, wearing, dressed in...`).
  - `spatial_directional` / `general_spatial` (`1.6–2.4`: `on, in, at, near, next to...`).
  - `possessive` (`has`: `1.2`, trừ trường hợp mang nghĩa sở hữu vật nổi bật hoặc không đủ hành động).
- **Cân bằng thưởng đối tượng chính (`Primary Object Bonus`):** `+1.5` khi `primary_object_id` là **chủ thể**, chỉ `+0.7` khi là tân ngữ *foreground*, và `0.0` khi là tân ngữ *background/stuff*. Điều này chấm dứt tình trạng một cạnh `at/in stadium` thắng `child eating hotdog`.
- **Chọn lặp đa dạng (`Diversity-aware Selection`):** Tối đa 3 quan hệ; giảm điểm lặp cùng mẫu câu/cùng cặp đối tượng nếu đồ thị còn hành động khác nổi bật. Vẫn giữ nguyên 100% chiều `(subject_id, predicate, object_id)` và hỗ trợ ảnh không cạnh (`TR_EXIST_PAIR`, `TR_EXIST_SINGLE`).

### 3.3. E3 — Entity Deduplication bảo thủ
Triển khai trong [entity_dedup.py](file:///d:/KLTN%202026-2027/vietnamese-kg-captioning/scripts/entity_dedup.py) với hàng rào kiểm chứng chặt:
- Hai nút `(u, v)` chỉ được xét cùng cụm nếu `IoU(bbox_u, bbox_v) >= 0.52` và tương thích nhãn ngữ nghĩa (cùng nhóm `COMPATIBLE_GROUPS` như `{child, boy, kid}` hoặc bao hàm cụm từ).
- **Chặn gộp nhầm tuyệt đối khi:** (a) giữa `u` và `v` có cạnh trực tiếp trong KG; (b) có thuộc tính xung đột (màu sắc/giới tính/tuổi khác nhau); (c) lệch số ít/nhiều không phải biến thể đồng sở chỉ; (d) cùng nhãn hẹp với `IoU < 0.72` mà không có cạnh chung.
- Khi hợp nhất: giữ `canonical_id`, lưu toàn bộ `alias_object_ids[]`, remap quan hệ về `canonical_id`, nối toàn bộ `sources[]` gốc, giữ 100% nguồn gốc. Trên toàn bộ `dev_500`, có **`1,518` cụm được hợp nhất (loại bỏ `2,154` box trùng lặp)** với **`0` ca gộp hai nút có cạnh nối trực tiếp** (`dedup_unsafe_merges = 0`).

---

## 4. Kết quả định lượng E0–E4 & K1_final trên dev_500

Đánh giá bằng [evaluate_k1_ablation.py](file:///d:/KLTN%202026-2027/vietnamese-kg-captioning/scripts/evaluate_k1_ablation.py) trên cùng 500 ảnh `dev_vg_ids.json` (497 ảnh sinh thành công + 3 ảnh đồ thị rỗng `empty_graph` = 500):

| Metric | Phương pháp tính & Mẫu số | E0 Baseline | E1 (`OR5I`) | E2 (Salience) | E3 (Dedup) | E4 Combined | **K1_final** (+Grammar Fix) |
|---|---|---|---|---|---|---|---|
| **Generation Success Rate** | `ok / 500` (3 ảnh `empty_graph`) | `497/500` (99.4%) | `497/500` (99.4%) | `497/500` (99.4%) | `497/500` (99.4%) | `497/500` (99.4%) | **`497/500` (99.4%)** |
| **Background Primary Rate ↓** | `primary_id` là label nền / `497` | `186/497` (**37.42%**) | `40/497` (8.05%) | `11/497` (2.21%) | `189/497` (38.03%) | **`4/497` (0.80%)** | **`4/497` (0.80%)** |
| **Dynamic Action Selection Rate ↑** | Ảnh có hành động động được chọn / `237` ảnh có động từ hợp lệ | `158/237` (66.67%) | `161/237` (67.93%) | **`237/237` (100.0%)** | `166/237` (70.04%) | **`236/237` (99.58%)** | **`236/237` (99.58%)** |
| **Dynamic Action Realization Rate (4-char heuristic) ↑** | Gốc 4 ký tự đầu xuất hiện trong caption / `237` *(xem chú giải)* | `63.29%` | `64.98%` | **`96.62%`** | `66.24%` | `96.20%` | **`96.20%`** |
| **Primary Entity Consistency ↑** | Thực thể chính xuất hiện trong `F_REL_1` hoặc thực thể tồn tại / `497` | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `100.0%` | **`100.0%`** |
| **Selected Fact Coverage ↑** | `covered_fact_ids / selected_facts` | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `100.0%` | **`100.0%`** |
| **Unsupported Fact Rate ↓** | Thuộc tính/đối tượng không thuộc KG gốc | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | **`0.0%` (`0`)** |
| **Relationship Direction Errors ↓** | Cạnh dùng bị đảo ngược `(s, p, o)` so với KG gốc | `0` | `0` | `0` | `0` | `0` | **`0`** |
| **Dedup Merged Clusters / Unsafe Proxy** | Cụm gom được / số cụm nối 2 nút từng có cạnh | `0 / 0` | `0 / 0` | `0 / 0` | `1,518 / 0` | `1,518 / 0` | **`1,518 / 0`** |
| **Redundancy Rate ↓** | Câu lặp hoặc lặp tuổi/kích thước (`young little`) / `497` | `2/497` (0.40%) | `2/497` (0.40%) | `2/497` (0.40%) | `2/497` (0.40%) | `2/497` (0.40%) | **`0/497` (0.00%)** |
| **Grammar Error Rate (Pluralia Tantum Heuristic) ↓** | Cụm dạng `a/an ... short/pant/jean/...` / `497` | `0/497` (0.0%) | `1/497` (0.20%) | `0/497` (0.0%) | `0/497` (0.0%) | `0/497` (0.0%) | **`0/497` (0.00%)** |
| **Avg Caption Words** | Số từ trung bình trên 497 caption | `19.07` | `19.52` | `19.37` | `19.69` | `20.19` | **`20.17`** |
| **Avg Processing Time (ms/img)** | Thời gian pipeline K1 trong JSONL (ms) | `3.292` | `2.394` | `2.394` | `8.905` | `7.970` | **`7.445`** |

> [!IMPORTANT]
> **Giải thích chênh lệch giữa `99.58%` (Dynamic Action Selection) và `96.20%` (4-char Realization Heuristic):**
> Kiểm tra thực tế 9 ảnh khác nhau cho thấy **8/9 ảnh** (`1592528, 2405053, 2404212, 2400725, 2376487, 2357688, 2322916, 2322518`) đều chọn quan hệ `ride` và **đã thể hiện đúng trong caption dưới dạng `"is riding ..."`**, nhưng biểu thức tiền tố 4 ký tự trong script đánh giá (`'ride' in '...riding...'`) không khớp về mặt chuỗi do biến đổi hình thái bỏ `-e`. Ảnh duy nhất thực sự không chọn cạnh `dynamic_action` trong `K1_final` là VG `2326240` (cạnh `"wall supporting kitchen"` bị vượt qua bởi `"man standing in front of stove"` hợp lý hơn về mặt mô tả người).

### Phân tích vai trò từng giai đoạn
- **`E1 (OR5I)`:** Giảm **Background Primary Rate** từ **`37.42%` xuống `8.05%`**.
- **`E2 (Salience)`:** Đẩy **Dynamic Action Selection Rate** từ **`66.67%` lên `100.0%` (`237/237`)** và tự động hạ các cạnh bối cảnh (`Background Primary Rate` giảm còn `2.21%` ngay cả khi giữ `OR5`).
- **`E3 (Dedup)`:** Khi đứng đơn lẻ với `OR5 + baseline`, việc gom box vẫn chưa đủ vì bối cảnh lớn vẫn giữ hạng #1 (`38.03%`). Nhưng khi kết hợp với `E1 + E2` trong **`E4_combined`**, `Background Primary Rate` giảm sâu xuống chỉ còn **`0.80%` (`4/497`)** — toàn bộ 4 ảnh này đều là cảnh vật/công trình ngoài trời (`water`, `clouds`, `bridge`, `snow`), không phải lỗi ưu tiên phông nền đè lên hành động trung tâm.
- **`K1_final` (áp dụng sửa lỗi Grammar & Attribute Redundancy độc lập lên `E4`):** Xử lý dứt điểm `2/497` ca lặp tuổi (`2409892`, `2322716`), loại bỏ nhiễu bộ phận cơ thể sau dedup (ví dụ trên `2326240`: `"A hand head man..."` → `"A man..."`) và khắc phục lỗi danh từ *pluralia tantum* (`a white short` → `white shorts`, `A khaki pant` → `khaki pants`), đưa cả `Redundancy Rate` và `Pluralia Tantum Error Rate` về **`0.00%`** trên `dev_500`.

---

## 5. Đối chiếu chi tiết trên ảnh hồi quy VG 2410647

| Cấu hình | Primary Object | Xếp hạng đáng chú ý | Caption sinh ra |
|---|---|---|---|
| **E0 Baseline** (`OR5`, no dedup, baseline) | `212753` (`stadium`, `0.4716`) | `stadium #1 (0.4716)`, `man #2 (0.2927)`, `boy #3 (0.2888)`, `child #4 (0.2740)`, `hotdog #19 (0.1586)` | `"Spectators are sitting in a stadium. A young little boy is at the stadium. A man is wearing a white short."` |
| **E1 (`OR5I`)** | `212736` (`man`, `0.8588`) | `man #1`, `hotdog #2 (0.7926)`, `boy #3 (0.7807)`, `child #4 (0.7020)`, `stadium #32 (0.4406)` | `"A man is holding a notebook and wearing a white short. The man is writing with a green pen."` |
| **E2 (Salience)** | `212736` (`man`) | Giống E0 (`stadium #1`), nhưng điểm hành động chọn `writing with`, `keeping`, `eating` | `"A man is writing with a green pen. The man is keeping a score. A child is eating a halfeaten hotdog."` |
| **E3 (Dedup)** | `212753` (`stadium`, `0.4730`) | `stadium #1 (0.4730)`, `boy+child #2 (0.3044)`, `man #3 (0.2955)` | `"Spectators are sitting in a stadium. A young little boy is at the stadium. A man is wearing a white short."` |
| **E4 Combined** | `212746` (`boy` ← `child`, `0.9407`) | `boy+child #1 (0.9407)`, `man #2 (0.9233)`, `hotdog #3 (0.7926)`, `spectators #5 (0.7249)`, `stadium #27 (0.4806)` | `"A young little boy is eating a halfeaten hotdog. A man is writing with a green pen. Spectators are watching a game."` |
| **K1_final** (+Grammar Fix) | `212746` (`boy` ← `child`, `0.9407`) | Như E4; lọc thuộc tính lặp `little, small, child` nhưng giữ nguyên provenance trong `dropped_attributes` | `"A young boy is eating a halfeaten hotdog. A man is writing with a green pen. Spectators are watching a game."` |

> [!TIP]
> Trên `2410647`, chỉ khi kết hợp đủ cả **OR5I** (hạ `stadium` từ `#1` xuống `#27`), **Entity Deduplication** (gom `boy #212746` + `child #212727` có `IoU = 0.5642` lên hạng `#1` với `relative_degree = 1.0`) và **Salience Selection** (ưu tiên `eating`, `writing with`, `watching`) thì nhân vật trung tâm và hành động ăn hotdog mới đứng đầu câu mô tả một cách tự nhiên bằng luật thuần túy.

---

## 6. Kết luận lựa chọn cấu hình K1 chính thức

Cấu hình được chốt làm **K1 chính thức (`K1_final`)** là:
- **Object Ranking:** `OR5I` với trọng số `(area_salience=0.15, center=0.15, relative_degree=0.40, fg_prior=0.30)`.
- **Entity Deduplication:** Bật (`dedup=True`, `iou_threshold=0.52`, kiểm tra chặn xung đột đa lớp).
- **Content Selection:** `selection_mode='salience'`, `max_relations=3`, `age_diminutive_filter=True`.
- **Grammar & Realization:** `grammar_fix=True` (bảo vệ *pluralia tantum*, loại bỏ thuộc tính dư thừa mà không mất provenance).

Đây là cấu hình đạt cân bằng tốt nhất trên thực nghiệm: giảm tỷ lệ đối tượng chính là bối cảnh xuống **`0.80%`** (chủ yếu còn các ảnh phong cảnh thuần túy), chọn được **`99.58%`** ảnh có hành động động, **`0`** lỗi đảo chiều, **`0`** dữ kiện bịa đặt, **`100%`** bao phủ fact và thời gian trung bình **`7.45 ms/ảnh`**.
