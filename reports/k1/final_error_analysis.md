# Báo cáo Phân tích Lỗi cuối cùng (K1_final trên dev_500 & 2410647)

Báo cáo tổng hợp các lỗi đã được khắc phục từ `E0_baseline` sang `K1_final`, đồng thời ghi nhận trung thực các hạn chế còn tồn tại trong dữ liệu và bộ sinh luật trên `dev_500` (500 ảnh) và ảnh hồi quy `2410647`.

---

## 1. Các lỗi đã khắc phục triệt để

1. **Thiên lệch chọn đối tượng nền có bounding box lớn (`Background Primary Rate`: `37.42%` → `0.80%`):**
   - Trong `E0`, 186/497 ảnh lấy `sky`, `wall`, `stadium`, `grass`, `floor`, `water`, `table`, `field` làm đối tượng chính. Ví dụ điển hình:
     - VG `2410647`: `stadium` (`area=0.8519`) tụt từ `#1` (`0.4716`) xuống `#27` (`0.4806` trong `OR5I`); `boy` + `child` lên `#1` (`0.9407`).
     - VG `2316009`: `E0` sinh `"Branches are hanging over a river."` → `K1_final` sinh `"A man is holding a paddle. A paddling kayaker is rowing in a dark river. A caucasian kayaker is rowing in the river."`
     - VG `2322289`: `E0` sinh `"People are in a room. Green tables are near a wall. Carpet is next to people."` → `K1_final` sinh `"A woman is looking at a book. A lamp is next to a seated girl. A wood floor is under the girl."`
2. **Bỏ sót hành động động (`Dynamic Action Selection Rate`: `66.67%` → `99.58%`):**
   - Trên `237` ảnh `dev_500` có ít nhất một cạnh hành động hợp lệ trong KG gốc, `K1_final` chọn được **`236/237` ảnh** (tăng từ `158/237` của `E0`).
   - Ví dụ VG `2324464`: `E0` bỏ qua cú đánh bóng và chọn `"Spectators are watching a tennis match. Spectators are in stands. There is a standing woman with a wall."` → `K1_final` đưa `"A tennis male man is hitting a tennis ball."` lên đầu.
   - Ví dụ VG `498202`: `E0` chỉ mô tả quần áo → `K1_final` mô tả `"A person is carrying a brown bag. The person is holding a bright pink umbrella. People are holding umbrellas."`
3. **Phân mảnh thực thể qua nhiều bounding box:**
   - Trên `dev_500`, `Entity Deduplication` hợp nhất thành công **`1,518` cụm (`2,154` box trùng lặp)** với **`0` ca hợp nhất hai nút có cạnh nối trực tiếp**. Thuộc tính và cạnh từ các box đồng sở chỉ được giữ nguyên provenance (`alias_object_ids`, `sources[]`).
4. **Lỗi hình thái *pluralia tantum*, lặp thuộc tính tuổi và nhiễu bộ phận cơ thể:**
   - Khắc phục triệt để `2410647` (`white short` → `white shorts`, `young little boy` → `young boy`), `2370932` (`A khaki pant`), `2322716` (`young little girl` → `young girl`), `2409892` (`young little child` → `little careful child`).
   - Loại bỏ các thuộc tính nhiễu bộ phận cơ thể bị kéo vào khi gom box người trên `2326240`: `E4` sinh `"A hand head man wearing a white shirt..."` → `K1_final` làm sạch thành `"A man wearing a white shirt..."`.

---

## 2. Phân tích 4 trường hợp vẫn chọn nền (`bg_primary = 4/497 = 0.80%`)

Kiểm tra toàn bộ 4/497 ảnh trong `K1_final` còn gắn cờ `bg_primary`:

| VG Image ID | Primary Object (`OR5I`) | Caption K1_final | Đánh giá bản chất |
|---|---|---|---|
| `2401205` | `1150350` (`water`) | `"Calm small water is during a day. A dock is next to the water. Green plantations are next to the dock."` | Cảnh hồ/bến thuyền; `water` giữ vai trò trục gắn kết của bến và thảm thực vật, tuy nhiên bỏ qua `boat` do `water` có bậc cao. |
| `2387666` | `4529177` (`clouds`) | `"Wispy clouds are in the blue sky."` | Đồ thị rất thưa cạnh; `clouds` là một trong rất ít nút có cạnh. |
| `2381023` | `542617` (`bridge`) | `"A large gray bridge spans calm water. An opera house is in a distance. A building is near the opera house."` | **Hợp lý:** Cây cầu (`bridge`) là chủ thể kiến trúc nổi bật nhất trong ảnh toàn cảnh (`bridge spans calm water`). |
| `2345691` | `2645855` (`snow`) | `"Patchy grass is poking through thin snow. White sheep are on the side of a building. The sheep are near a bare tree."` | Cảnh quan tuyết phủ + cừu; cả 3 dữ kiện quan trọng (cỏ xuyên tuyết, bầy cừu trắng, cây trụi lá) đều được đưa vào caption. |

---

## 3. Phân tích ca ngoại lệ `dynamic_action` & chênh lệch `99.58%` vs `96.20%`

- **VG `2326240` (ca duy nhất trong `237` ảnh không chọn `dynamic_action`):**
  - KG gốc chứa cạnh `(wall, supporting, kitchen)`. Thuật toán `salience` vẫn đánh giá `man standing in front of stove`, `man standing inside restaurant`, `man wearing white shirt` cao hơn do `man` là tác nhân con người thực thụ thay vì vách tường hỗ trợ căn bếp.
- **Chênh lệch trên thước đo chuỗi 4 ký tự (`236/237 = 99.58%` chọn vs `228/237 = 96.20%` khớp chuỗi):**
  - 8 ảnh (`1592528, 2405053, 2404212, 2400725, 2376487, 2357688, 2322916, 2322518`) đều chọn đúng cạnh `ride` và **sinh chính xác thành `"is riding ..."`**. Heuristic 4 ký tự trong `evaluate_k1_ablation.py` tìm chuỗi `"ride"` nên không khớp `"riding"`. Thực chất cả `236/237` ảnh đã thể hiện đúng động từ hành động.

---

## 4. Hạn chế còn tồn tại (Dữ liệu VG gốc & Giới hạn bộ luật)

1. **Đồ thị rỗng (`3/500` trên `dev_500`, ví dụ `2331582`; và `2399515` trong bộ demo):**
   - KG chuẩn hóa không có object nào (`empty_graph`). Pipeline trả về `generation_status="error"`, `error_reason="empty_graph"`, tuyệt đối không bịa caption.
2. **Nhiễu nhãn gốc Visual Genome (nhãn là tính từ hoặc lỗi gộp từ trong predicate):**
   - Một số object VG chỉ có tên là màu sắc/tính từ (không có danh từ vật thể) nên K1 vẫn phải bảo toàn nguyên văn theo quy tắc không thêm dữ kiện ngoài KG:
     - VG `2380211`: `"A black man wearing a black is performing an ollie."` (`"a black"` từ object chỉ gắn label `"black"`).
     - VG `2398166`: `"A purple is over the carriage."` (object mang label `"purple"`).
     - VG `2348880`: `"The sign has a white."` (object mang label `"white"`).
   - Một số predicate gốc trong VG chứa lẫn tân ngữ:
     - VG `2370932`: `raw_predicate = "holding consoles"` đi tới object `"controller"` → `"The man is holding consoles a controller."`
   - Một số cặp `attribute` + `label` gần nghĩa nhưng không nằm trong bảng lọc hẹp vẫn xuất hiện tự nhiên từ KG gốc (ví dụ `2315818`: `"a gray grey hat"` từ `attr="gray"` trên `label="grey hat"`).
3. **12 ảnh vẫn kích hoạt `TR_REL_FALLBACK` trên `dev_500`:**
   - Gồm các ID: `2402096, 2391459, 2388551, 2387478, 2379297, 2375799, 2366244, 2360878, 2360331, 2354137, 2344255, 2413142`. Đây là các vị từ hiếm hoặc cấu trúc bất quy tắc vượt ngoài 21 mẫu tổng quát. Chúng được bảo toàn an toàn ở mức câu tối giản và là đầu vào lý tưởng để giai đoạn **LLM Refinement** làm mượt diễn đạt mà vẫn kiểm chứng được từng fact.

---

## 5. Nghiên cứu trường hợp VG `2410985` (Hạn chế ở Content Selection & Aggregation trên cảnh tĩnh)

Kiểm tra trực tiếp dữ liệu Visual Genome gốc (`image_data.json`: `500×375`, `coco_id = null`, `flickr_id = 5004828849`; `scene_graphs.json` & `attributes.json`: 42 objects, 61 relationships gốc → 44 quan hệ duy nhất; `region_descriptions.json`: 50 vùng) đối chiếu giữa `E0` và `K1_final`:

- **E0 (`OR5`, `primary=318044 kitchen`):** `"A white refrigerator is in a kitchen. A white gas stove is in the kitchen. A shiny silver teakettle is on the stove."`
- **K1_final (`OR5I + Dedup + Salience + Grammar Fix`, `primary=318023 stove`):** `"There is a white gas stove with a burner. The stove is with a gas burner. A shiny silver teakettle is on the stove."`

### Phân rã nguyên nhân theo từng bước
1. **Entity Deduplication (không ảnh hưởng):** `merged_clusters = 0`, `aliases_removed = 0`; kết quả khi tắt dedup giữ nguyên giống hệt `K1_final`.
2. **Object Ranking `OR5I` (tác nhân gián tiếp nhẹ):** `stove (318023)` đứng `#1 (0.8955)` nhỉnh hơn `refrigerator (318015)` ở `#2 (0.8938)`, `plant (318014)` đứng `#3 (0.5256)`, `teakettle (318020)` đứng `#4 (0.5230)`, trong khi các `burner` chỉ đứng `#6 (0.4970)`, `#7 (0.4878)`, `#9`, `#10` và `magnet #318017` đứng `#8 (0.4807)`. `kitchen (318044)` hạ xuống `#38 (0.3442)` do `fg_prior = 0.15`.
3. **Content Selection (`_edge_score` & `_surface_sig` — nguyên nhân gốc chính):**
   - Trong cảnh tĩnh không có `dynamic_action`, vị từ yếu `with` (`cat='possessive', cat_base=1.5`) đi từ `primary_id = stove` nhận đủ `+1.5` (`primary subject bonus`), `1.2 * s_norm`, `0.8 * o_norm` và `+0.5` (`both_fg`), đạt `5.4048` (`318051 burner`, `#1`), `5.3857` (`318049 burner`, `#2`), `5.3476` (`318050`), `5.3286` (`318052`) — vượt cả `(318020 teakettle, on, stove)` (`5.3143`, `#5`), `(318014 plant, top of, 318015 refrigerator)` (`4.8238`, `#16`), và `(318017 magnet, on, 318015 refrigerator)` (`4.4810`, `#19`).
   - Do `_surface_sig` đưa thuộc tính tân ngữ vào khóa trùng lặp, `318051 (burner)` và `318049 (gas burner)` tạo thành hai chữ ký khác nhau nên cùng được chọn (`F_REL_1`, `F_REL_2`), trong khi `318050` và `318052` mới bị loại là `duplicate_surface_triple`.
   - `kitchen` bị loại có chủ đích khỏi top cạnh vì bị trừ điểm nền (`general_spatial` hướng vào *scene/stuff*).
4. **Content Aggregation (lỗi diễn đạt bề mặt):** Do cả `FRAG_1` và `FRAG_2` dùng `TR_REL_POSSESSIVE_WITH` có `special_mode = 'with'`, hàm `_try_merge_pair` thoát sớm, nên hệ thống render tách hai câu gượng: `"There is a white gas stove with a burner. The stove is with a gas burner."`

> [!NOTE]
> Theo phạm vi đợt chuẩn hóa repository này, thuật toán `K1_final` được giữ nguyên toàn vẹn để bảo toàn mốc thực nghiệm `v0.1.0-k1`; việc khắc phục bài toán *Information Gain / Semantic Redundancy* cho cảnh tĩnh như `2410985` thuộc giai đoạn kế tiếp.
