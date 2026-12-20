# Báo cáo Triển khai Hoàn thiện K1 Pipeline (OR5I + Entity Dedup + Salience Selection)

## 1. Tổng quan kiến trúc và cấu hình K1 cuối cùng

Pipeline chính thức đến K1 hiện gồm 8 bước hoàn toàn xác định (không sử dụng LLM hay caption tham chiếu):

```
KG Template → KG Normalization → Object Ranking (OR5I) → Entity Deduplication → Relationship Importance & Content Selection (Salience) → Template Rule (21 rules) → Fragment Generation → Content Aggregation → Complete K1 Caption
```

Cấu hình **K1 cuối cùng (`K1_final`)** được chọn dựa trên kết quả thực nghiệm ablation `E0–E4` (chi tiết trong [ablation_e0_e4_report.md](../../reports/k1/ablation_e0_e4_report.md)):
- **Object Ranking (`OR5I`):** Trọng số `(area_salience=0.15, center=0.15, relative_degree=0.40, fg_prior=0.30)`. Giữ nguyên `OR0–OR5` trong [kg_ranking.py](../../src/kg_captioning/graph/kg_ranking.py) để tái lập `E0_baseline`.
- **Entity Deduplication (`dedup=True`):** Triển khai trong [entity_dedup.py](../../src/kg_captioning/graph/entity_dedup.py) (`iou_threshold=0.52`), hợp nhất cụm đồng sở chỉ (vd `child` + `boy`) nhưng chặn gộp hai đối tượng có cạnh trực tiếp, mâu thuẫn thuộc tính hoặc cùng nhãn hẹp tách biệt.
- **Content Selection (`selection_mode='salience'`, `max_relations=3`):** Phân tầng tầm quan trọng vị từ (`dynamic_action` > `posture` > `apparel` > `spatial/possessive`), cân bằng thưởng chủ thể chính và đa dạng hóa quan hệ trong [content_selection.py](../../src/kg_captioning/selection/content_selection.py).
- **Grammar & Attribute Redundancy Fixes (`grammar_fix=True`, `age_diminutive_filter=True`):** Bảo vệ danh từ *pluralia tantum* (`shorts, pants, jeans, trousers, sunglasses, scissors...`) trong [rule_generator.py](../../src/kg_captioning/generation/rule_generator.py), lọc lặp tuổi/kích thước (`young`/`little`/`small`), lọc nhiễu bộ phận cơ thể sau dedup, đồng thời giữ nguyên provenance trong `dropped_attributes`; hỗ trợ dồn cặp cùng vị từ liền kề trong [content_aggregator.py](../../src/kg_captioning/generation/content_aggregator.py).

---

## 2. Tổng hợp kết quả thực nghiệm & Thời gian chạy

| Bộ dữ liệu / Cấu hình | Số ảnh (`ok/total`) | Background Primary ↓ | Dynamic Action Selection ↑ | Dedup Clusters (Unsafe) | Redundancy / Pluralia Err ↓ | Thời gian trung bình / tổng |
|---|---|---|---|---|---|---|
| `E0_baseline` (`dev_500`) | `497 / 500` | `186/497` (`37.42%`) | `158/237` (`66.67%`) | `0` (`0`) | `2/497` / `0/497` | `3.292 ms/img` |
| `E4_combined` (`dev_500`, trước grammar fix) | `497 / 500` | `4/497` (`0.80%`) | `236/237` (`99.58%`) | `1,518` (`0`) | `2/497` / `0/497` | `7.970 ms/img` |
| **`K1_final`** (`dev_500`) | **`497 / 500`** | **`4/497` (`0.80%`)** | **`236/237` (`99.58%`)** | **`1,518` (`0`)** | **`0/497` / `0/497`** | **`7.445 ms/img`** (`3.7003 s`) |
| **`first_100_final`** (`first_100`) | **`100 / 100`** | — | — | **`220` (`0`)** | — | **`6.759 ms/img`** (`0.6759 s`) |

Cả `K1_final` (`2,456 / 2,456 facts`) và `first_100_final` (`542 / 542 facts`) đều đạt **`100%` Selected Fact Coverage**, **`0` Unsupported Facts** và **`0` Relationship Direction Errors**.

---

## 3. 20 Ví dụ đối chiếu E0 Baseline → K1_final kèm Provenance

| # | VG ID | Primary Object (`K1_final`) | Dedup (clusters / aliases) | Caption E0 Baseline | Caption K1_final | Applied Rules & Fact Provenance tóm tắt |
|---|---|---|---|---|---|---|
| 1 | `2410647` *(regression)* | `212746` (`boy`) | `2` / `-2` | Spectators are sitting in a stadium. A young little boy is at the stadium. A man is wearing a white short. | **A young boy is eating a halfeaten hotdog. A man is writing with a green pen. Spectators are watching a game.** | `TR_ATTR_PRENOMINAL` ×3, `TR_REL_ING_PHRASE` ×3, `TR_AGG_MULTI_SENTENCE` · Covered `6/6`: `F_REL_1(212746[alias 212727], eating, 212729)` [rel `211290`], `F_REL_2(212736, writing with, 212732)` [rel `211288`], `F_REL_3(212740, watching, 212741)` [rel `211292`], `F_ATTR_212746(['young']; dropped: little, small, child)` |
| 2 | `2316009` | `4240323` (`man`) | `8` / `-13` | Branches are hanging over a river. | **A man is holding a paddle. A paddling kayaker is rowing in a dark river. A caucasian kayaker is rowing in the river.** | `TR_ATTR_PRENOMINAL` ×3, `TR_REL_NORMALIZED_ACTION`, `TR_REL_ING_PHRASE` ×2, `TR_AGG_MULTI_SENTENCE` · Covered `6/6`: `F_REL_1(4240323, hold, 4240324)` [rel `4658169`], `F_REL_2(4491368, rowing in, 4491364)` [rel `4759496`], `F_REL_3(4491363, rowing in, 4491364)` [rel `4759494`] |
| 3 | `2320800` | `4224705` (`umbrella`) | `12` / `-24` | Large brown water is in a small pond. A duck is in the water. White ducks are in the water. | **A person is holding a big blue umbrella. Rocks are surrounding a small pond. Birds are swimming by a shore.** | `TR_ATTR_PRENOMINAL` ×2, `TR_REL_NORMALIZED_ACTION`, `TR_REL_ING_PHRASE` ×2, `TR_AGG_MULTI_SENTENCE` · Covered `5/5`: `F_REL_1(4224638, hold, 4224705)` [rels `4651817, 4651822`], `F_REL_2(4224667, surrounding, 4224696)` [rel `4651836`], `F_REL_3(4224644, swimming by, 4224645)` [rel `4651825`] |
| 4 | `2322289` | `2716490` (`woman`) | `16` / `-20` | People are in a room. Green tables are near a wall. Carpet is next to people. | **A woman is looking at a book. A lamp is next to a seated girl. A wood floor is under the girl.** | `TR_ATTR_PRENOMINAL` ×2, `TR_REL_ING_PHRASE`, `TR_REL_SPATIAL_PREP` ×2, `TR_AGG_MULTI_SENTENCE` · Covered `5/5`: `F_REL_1(2716490, looking at, 3529514)` [rel `3651358`], `F_REL_2(3156396, next to, 3305656)` [rel `3651335`], `F_REL_3(3410054, under, 3305656)` [rel `3651348`] |
| 5 | `498202` | `1076043` (`person`) | `0` / `0` | A woman older person is wearing a white shirt and a long black skirt. The person is wearing black dressy shoes. | **A person is carrying a brown bag. The person is holding a bright pink umbrella. People are holding umbrellas.** | `TR_ATTR_PRENOMINAL` ×2, `TR_REL_ING_PHRASE`, `TR_REL_NORMALIZED_ACTION` ×2, `TR_AGG_MULTI_SENTENCE` · Covered `5/5`: `F_REL_1(1076043, carrying a, 1076054)` [rel `3203138`], `F_REL_2(1076043, hold, 1076044)` [rels `3203133, 3203147, 3203148`], `F_REL_3(1076047, hold, 1076048)` [rel `3203135`] |
| 6 | `2324464` | `4004251` (`man`) | `2` / `-4` | Spectators are watching a tennis match. Spectators are in stands. There is a standing woman with a wall. | **A tennis male man is hitting a tennis ball. Spectators are watching a tennis match. A judge is watching a tennis court.** | `TR_ATTR_PRENOMINAL` ×3, `TR_REL_ING_PHRASE` ×3, `TR_AGG_MULTI_SENTENCE` · Covered `6/6`: `F_REL_1(4004251, hitting, 4004252)` [rel `4561827`], `F_REL_2(4004243, are watching, 4004244)` [rel `4561826`], `F_REL_3(4078979, watching, 4078980)` [rel `4593146`] |
| 7 | `1159610` | `1077258` (`woman`) | `0` / `0` | A glass wall has a rectangle window. A light is on green manicured grass. | **A woman is wearing black pants. The woman has a shoe. A man has jeans.** | `TR_ATTR_PRENOMINAL`, `TR_REL_NORMALIZED_ACTION`, `TR_REL_POSSESSIVE_HAS` ×2, `TR_AGG_MULTI_SENTENCE` · Covered `4/4`: `F_REL_1(1077258, wear, 1077259)` [rel `3204420`], `F_REL_2(1077258, has, 1077266)` [rels `3204425, 3204426`], `F_REL_3(1077268, has, 1077269)` [rel `3204424`] |
| 8 | `2322716` | `3457905` (`girl`) | `4` / `-5` | Black shoes are on a young little girl. | **Black shoes are on a young girl.** | `TR_ATTR_PRENOMINAL` ×2, `TR_REL_SPATIAL_PREP` · Covered `3/3`: `F_REL_1(2739778, on, 3457905)` [rel `3648137`], `F_ATTR_3457905(['young']; dropped: little)` |
| 9 | `2409892` | `230984` (`child`) | `0` / `0` | A young little child is wearing a red tie and holding a thick yellow brush. The child is wearing a shirt. | **A little careful child holding a thick yellow brush is painting a painted white plate. The child is sticking out a tongue.** | `TR_ATTR_PRENOMINAL` ×3, `TR_REL_ING_PHRASE` ×2, `TR_REL_NORMALIZED_ACTION`, `TR_2REL_SUBJ_MOD_ACTION`, `TR_AGG_MULTI_SENTENCE` · Covered `6/6`: `F_REL_1(230984, painting, 230982)` [rel `238730`], `F_REL_2(230984, hold, 230976)` [rel `238732`], `F_REL_3(230984, sticking out, 230989)` [rel `238747`], `F_ATTR_230984(dropped: young)` |
| 10 | `2326240` | `3986979` (`man`) | `11` / `-20` | A man is standing inside a kitchen. A huge silver oven is standing inside the kitchen. A silver wall is supporting the kitchen. | **A man wearing a white shirt is standing in front of a stove. The man is standing inside a restaurant.** | `TR_ATTR_PRENOMINAL`, `TR_REL_ING_PHRASE` ×2, `TR_REL_NORMALIZED_ACTION`, `TR_2REL_SUBJ_MOD_ACTION`, `TR_AGG_MULTI_SENTENCE` · Covered `4/4`: `F_REL_1(3986979, standing in front of, 3987016)` [rel `4554679`], `F_REL_2(3986979, standing inside, 3986978)` [rel `4554676`], `F_REL_3(3986979, wear, 3986983)` [rels `4554678, 4554705`] |
| 11 | `2315818` | `2835454` (`man`) | `4` / `-6` | White snow is on a hill top. The snow is on a hill. Snow is on the ground. | **A man is wearing a black jacket and a gray grey hat. The man is wearing black pants.** | `TR_ATTR_PRENOMINAL` ×2, `TR_REL_NORMALIZED_ACTION` ×3, `TR_AGG_SHARED_PRED_COORD`, `TR_AGG_MULTI_SENTENCE` · Covered `5/5`: `F_REL_1(2835454, wear, 3476465)` [rel `3783958`], `F_REL_2(2835454, wear, 2903142)` [rel `3689145`], `F_REL_3(2835454, wear, 3328458)` [rel `3931754`] |
| 12 | `2322129` | `4177255` (`boy`) | `3` / `-4` | A boy is holding a stuffed brown bear and wearing a sweater. A chair is behind the boy. | **A boy is holding a stuffed brown bear and wearing a sweater. A toddler is holding the bear.** | `TR_ATTR_PRENOMINAL`, `TR_REL_NORMALIZED_ACTION` ×3, `TR_2REL_SUBJ_COORD_ACTIONS`, `TR_AGG_MULTI_SENTENCE` · Covered `4/4`: `F_REL_1(4177255, hold, 4177257)` [rels `4632977, 4632981`], `F_REL_2(4177279, hold, 4177257)` [rel `4632988`], `F_REL_3(4177255, wear, 4177256)` [rel `4632979`] |
| 13 | `2348880` | `879068` (`sign`) | `1` / `-1` | A red metal sign says "stop". A white word is on the sign. A t is on the sign. | **A red metal sign says "stop". A tagged sign says "all war". The sign has a white.** | `TR_ATTR_PRENOMINAL` ×2, `TR_REL_SAYS` ×2, `TR_REL_POSSESSIVE_HAS`, `TR_AGG_MULTI_SENTENCE` · Covered `5/5`: `F_REL_1(879068, says, 879069)` [rel `2544077`], `F_REL_2(879074, says, 879090)` [rel `2544095`], `F_REL_3(879068, has, 879079)` [rel `2544085`] |
| 14 | `2345691` *(cảnh quan)* | `2645855` (`snow`) | `7` / `-11` | Snow is on the ground. Patchy grass is poking through snow. Sheep are near a bare tree. | **Patchy grass is poking through thin snow. White sheep are on the side of a building. The sheep are near a bare tree.** | `TR_ATTR_PRENOMINAL` ×4, `TR_REL_ING_PHRASE`, `TR_REL_PREPOSITIONAL_FIX`, `TR_REL_SPATIAL_PREP`, `TR_AGG_MULTI_SENTENCE` · Covered `7/7`: `F_REL_1(2902434, poking through, 2645855)` [rel `3864459`], `F_REL_2(2061013, on side of, 3395805)` [rel `3864450`], `F_REL_3(2061013, near, 2042205)` [rel `3864448`] |
| 15 | `498008` *(no-edge)* | `3283997` (`sign`) | `0` / `0` | There is a large black purse and a black sign. | **There is a black sign and a large black purse.** | `TR_EXIST_PAIR` · Covered `2/2`: `F_ENT_3283997` (`sign`), `F_ENT_1727373` (`purse`) |
| 16 | `2331582` *(empty)* | `None` | `0` / `0` | `""` (`error: empty_graph`) | **`""` (`error: empty_graph`)** | Không bịa dữ kiện (`generation_status="error"`, `error_reason="empty_graph"`) |
| 17 | `61512` | `1072844` (`horse`) | `0` / `0` | A standing brown horse wearing a bridle is in grassy lush grass. A dark brown spotted horse is nudging the horse. | **A dark brown spotted horse is nudging a standing brown horse. The horse is wearing a bridle. The horse has a mane.** | `TR_ATTR_PRENOMINAL` ×2, `TR_REL_ING_PHRASE`, `TR_REL_NORMALIZED_ACTION`, `TR_REL_POSSESSIVE_HAS`, `TR_AGG_MULTI_SENTENCE` · Covered `5/5`: `F_REL_1(1072846, nudging, 1072844)` [rel `3199956`], `F_REL_2(1072844, wear, 1072847)` [rel `3199952`], `F_REL_3(1072844, has, 1072859)` [rel `3199958`] |
| 18 | `2370932` *(kèm nhiễu VG)* | `1661971` (`man`) | `5` / `-7` | Boys are playing video games. A man is playing on a flat screen. A wearing man is playing on the screen. | **A wearing man is playing on a flat screen. Boys are playing video games. The man is holding consoles a controller.** | `TR_ATTR_PRENOMINAL` ×2, `TR_REL_ING_PHRASE` ×3, `TR_AGG_MULTI_SENTENCE` · Covered `5/5`: `F_REL_1(1661971, playing on a, 1661974)` [rel `4319173`], `F_REL_2(2291247, playing, 2291246)` [rel `4319165`], `F_REL_3(1661971, holding consoles, 2044879)` [rel `4319168`] |
| 19 | `2410878` | `319503` (`hand`) | `0` / `0` | A rug is on a floor. A man is wearing a blue sweater and colored glasses. | **A hand is holding a yellow napkin. A man is wearing a blue sweater. A blue plate has a blue design.** | `TR_ATTR_PRENOMINAL` ×4, `TR_REL_NORMALIZED_ACTION` ×2, `TR_REL_POSSESSIVE_HAS`, `TR_AGG_MULTI_SENTENCE` · Covered `7/7`: `F_REL_1(319503, hold, 319476)` [rel `464396`], `F_REL_2(319470, wear, 319501)` [rel `464394`], `F_REL_3(319478, has, 319487)` [rel `464393`] |
| 20 | `2409068` | `249707` (`man`) | `0` / `0` | A jumping athletic man is wearing black shorts and clothing. The man is wearing a yellow shirt. | **A jumping athletic man wearing black shorts is playing a yellow circle frisbee. The man is wearing clothing.** | `TR_ATTR_PRENOMINAL` ×3, `TR_REL_ING_PHRASE`, `TR_REL_NORMALIZED_ACTION` ×2, `TR_2REL_SUBJ_MOD_ACTION`, `TR_AGG_MULTI_SENTENCE` · Covered `6/6`: `F_REL_1(249707, playing, 249706)` [rels `270100, 270109`], `F_REL_2(249707, wear, 249711)` [rels `270105, 270113`], `F_REL_3(249707, wear, 249714)` [rel `270099`] |

---

## 4. Danh sách file thay đổi & Kiểm thử

### Các file mã nguồn & báo cáo chính
- **Tạo mới:**
  - [entity_dedup.py](../../src/kg_captioning/graph/entity_dedup.py) — Module gom cụm thực thể đồng sở chỉ bảo thủ và bảo toàn provenance.
  - [evaluate_k1_ablation.py](../../experiments/ablation/evaluate_k1_ablation.py) — Bộ đánh giá 11 chỉ số chẩn đoán không đọc COCO.
  - [test_k1_improvements.py](../../tests/test_k1_improvements.py) — 5 unit/regression tests mới (`2410647`, người đứng gần không gộp, provenance khi gộp, *pluralia tantum* + lặp thuộc tính, ảnh phong cảnh & đồ thị biên).
  - [ablation_e0_e4_report.md](../../reports/k1/ablation_e0_e4_report.md), [final_error_analysis.md](../../reports/k1/final_error_analysis.md), [final_implementation_report.md](../../reports/k1/final_implementation_report.md).
- **Cập nhật:**
  - [kg_ranking.py](../../src/kg_captioning/graph/kg_ranking.py) (`OR5I`, giữ nguyên `OR0–OR5`).
  - [content_selection.py](../../src/kg_captioning/selection/content_selection.py) (`selection_mode='salience'`, `age_diminutive_filter`).
  - [rule_generator.py](../../src/kg_captioning/generation/rule_generator.py) (`grammar_fix` cho *pluralia tantum* không làm hỏng noun-adjunct như *jean jacket*).
  - [content_aggregator.py](../../src/kg_captioning/generation/content_aggregator.py) (dồn cặp liền kề cùng `(subject_id, predicate)` trước phối hợp).
  - [run_k1_pipeline.py](../../src/kg_captioning/pipeline.py) (cờ `--method`, `--dedup`, `--selection-mode`, `--grammar-fix`).
  - [demo_service.py](../../demo/demo_service.py) & [demo_app.py](../../demo/app.py) (cấu hình chính thức `K1_final` + giao diện thử nghiệm `OR5I`, `Dedup`, `Salience`, `OR0–OR5` in-memory).
  - [test_k1_pipeline.py](../../tests/test_k1_pipeline.py) & [test_demo.py](../../tests/test_demo.py).

### Tổng kết kiểm thử
- **Unit & Regression Test Suite (`unittest discover -s tests -p "test*.py"`):** **39/39 tests đạt** (`test_alignment.py`: 9, `test_kg_ranking.py`: 8, `test_k1_pipeline.py`: 13, `test_k1_improvements.py`: 5, `test_demo.py`: 4).
- **Streamlit UI Smoke Test (`AppTest`):** Không có ngoại lệ trên [demo_app.py](../../demo/app.py).
- **Đối chiếu dữ liệu & Provenance:** `verify_dataset_alignment.py` (`50,918` ảnh, `254,733` captions) và `prepare_alignment.py --check` đều đạt; `E0_baseline` giữ nguyên SHA-256 `52F4848AFCD6570542C8E21C62CCA56B2CAB1959F6AB5EF9586F98490172E2AA`.

---

## 5. Giới hạn còn tồn tại & Bước tiếp theo

- **Giới hạn đã nhận diện:** Độ nhiễu của nhãn gốc Visual Genome (nhãn chỉ là tính từ màu sắc như `"black"`, `"purple"`, `"white"`; vị từ ghép sẵn danh từ như `"holding consoles"`), vị từ hiếm dùng `TR_REL_FALLBACK` (`12/497` ảnh), và `3/500` đồ thị rỗng.
- **Định hướng bước tiếp theo:** Đưa đầu ra `K1_final` (kèm `selected_facts` và `fact_provenance`) vào bước **LLM Refinement → Fact Verification → Evaluation** để làm mượt câu tiếng Anh trên các trường hợp fallback/rời rạc mà vẫn bảo toàn 100% kiểm chứng dữ kiện và đo lường chính thức trên tập MS COCO.
