# Critical Audit — Object Ranking & Content Selection (Case Study VG `2410647` & `dev_500`)

> **Phạm vi tài liệu:** Chỉ thực hiện **audit định lượng, phân tích nguyên nhân gốc (Root Cause Analysis), nghiên cứu cơ sở khoa học và thiết kế thực nghiệm kiểm chứng**. Chưa chỉnh sửa mã nguồn pipeline K1.

---

## 1. Root Cause Analysis (Phân tích nguyên nhân gốc)

Trên ảnh VG `2410647` (`500×375`, 40 objects, 31 relationships), đồ thị chứa chuỗi sự kiện trung tâm `child → eating → hotdog`, `child → hold → hotdog`, `boy → chewing → hotdog`, nhưng K1 lại sinh:
> *"Spectators are sitting in a stadium. A young little boy is at the stadium. A man is wearing a white short."*

Qua truy vết toàn bộ pipeline (`OR0–OR5` trong [kg_ranking.py](../../src/kg_captioning/graph/kg_ranking.py), `select_content` trong [content_selection.py](../../src/kg_captioning/selection/content_selection.py), `noun_number` trong [rule_generator.py](../../src/kg_captioning/generation/rule_generator.py)), lỗi này **không phải lỗi đơn lẻ** mà là kết quả cộng hưởng của **5 lỗ hổng mang tính hệ thống**:

1. **Thiên lệch kích thước-tâm hình học & bất cân xứng thang đo trong `OR5` (`Background Container Bias`):**
   - Trong `OR5` ($\alpha = 0{,}5 \Rightarrow w = (0{,}25, 0{,}25, 0{,}50)$), `area` ($A$) và `center` ($C$) cùng nằm trên $[0, 1]$ với giá trị rất cao cho vùng nền/không gian bao trùm (`stadium`: $A = 0{,}8519$, $C = 0{,}9321$). Một hộp chiếm $>80\%$ khung hình tự động ép tâm hộp gần tâm ảnh ($r_{\text{Pearson}}(A, C) = 0{,}4119$ trên toàn VG).
   - Ngược lại, `graph_score` $= \frac{\text{distinct\_neighbors}}{\max(1, n - 1)}$ chia cho $n - 1 = 39$. Ngay cả nút kết nối nhiều nhất toàn đồ thị là `hotdog` (5 láng giềng phân biệt, **#1 ở `OR3`**) cũng chỉ đạt $G = 5/39 = 0{,}1282$.
   - Hệ quả: Dù trọng số danh nghĩa của `graph_score` là $0{,}50$, đóng góp thực tế vào `stadium` từ không gian là **$0{,}2130 + 0{,}2330 = 0{,}4460$ (94,6% điểm)**, trong khi `graph_score` chỉ đóng góp **$0{,}0256$ (5,4%)**. Do đó `stadium` đứng **#1 ở `OR1`, `OR2`, `OR4`, `OR5`**, còn `hotdog` bị đẩy xuống **#19** ($0{,}1586$).
2. **`META_SCENE_LABELS` quá hẹp và thưởng neo `primary_object_id` khuếch đại bối cảnh:**
   - `META_SCENE_LABELS` trong `content_selection.py` chỉ chặn 9 từ trừu tượng (`photo`, `picture`, `image`, `scene`...), bỏ sót các danh từ nền/vùng bao vật lý (*stuff / scene containers*) như `stadium`, `sky`, `wall`, `ground`, `room`, `street`, `field`, `water`.
   - Khi `stadium` (#1) trở thành `primary_object_id`, hàm `_edge_score` cộng thẳng **`+2.4`** cho mọi cạnh có `object_id == primary_id`. Khoản thưởng này đẩy các quan hệ bối cảnh yếu như `boy → at → stadium` (`base_score = 3.0` → `7.825`, hạng #2) và `spectators → sitting in → stadium` (`9.188`, hạng #1) vượt lên trên các hành động tương tác cốt lõi.
3. **Không phân tầng ngữ nghĩa động từ trong `ACTION_VERBS` (`Predicate Salience Blindness`):**
   - `ACTION_VERBS` gán đồng hạng `base_score = 5.0` cho cả trạng thái mặc đồ/tư thế tĩnh (`wear`, `sitting in`, `standing on`, `parked on`) lẫn hành động tương tác động giàu ngữ nghĩa (`eating`, `holding`, `chewing`, `riding`, `playing`).
   - Kết hợp với thứ hạng cao giả tạo của `short` (#5 do $C = 0{,}9245$), `man → wear → short` đạt `7.362`, đánh bại `child → eating → hotdog` (`6.938`, hạng #6) đúng lúc giới hạn `max_relations = 3` cắt danh sách ở vị trí #3.
4. **Trùng lặp thực thể chưa hợp nhất từ VG (`Duplicate Bounding Box Dilution`):**
   - `child` (`212727`, `raw_names=['child', 'littleboy', 'boys']`) và `boy` (`212746`, `raw_names=['boy']`) có **$\text{IoU} = 0{,}5642$** và cùng tương tác với `hotdog` (`child eating/hold hotdog`, `boy chewing hotdog`). Tương tự `man` (`212736`) và `person` (`212757`) có **$\text{IoU} = 0{,}4763$**.
   - Việc không gom cụm/đồng tham chiếu thực thể chồng lấn làm bậc đồ thị của nhân vật chính bị chia nhỏ (`boy`: 4 láng giềng, `child`: 3 láng giềng thay vì ~6) và dẫn tới nhắc lặp/rời rạc giữa các cạnh.
5. **Chuẩn hóa danh từ `pluralia-tantum` (`short`/`shorts`) và dư thừa ngữ nghĩa thuộc tính (`young`/`little`):**
   - `212731` có `raw_names=['short', 'shorts']`, `normalize_graph.py` lấy phần tử đầu `label='short'`, trong khi `PLURAL_ONLY` của `rule_generator.py` chỉ liệt kê `'shorts'` nên sinh sai ngữ pháp `"a white short"`.
   - `boy` (`212746`) có `attributes=['young', 'little', 'small']`. `select_attributes` loại `'small'` (trùng nhóm `size` với `'little'`), nhưng giữ cả `'young'` (`state`) và `'little'` (`size`), tạo cụm dư thừa `"young little boy"`.

---

## 2. Bảng điểm chi tiết Object & Relationship trên VG `2410647`

### 2.1 Bảng xếp hạng 40 Object (`500×375`)

| Rk5 | ID | Label | Attributes | BBox `(x,y,w,h)` | Area | Center | Graph ($G$) | In/Out | Score `OR5` | Đóng góp $(A/C/G)$ | `OR1` | `OR2` | `OR3` | `OR4` |
|---:|---:|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 1 | 212753 | `stadium` | — | `(12,3,487,328)` | 0.8519 | 0.9321 | 0.0513 | 2/0 | **0.4716** | `0.213 / 0.233 / 0.026` | #1 | #1 | #8 | #1 |
| 2 | 212736 | `man` | — | `(110,83,155,201)` | 0.1662 | 0.7996 | 0.1026 | 0/4 | **0.2927** | `0.042 / 0.200 / 0.051` | #6 | #4 | #2 | #4 |
| 3 | 212746 | `boy` | `young,little,small` | `(265,26,216,344)` | 0.3963 | 0.6050 | 0.0769 | 1/3 | **0.2888** | `0.099 / 0.151 / 0.038` | #2 | #13 | #3 | #2 |
| 4 | 212727 | `child` | `child` | `(223,11,276,258)` | 0.3798 | 0.6136 | 0.0513 | 1/2 | **0.2740** | `0.095 / 0.153 / 0.026` | #3 | #12 | #8 | #3 |
| 5 | 212731 | `short` | `white` | `(196,170,80,73)` | 0.0311 | 0.9245 | 0.0256 | 1/0 | **0.2517** | `0.008 / 0.231 / 0.013` | #13 | #2 | #14 | #5 |
| 6 | 212757 | `person` | — | `(122,130,160,110)` | 0.0939 | 0.8462 | 0.0256 | 0/1 | **0.2478** | `0.023 / 0.212 / 0.013` | #8 | #3 | #14 | #6 |
| 7 | 212732 | `pen` | `pen,green` | `(207,86,39,53)` | 0.0110 | 0.7485 | 0.0769 | 2/1 | **0.2283** | `0.003 / 0.187 / 0.038` | #27 | #10 | #3 | #11 |
| 8 | 212739 | `hand` | — | `(205,99,58,45)` | 0.0139 | 0.7827 | 0.0513 | 1/1 | **0.2248** | `0.003 / 0.196 / 0.026` | #26 | #6 | #8 | #9 |
| 9 | 212766 | `personslap` | — | `(149,118,97,58)` | 0.0300 | 0.7878 | 0.0256 | 1/0 | **0.2173** | `0.008 / 0.197 / 0.013` | #17 | #5 | #14 | #7 |
| 10 | 212763 | `personshand` | — | `(142,111,117,50)` | 0.0312 | 0.7714 | 0.0256 | 1/0 | **0.2135** | `0.008 / 0.193 / 0.013` | #12 | #7 | #14 | #8 |
| 11 | 212756 | `score` | — | `(168,99,77,56)` | 0.0230 | 0.7616 | 0.0256 | 1/0 | **0.2090** | `0.006 / 0.190 / 0.013` | #20 | #8 | #14 | #10 |
| 12 | 212750 | `notebook` | — | `(159,116,56,18)` | 0.0054 | 0.7160 | 0.0513 | 1/1 | **0.2060** | `0.001 / 0.179 / 0.026` | #33 | #11 | #8 | #14 |
| 13 | 212749 | `pein` | — | `(220,90,22,43)` | 0.0050 | 0.7493 | 0.0256 | 0/1 | **0.2014** | `0.001 / 0.187 / 0.013` | #35 | #9 | #14 | #12 |
| 14 | 212728 | `tshirt` | `black` | `(221,220,263,154)` | 0.2160 | 0.5200 | 0.0256 | 0/1 | **0.1968** | `0.054 / 0.130 / 0.013` | #4 | #20 | #14 | #13 |
| 15 | 212748 | `chair` | — | `(131,74,35,59)` | 0.0110 | 0.5784 | 0.0769 | 3/0 | **0.1858** | `0.003 / 0.145 / 0.038` | #28 | #16 | #3 | #17 |
| 16 | 212762 | `baseballgame` | — | `(13,4,250,145)` | 0.1933 | 0.4954 | 0.0256 | 1/0 | **0.1850** | `0.048 / 0.124 / 0.013` | #5 | #22 | #14 | #15 |
| 17 | 212733 | `water bottle` | `waterbottle` | `(134,81,27,46)` | 0.0066 | 0.5769 | 0.0769 | 0/3 | **0.1844** | `0.002 / 0.144 / 0.038` | #32 | #17 | #3 | #19 |
| 18 | 212737 | `cupholder` | — | `(117,117,42,23)` | 0.0052 | 0.5949 | 0.0513 | 1/1 | **0.1757** | `0.001 / 0.149 / 0.026` | #34 | #14 | #8 | #16 |
| **19** | **212729** | **`hotdog`** | `hotdog,halfeaten` | `(65,295,75,61)` | **0.0244** | **0.3536** | **0.1282** | **5/1** | **0.1586** | `0.006 / 0.088 / 0.064` | #19 | #35 | **#1** | #34 |
| 20 | 212740 | `spectators` | — | `(24,15,245,46)` | 0.0601 | 0.4181 | 0.0769 | 0/3 | **0.1580** | `0.015 / 0.105 / 0.038` | #10 | #30 | #3 | #28 |
| 21–40 | *20 đối tượng còn lại* | `man` (#21), `game` (#22), `bottledwater` (#23), `seat` (#24), `toes` (#25), `chairs` (#26), `righthand` (#27), `people` (#28), `woman` (#29), `seats` (#30), `shoe` (#31), `drinkholder` (#32), `baseballcap` (#33), `part` (#34), `sunglasses` (#35), `popcorn` (#36), `shirt` (#37), `baseball hat` (#38), `fingers` (#39), `sandlas` (#40) | — | — | 0.0013–0.1128 | 0.1654–0.5809 | 0.0000–0.0513 | — | 0.0568–0.1535 | — | — | — | — | — |

### 2.2 Bảng điểm 31 Relationship trong Content Selection (`primary_object_id = 212753 stadium`)

| Thứ tự | Score | Base | Category | Subject (OR5) | Predicate | Object (OR5) | Quyết định |
|---:|---:|---:|---|---|---|---|---|
| **1** | **9.188** | 5.0 | `action` | `spectators` (#20) | `sitting in` | `stadium` (#1) | **CHỌN (`F_REL_1`)** — nhờ `+2.4` từ `stadium` |
| **2** | **7.825** | 3.0 | `general_spatial` | `boy` (#3) | `at` | `stadium` (#1) | **CHỌN (`F_REL_2`)** — nhờ `+2.4` từ `stadium` |
| **3** | **7.362** | 5.0 | `action` | `man` (#2) | `wear` | `short` (#5) | **CHỌN (`F_REL_3`)** — đồng hạng `base=5.0` với `eating` |
| 4 | 7.188 | 5.0 | `action` | `man` (#2) | `hold` | `notebook` (#12) | Bị loại do `max_relations=3` |
| 5 | 7.088 | 5.0 | `action` | `hand` (#8) | `hold` | `pen` (#7) | Bị loại do `max_relations=3` |
| **6** | **6.938** | 5.0 | `action` | `child` (#4) | **`eating`** | `hotdog` (#19) | **BỊ CẮT** (thua #3 đúng 0.424 điểm) |
| **7** | **6.938** | 5.0 | `action` | `child` (#4) | **`hold`** | `hotdog` (#19) | **BỊ CẮT** |
| 8 | 6.812 | 4.5 | `action_ing` | `man` (#2) | `writing with` | `pen` (#7) | Bị loại do `max_relations=3` |
| 9 | 6.713 | 4.5 | `action_ing` | `man` (#2) | `keeping` | `score` (#11) | Bị loại do `max_relations=3` |
| 10 | 6.500 | 5.0 | `action` | `boy` (#3) | `wear` | `baseball hat` (#38) | Bị loại |
| **11** | **6.475** | 4.5 | `action_ing` | `boy` (#3) | **`chewing`** | `hotdog` (#19) | **BỊ CẮT** |
| 12–31 | 1.613–6.338 | 0.8–5.0 | *các cạnh khác* | — | `wear`, `watching`, `sitting on`, `on`, `in`, `under`, `of` | — | Bị loại |

---

## 3. Lý do từng dữ kiện trên `2410647` được chọn hoặc bị loại

- **Được chọn:**
  - `stadium` (`212753`) được chọn làm `primary_object_id` vì đứng #1 `OR5` và không nằm trong `META_SCENE_LABELS`.
  - `spectators → sitting in → stadium` (`9.188`) và `boy → at → stadium` (`7.825`) được chọn làm `F_REL_1`, `F_REL_2` nhờ hưởng khoản thưởng `+2.4` gắn với `primary_object_id=stadium` và rank #1 của `stadium`.
  - `man → wear → short` (`7.362`) chiếm suất cuối (`F_REL_3`) vì `man` (#2), `short` (#5) có thứ hạng không gian cao (đặc biệt `short` có `center=0.9245`) và `wear` được chấm `base_score=5.0` ngang với `eating`.
  - Thuộc tính `boy`: `young` (`state`), `little` (`size`) được giữ; `small` (`size`) bị loại (`conflict_or_duplicate_group:size`).
  - Thuộc tính `short`: `white` (`color`) được giữ; nhãn dùng `names[0]='short'` nên bị chia số ít thành `"a white short"`.
- **Bị loại:**
  - `child → eating → hotdog` (`6.938`), `child → hold → hotdog` (`6.938`), `boy → chewing → hotdog` (`6.475`) đều hợp lệ về mặt logic nhưng xếp hạng #6, #7, #11 nên bị cắt do `max_relations=3`. Nguyên nhân gián tiếp là `child`/`boy` bị tách thành 2 node (`IoU=0.5642`), `hotdog` ở góc dưới trái (`C=0.3536`, `A=0.0244`) nên tụt xuống #19, và `eating` bị chấm ngang hàng với `wear` / thua cạnh neo vào `stadium`.

---

## 4. Thống kê mức độ phổ biến của các lỗi tương tự trên `dev_500`

Khảo sát định lượng trên **497 ảnh khác rỗng** thuộc `dev_500` (tương ứng tập đối chứng [E0_baseline](../../data/processed/k1/E0_baseline/)):

| Hiện tượng lỗi | Số lượng / 497 | Tỷ lệ | So sánh giữa các biến thể OR / Ghi chú |
|---|---:|---:|---|
| Top-1 `OR5` là nền/bề mặt (`building`, `sky`, `table`, `water`, `ground`, `wall`, `snow`, `grass`, `floor`, `room`...) | **194** | **39,03%** | `OR1`: 226 (45,5%), `OR4`: 210 (42,3%), `OR5`: 194 (39,0%), `OR2`: 130 (26,2%), **`OR3`: 95 (19,1%)** |
| Top-1 `OR5` có diện tích $\ge 40\%$ khung hình (`area >= 0.40`) | **386** | **77,67%** | `OR1`: 428, `OR4`: 418, `OR5`: 386, `OR2`: 235, **`OR3`: 159** |
| `primary_object_id` cuối cùng vẫn là nền/bề mặt | **169** | **34,00%** | `META_SCENE_LABELS` hiện tại không chặn được danh từ nền vật lý |
| Ảnh có hành động động (`eating`, `playing`, `watching`, `walking`, `crossing`...) bị **bỏ sót toàn bộ** | **92 / 213** | **43,19%** | Ví dụ: `1591845` (bỏ `watching kite`), `2413475` (bỏ `playing frisbee`), `2411973` (bỏ `crossing railroad`) |
| Ảnh rơi rớt hành động động trong khi K1 lại chọn `wear`/`on`/`in`/`at`/`has` | **116 / 213** | **54,46%** | `wear` đang cạnh tranh ngang hàng với động từ tương tác |
| Ảnh có cặp box trùng lặp mạnh ($\text{IoU} \ge 0{,}5$) | **434** | **87,32%** | Thực thể người trùng ($\text{IoU} \ge 0{,}5$): **116 / 497 (23,34%)** |
| Danh từ `pluralia-tantum` ở dạng số ít trong K1 (`dev_500`) | **17** lần dùng | — | Trên toàn VG (`reports/full/objects.csv`): `short` (477), `pant` (361), `trouser` (320), `jean` (169), `scissor` (123), `headphone` (61), `goggle` (48), `eyeglass` (26), `sunglass` (22) — **1.607 đối tượng** |
| Thuộc tính trùng lặp tuổi/kích thước (`young + little/small`, `large + big`) | **2** (`2409892`, `2322716`) | — | Lỗi giống `young little boy` trên `2410647` |

---

## 5. Cơ sở khoa học của các giải pháp đề xuất

1. **Object Importance vs Background "Stuff" (`Berg et al., CVPR 2012`; `Spain & Perona, ECCV 2008 / IJCV 2011`; `Caesar et al., COCO-Stuff, CVPR 2018`):**
   - *Berg et al. (2012)* và *Spain & Perona (2011)* chứng minh kích thước và vị trí là yếu tố bố cục quan trọng, nhưng **phân loại ngữ nghĩa (*semantic category*: người, động vật, vật thể đếm được) mới là tín hiệu quyết định tính đáng nhắc đến (*narrative importance*)**.
   - *Caesar et al. (2018)* phân biệt rõ **Things** (đối tượng đếm được có biên hình học xác định: `man`, `boy`, `hotdog`) và **Stuff** (vùng nền vô định hình bao phủ diện tích lớn: `sky`, `grass`, `wall`, `stadium`, `water`). `Stuff` chiếm đa số diện tích khung hình nhưng đóng vai trò **bối cảnh phụ trợ** cho `Things`, không nên chi phối vị trí đối tượng chính.
2. **Mất cân bằng thang đo và Bất biến quy mô đồ thị (`Graph Centrality`):**
   - Trong đồ thị VG cỡ lớn ($n \approx 35$–$40$), $\frac{\text{degree}}{n-1}$ có giá trị rất nhỏ ($p_{50} = 0{,}0185$, $p_{95} = 0{,}1053$) so với $C$ ($p_{50} = 0{,}6031$). Chuẩn hóa bậc theo $\frac{\text{degree}}{\max_j \text{degree}(j)}$ nội bộ từng ảnh (hoặc kết hợp $A$ bão hòa phi tuyến như $\min(A, \tau)$ / $\sqrt{A}$ hay phạt $A > 0{,}5$) giúp tín hiệu cấu trúc không bị lấn át bởi vùng nền khổng lồ.
3. **Predicate Semantic Salience & Frequency Bias (`Zellers et al., Neural Motifs, CVPR 2018`; `Tang et al., Unbiased SGG, CVPR 2020`; `Elliott & Keller, EMNLP 2013`):**
   - *Zellers et al. (2018)* và *Tang et al. (2020)* chỉ ra Visual Genome bị thiên lệch nặng về các vị từ đầu đuôi phổ biến nhưng nghèo thông tin (`on`, `in`, `has`, `wear`).
   - *Elliott & Keller (2013)* (VDR) nhấn mạnh câu mô tả ảnh chất lượng phải ưu tiên các **quan hệ hành động tương tác giữa thực thể chính** thay vì liệt kê vị trí tĩnh hay trang phục rời rạc.
4. **Hợp nhất thực thể chồng lấn trong VG (`Krishna et al., Visual Genome, IJCV 2017`):**
   - *Krishna et al. (2017)* và chuẩn làm sạch VG150 (*Xu et al., 2017*) ghi nhận hiện tượng gán nhiều bounding box chồng lấn cho cùng một thực thể vật lý từ crowdsourcing, làm phân tán quan hệ.
5. **Tránh dư thừa ngữ nghĩa trong Content Selection (`Dale & Reiter, Cognitive Science 1995`; `Yang et al., CVPR 2019`; `Chen et al., CVPR 2020`):**
   - Theo nguyên lý tiết kiệm thông tin của Grice (*Dale & Reiter, 1995*), chỉ giữ thuộc tính tạo phân biệt có ích và loại thuộc tính đồng nghĩa/bao hàm (`young` bao hàm `little` khi đi với danh từ chỉ trẻ em; thuộc tính `child` trên `child` bị loại theo overlap nhãn).

---

## 6. Phương án sửa lỗi tổng quát (Đề xuất cho giai đoạn triển khai tiếp theo)

1. **Giảm thiên lệch nền ở Object Ranking & Content Selection (không hardcode):**
   - **Chuẩn hóa độ đo đồ thị nội bộ ảnh (`relative_degree`):** $G' = \frac{\text{distinct\_neighbors}}{\max(1, \max_{u \in V} \text{distinct\_neighbors}(u))}$ (đưa nút trung tâm của ảnh lên $1{,}0$ thay vì $0{,}128$, giữ $G'=0$ khi đồ thị không cạnh), đồng thời áp dụng hàm bão hòa diện tích cho vật thể quá lớn bao trùm khung hình (hoặc hệ số tách *Things* vs *Stuff / Scene Container*).
   - **Phân loại danh từ Bối cảnh/Nền (`BACKGROUND_STUFF_NOUNS`):** tách biệt vai trò *Scene/Container* (`sky`, `wall`, `floor`, `ground`, `grass`, `street`, `road`, `field`, `water`, `building`, `room`, `stadium`...) khỏi *Foreground Agents/Objects* (`person`, `man`, `boy`, `child`, `dog`, `hotdog`, `car`...). Không cho *Scene/Container* chiếm vị trí `primary_object_id` khi trong đồ thị còn thực thể *Foreground* kết nối quan hệ.
2. **Phân tầng Predicate Semantic Importance (Action-aware Selection):**
   - Chia lại thang điểm vị từ thành các tầng rõ ràng:
     - **Tầng 1 — Tương tác hành động động (6.5–7.0):** `eating`, `chewing`, `holding`/`hold` (với vật thể tương tác ngoài trang phục), `riding`/`ride`, `playing`, `kicking`, `catching`, `throwing`, `pulling`, `pushing`, `feeding`, `talking on`, `watching`, `reading`, `walking on`, `crossing`...
     - **Tầng 2 — Tư thế & mang mặc (`wear`, `sitting on/in`, `standing on/in`, `parked on`) (4.2–4.8):** thấp hơn hành động tương tác để `man wear shorts` hoặc `spectators sitting in stadium` không đẩy mất `child eating hotdog`.
     - **Tầng 3 — Không gian cụ thể (`on top of`, `next to`, `behind`, `under`...) (3.5–4.0).**
     - **Tầng 4 — Không gian chung (`on`, `in`, `at`, `by`) (2.2–2.8)** và **sở hữu/phụ thuộc (`has`, `with`, `of`) (1.0–1.8).**
   - **Giảm thưởng neo `primary_object_id` bất đối xứng:** giảm thưởng khi `primary_id` chỉ là `object` (bị động/nền) từ `+2.4` xuống `+0.8` (chỉ ưu tiên mạnh khi một *Foreground Agent* là `subject`), tránh việc cạnh `at stadium` thắng hành động độc lập `child eating hotdog`.
3. **Gom cụm đồng tham chiếu thực thể chồng lấn (`Entity Box Deduplication / Clustering`):**
   - Trong `content_selection.py` (không làm mất `object_id` gốc ở `ranked_graph`), nhận diện các cặp đối tượng cùng nhóm ngữ nghĩa rộng (ví dụ cùng tập từ người `child`/`boy`/`kid` hoặc `man`/`person`) có $\text{IoU} \ge 0{,}50$ và cùng liên kết tới một đích chung (`hotdog`) hoặc chỉ khác nhãn đại cương, để: (i) gộp tín hiệu mức quan trọng thực thể và (ii) tránh chọn lặp hai mệnh đề về cùng một nhân vật/hành động (`child eating hotdog` + `boy chewing hotdog`).
4. **Mở rộng Content Selection theo tính đa dạng sự kiện (`Diversity-aware Selection`):**
   - Cho phép ngân sách `max_relations` ưu tiên phủ **nhiều chủ thể/sự kiện hành động khác nhau** (hoặc áp dụng phạt suy giảm biên kiểu submodular cho các cạnh lặp cùng bối cảnh/trang phục sau khi đã có 1 quan hệ ngữ cảnh), thay vì cho phép bối cảnh + `wear` chiếm trọn 3 suất đầu.
5. **Chuẩn hóa `pluralia-tantum` & khử dư thừa thuộc tính ngữ nghĩa:**
   - Trong `normalize_graph.py` hoặc `rule_generator.py`: xử lý nhóm danh từ quần áo/dụng cụ luôn ở số nhiều khi chỉ đồ vật (`shorts`, `pants`, `jeans`, `trousers`, `scissors`, `sunglasses`, `goggles`, `eyeglasses`, `headphones`) — ưu tiên `raw_names` có dạng số nhiều hợp lệ (`['short', 'shorts']` → `shorts`) hoặc ánh xạ `short` (khi là đích của `wear` hoặc `synsets=['short.n.01']`) về `shorts`.
   - Trong `content_selection.py`: chặn các cặp thuộc tính bao hàm ngữ nghĩa (`young` + `little`/`small` khi đi với danh từ chỉ trẻ em `boy`/`girl`/`child`/`kid`, `large` + `tall`/`big`).

---

## 7. Thiết kế thực nghiệm kiểm chứng trước khi sửa code

Thực hiện đánh giá có đối chứng trên cùng tập `dev_500` (500 ảnh `val2014`, **không dùng caption tham chiếu khi chọn/sinh**) qua 5 cấu hình lũy tiến:

| Cấu hình | Thay đổi thử nghiệm | Mục tiêu kiểm chứng |
|---|---|---|
| **E0 (Baseline hiện tại)** | `OR5 (α=0.5)` + `content_selection` hiện tại | Mốc đối chứng (`BG Top1=39.0%`, `Missed Dyn=43.2%`) |
| **E1 (+ Scale & Stuff Fix)** | Thay $G$ bằng `relative_degree` + tách *Things* vs *Stuff* khi chọn `primary_object_id` | Đo mức giảm `Background Top-1` và `Primary BG Rate` |
| **E2 (+ Predicate Salience)** | Phân tầng `ACTION_VERBS` động vs tĩnh (`wear`/`sitting`) + giảm thưởng `object == primary_id` | Đo mức tăng `Dynamic Action Recall@3` |
| **E3 (+ Entity IoU Merge & Diversity)** | Gom cụm box trùng ($\text{IoU} \ge 0{,}5$ cùng nhóm) + phạt lặp bối cảnh | Đo mức giảm trùng lặp thực thể và tăng đa dạng sự kiện |
| **E4 (Full Proposed K1)** | E3 + chuẩn hóa `pluralia-tantum` (`shorts`/`pants`/`jeans`) + lọc `young/little` | Kiểm tra toàn diện ngữ pháp, provenance và trường hợp `2410647` |

**Các chỉ số đo lường (tính tự động, không phụ thuộc COCO reference):**
1. **Background Primary Rate (%):** tỷ lệ ảnh có `primary_object_id` thuộc nhóm nền/vùng bao (mục tiêu giảm mạnh từ **34,0%** xuống **< 10%**).
2. **Dynamic Action Recall@K1 (%):** trên 213 ảnh có hành động động trong `dev_500`, tỷ lệ ảnh đưa được ít nhất 1 hành động động vào K1 (mục tiêu tăng từ **56,8%** lên **> 85%**).
3. **Garment Plural & Age/Size Redundancy Error Count:** giảm từ `17` / `2` xuống `0`.
4. **Provenance Integrity & Grammar Error Rate:** giữ nguyên **100% provenance** và **0 lỗi ngữ pháp bề mặt**.
5. **Kiểm tra định tính có mục tiêu:** kiểm tra lại `2410647` cùng 20 ảnh đại diện trong nhóm 92 ảnh từng bị bỏ sót hành động động; chỉ sau khi đóng băng K1 mới tiến hành **Evaluation** đối chiếu với MS COCO.
