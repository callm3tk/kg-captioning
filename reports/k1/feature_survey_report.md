# Báo cáo Khảo sát Đặc trưng và Thiết kế Object Ranking (OR0–OR5)

Báo cáo này tổng hợp kết quả khảo sát định lượng trên toàn bộ **108.077** đồ thị Visual Genome chuẩn hóa (`data/processed/normalized/full/graphs.jsonl`) và đối chiếu với tập có thể đánh giá (**50.918** đồ thị khớp cặp VG–COCO theo `vg_image_id`, tuyệt đối không đọc caption tham chiếu).

## 1. Thống kê tổng quan và các trường hợp biên

Dữ liệu nguồn: [survey.json](survey.json) và [ranking_survey.json](ranking_survey.json).

| Chỉ số | Toàn bộ VG (108.077) | Tập có thể đánh giá (50.918) | Ghi chú xử lý biên |
|---|---:|---:|---|
| Ảnh có đồ thị rỗng (0 object) | 883 (0,82%) | 422 (0,83%) | Trả về `ranking=[]`; Content Selection ghi nhận `error_reason="empty_graph"` |
| Ảnh khác rỗng | 107.194 | 50.496 | Đủ điều kiện xếp hạng |
| Ảnh chỉ có 1 nút | 156 (0,14%) | 74 (0,15%) | `graph_score = 0.0` (mẫu số `max(1, n-1) = 1`), gắn cờ `isolated` |
| Ảnh không có cạnh (gồm cả rỗng) | 3.225 (2,98%) | — | 2.342 ảnh khác rỗng không có cạnh (VG), 1.115 ảnh (evaluable) |
| Tổng đối tượng | 3.802.374 | — | Trung bình 35,18 đối tượng/ảnh |
| Đối tượng cô lập (`degree=0`) | 1.153.279 (30,33%) | — | Không loại bỏ; giữ trong `ranking[]` với `graph_score=0.0` |
| Cạnh tự nối (`self-loop`) | 324 | — | Loại khi tính `distinct_neighbors`, `in_degree`, `out_degree` |
| Hộp hợp lệ | 3.802.355 (99,9995%) | — | Không có `missing_box` hay `degenerate` sau chuẩn hóa |
| Hộp vượt biên (`outside`) | 19 (trên 13 ảnh) | 3 ảnh | Nhận `area=null, center=null`, gắn cờ `outside` và tái chuẩn hóa/fallback |

## 2. Cơ sở khoa học, phân bố, tương quan và chuẩn hóa đặc trưng

### 2.1 Cơ sở khoa học
- **Relative Area ($A = \frac{wh}{WH}$) & Center Proximity ($C = 1 - \frac{2 \cdot \text{hypot}(cx - W/2, cy - H/2)}{\text{hypot}(W, H)}$):** Theo Berg và cộng sự (*Understanding and Predicting Importance in Images*, CVPR 2012), kích thước và vị trí gần tâm là hai tín hiệu thị giác nền tảng phản ánh mức độ nổi bật của đối tượng trong bố cục ảnh.
- **Degree Centrality ($G = \frac{\text{distinct\_neighbors}}{\max(1, n - 1)}$):** Theo hướng tiếp cận dựa trên cấu trúc scene graph (Chen và cộng sự, *Say As You Wish*, CVPR 2020), đối tượng tham gia nhiều quan hệ phân biệt có khả năng đóng vai trò neo ngữ nghĩa giúp câu mô tả giàu thông tin. Khảo sát tách `in_degree` và `out_degree` nhằm phân biệt thực thể chủ động và thực thể nền.
- **Predicate Diversity ($\frac{\text{distinct\_predicates}}{\max(1, \text{in\_degree} + \text{out\_degree})}$):** Đo mức độ đa dạng loại quan hệ của một nút để tránh trường hợp một thực thể lặp lại cùng một quan hệ đơn điệu.

### 2.2 Phân bố định lượng trên toàn bộ VG (`object_stats`)

| Đặc trưng | $n$ | Mean | $p_0$ | $p_{25}$ | $p_{50}$ | $p_{75}$ | $p_{95}$ | $p_{99}$ | $p_{100}$ | Số giá trị 0 / 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `area` | 3.802.355 | 0,1091 | $2{,}08\times10^{-6}$ | 0,0074 | 0,0297 | 0,1173 | 0,5249 | 0,9325 | 1,0 | 0 / 82 |
| `center` | 3.802.355 | 0,5991 | 0,0060 | 0,4465 | 0,6031 | 0,7578 | 0,9273 | 0,9887 | 1,0 | 0 / 1.182 |
| `graph_score` | 3.802.374 | 0,0311 | 0,0 | 0,0 | 0,0185 | 0,0333 | 0,1053 | 0,2857 | 1,0 | 1.153.279 / 1.322 |
| `predicate_diversity` | 3.802.374 | 0,6594 | 0,0 | 0,0 | 1,0 | 1,0 | 1,0 | 1,0 | 1,0 | 1.153.279 / 2.363.600 |

**Nhận xét phân bố và giá trị bất thường:**
1. **`area` lệch phải mạnh:** Một nửa đối tượng chiếm dưới 3% diện tích ảnh ($p_{50}=0{,}0297$), trong khi 5% đối tượng lớn nhất ($p_{95}=0{,}5249$, tối đa $1{,}0$) chủ yếu là nền lớn (`sky`, `building`, `wall`, `table`, `ground`).
2. **`center` phân bố gần đối xứng quanh 0,60:** Giá trị nhỏ nhất là 0,0060; có 1.182 hộp có tâm trùng tâm ảnh ($1{,}0$).
3. **`graph_score` tập trung thấp do cỡ đồ thị lớn:** Trung bình mỗi ảnh có ~35 nút nên hầu hết nút chỉ nối 1–3 láng giềng ($p_{75}=0{,}0333$), ngoại trừ nút trung tâm hoặc đồ thị rất nhỏ ($n=2$ cho $1{,}0$). 30,33% đối tượng là nút cô lập (`0.0`).
4. **`predicate_diversity` bão hòa ở 1,0:** **62,16%** toàn bộ đối tượng (2.363.600 / 3.802.374) đạt đúng `1.0` (mọi nút có bậc 1 hoặc có các nhãn quan hệ khác nhau đều bằng 1,0), dẫn đến **tỷ lệ đồng hạng đầu lên tới 99,72%** (106.892 / 107.194 ảnh). Do khả năng phân biệt kém khi xếp hạng, `predicate_diversity` chỉ được giữ làm trường chẩn đoán trong `features`, không đưa vào công thức tính điểm chính OR5.
5. **19 hộp vượt biên (`outside`):** Tỷ lệ rất nhỏ ($0{,}0005\%$), không tự cắt hộp mà gán `null` kèm cờ `outside` để bảo toàn tính trung thực dữ liệu.

### 2.3 Tương quan giữa các đặc trưng (Pearson trên 3.802.355 đối tượng đủ hộp)

| Cặp đặc trưng | Hệ số Pearson $r$ | Diễn giải |
|---|---:|---|
| `area / center` | +0,4119 | Tương quan dương trung bình: hộp lớn khó nằm sát góc ảnh mà không vượt biên |
| `area / graph_score` | +0,1913 | Tương quan dương yếu |
| `center / graph_score` | +0,1055 | Tương quan rất yếu: tín hiệu không gian và cấu trúc đồ thị bổ sung thông tin cho nhau |
| `graph_score / predicate_diversity` | +0,1943 | Tương quan dương yếu |
| `area / predicate_diversity` | -0,0215 | Gần như độc lập |
| `center / predicate_diversity` | +0,0188 | Gần như độc lập |

### 2.4 Phương pháp chuẩn hóa đặc trưng
Cả ba đặc trưng đầu vào `(area, center, graph_score)` đều được chuẩn hóa tự nhiên về đoạn bị chặn $[0, 1]$ theo kích thước ảnh VG $(W, H)$ và số nút $n$ của từng đồ thị. Lựa chọn chuẩn hóa theo miền giá trị tự nhiên $[0, 1]$ (thay vì min-max nội bộ từng ảnh) giúp: (i) giữ nguyên thứ tự bất biến trên đồ thị nhỏ (khi $n=1$ hoặc mọi nút đồng giá trị không gây chia 0), (ii) cho phép tái tính trực tiếp điểm từ `contributions` mà không cần lưu cận min/max từng ảnh, và (iii) dễ kiểm chứng tính hội tụ ở hai đầu $\alpha \in \{0, 1\}$. Khi thiếu hộp (`outside`/`missing_box`/`degenerate`), trọng số của các thành phần hợp lệ còn lại được tái chuẩn hóa theo tổng các trọng số dương khả dụng; nếu không còn thành phần nào, đối tượng nhận cờ `fallback` và xếp sau nhóm có điểm, đồng hạng tăng dần theo `object_id`.

## 3. Thiết kế OR0–OR5 và khảo sát độ ổn định

Công thức tổng quát (trọng số cấu hình được trong [kg_ranking.py](../../src/kg_captioning/graph/kg_ranking.py)):
- **OR0:** $w = (0, 0, 0)$ — đồng điểm `0.0`, sắp theo `object_id` (đối chứng xác định).
- **OR1:** $w = (1, 0, 0) \Rightarrow A$ (kích thước).
- **OR2:** $w = (0, 1, 0) \Rightarrow C$ (gần tâm).
- **OR3:** $w = (0, 0, 1) \Rightarrow G$ (liên kết đồ thị).
- **OR4:** $w = (0{,}5, 0{,}5, 0) \Rightarrow S = \frac{A + C}{2}$ (kết hợp không gian).
- **OR5:** $w = \left(\frac{\alpha}{2}, \frac{\alpha}{2}, 1 - \alpha\right)$ hay tùy biến $(w_{\text{area}}, w_{\text{center}}, w_{\text{graph}})$ chuẩn hóa tổng bằng 1.

**Lý giải trọng số khởi đầu ($\alpha = 0{,}5 \Rightarrow w = (0{,}25, 0{,}25, 0{,}5)$):** Thiết lập $\alpha = 0{,}5$ cân bằng hai nhóm tín hiệu không gian $S$ và cấu trúc đồ thị $G$ trước khi đánh giá trên caption, tránh suy đoán chủ quan hoặc tinh chỉnh theo caption tham chiếu. **Trọng số này là cấu hình khởi đầu hợp lý về mặt thiết kế, chưa tuyên bố tối ưu** khi chưa có thực nghiệm đánh giá cuối cùng.

### Kết quả so sánh OR0–OR5 và quét $\alpha \in \{0, 0{,}25, 0{,}5, 0{,}75, 1\}$

| Biến thể / $\alpha$ | Tỷ lệ đồng hạng Top-1 (VG) | Đồng thuận Top-1 vs OR5(0,5) (VG) | Jaccard Top-3 vs OR5(0,5) (VG) | Đồng thuận Top-1 (Evaluable) | Số ảnh fallback / renormalized (VG) |
|---|---:|---:|---:|---:|---|
| OR0 | 99,85% | 0,1231 | 0,1607 | 0,1271 | 0 / 0 |
| OR1 ($A$) | 0,55% | 0,6458 | 0,6327 | 0,6462 | 13 / 0 |
| OR2 ($C$) | 0,97% | 0,4121 | 0,4111 | 0,4149 | 13 / 0 |
| OR3 ($G$, $\alpha=0$) | 26,77% | 0,3823 | 0,3186 | 0,3831 | 0 / 0 |
| OR4 ($S$, $\alpha=1$) | 0,22% | 0,7052 | 0,7600 | 0,7036 | 13 / 0 |
| OR5 ($\alpha=0{,}25$) | — | 0,7635 | 0,7790 | 0,7620 | — |
| **OR5 ($\alpha=0{,}50$)** | **0,065%** | **1,0000** | **1,0000** | **1,0000** | **0 / 13** |
| OR5 ($\alpha=0{,}75$) | — | 0,8357 | 0,8576 | 0,8338 | — |

**Phát hiện chính:**
1. Dùng riêng `OR3` ($G$) giảm được thực thể nền nhưng làm **26,77%** ảnh bị đồng hạng ở Top-1.
2. Dùng riêng `OR1` ($A$) hoặc `OR4` ($S$) ưu tiên mạnh các đối tượng nền lớn (`sky`: 6.341 ở OR1, 5.324 ở OR4).
3. Kết hợp `OR5` ($\alpha=0{,}5$) đưa `man` lên vị trí #1 (5.500 ảnh), giảm `sky` xuống 4.125 (-34,9% so với OR1), tăng các thực thể hành động (`woman` 2.364, `train` 2.165, `bus` 1.579), đồng thời triệt tiêu đồng hạng Top-1 xuống còn **0,065%** và loại bỏ hoàn toàn trường hợp `fallback` trên VG (13 ảnh lỗi hộp được tái chuẩn hóa bằng `graph_score`).
4. Kết quả trên toàn bộ 108.077 ảnh và tập evaluable 50.918 ảnh nhất quán gần như tuyệt đối, chứng tỏ không có sai lệch phân bố giữa hai tập.
