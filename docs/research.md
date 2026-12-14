# Thiết kế nghiên cứu từ KG đến K1

Các phương pháp dưới đây là **giả thuyết đề xuất**. Chưa có kết quả cho thấy một công thức hoặc trọng số tối ưu.

## Bằng chứng và câu hỏi

- [Berg và cộng sự, Understanding and Predicting Importance in Images](https://acberg.com/papers/cvpr12_importance.pdf) xem xét kích thước và vị trí trong nghiên cứu về tầm quan trọng của nội dung ảnh. Đây là cơ sở khảo sát hai biến không gian. Cần kiểm tra riêng trên VG.
- [Chen và cộng sự, Say As You Wish](https://openaccess.thecvf.com/content_CVPR_2020/papers/Chen_Say_As_You_Wish_Fine-Grained_Control_of_Image_Caption_Generation_CVPR_2020_paper.pdf) khai thác vai trò và cấu trúc scene graph để điều khiển nội dung. Giả thuyết của khóa luận là đối tượng kết nối nhiều thực thể có thể hỗ trợ tạo câu giàu thông tin. Bậc cao cũng có thể thuộc về nền hoặc bộ phận được chú giải dày.
- [Image Description using Visual Dependency Representations](https://aclanthology.org/D13-1128/) trình bày các mô hình tạo mô tả theo mẫu từ biểu diễn quan hệ trực quan. Áp dụng ý tưởng tách lựa chọn dữ kiện khỏi diễn đạt, tự thiết kế mẫu từ VG.

Theo [thống kê đã chuẩn hóa](../data/processed/normalized/full/summary.json), 3.225 trong 108.077 graph không có cạnh. Số lượng này khiến việc kiểm tra fallback cần thiết. Trước khi chốt công thức cần đo phân vị, tỷ lệ thiếu, số đối tượng đồng hạng đầu và mức thay đổi top-k khi thêm từng đặc trưng. Phân tích riêng ảnh có một nút, nhiều nút, hộp vượt biên và cạnh tự nối.

## Sáu biến thể đề xuất

Với kích thước VG dương W, H, dùng hộp hợp lệ có tâm (cx, cy), chiều rộng w và chiều cao h. A = wh/(WH). C = 1 − 2 × hypot(cx − W/2, cy − H/2)/hypot(W,H). Hộp nằm trong ảnh cho A, C thuộc [0,1]. Hộp lỗi nhận null và cờ lý do. Không gán hộp thiếu vào giữa ảnh.

G = số láng giềng phân biệt chia cho max(1, số nút − 1). Loại self-loop, không đếm hai lần cùng láng giềng. Giữ in-degree và out-degree riêng để khảo sát. G thuộc [0,1] vì có nhiều nhất n−1 láng giềng khác nút hiện tại.

| Mã | Điểm dự kiến | Mục đích |
|---|---|---|
| OR0 | Đồng điểm, thứ tự object_id | Đối chứng xác định, kiểm tra ảnh hưởng thứ tự |
| OR1 | A | Kích thước |
| OR2 | C | Gần tâm |
| OR3 | G | Liên kết đồ thị |
| OR4 | S = (A+C)/2 | Kết hợp không gian |
| OR5 | αS + (1−α)G | Kiểm tra lợi ích bổ sung của cấu trúc KG |

Khởi đầu α = 0,5 để hai nhóm tín hiệu có cùng tổng trọng số. Đây là lựa chọn thiết kế. Với α thuộc [0,1], tổng lồi cũng nằm trong [0,1] và không giảm khi một thành phần tăng còn thành phần kia cố định. Tính chất này không chứng minh chất lượng chú thích. Quét α trong {0 | 0,25 | 0,5 | 0,75 | 1} để đo độ ổn định của thứ hạng. Hai đầu phải tái tạo OR3 và OR4 khi đủ đặc trưng.

Khi thiếu tín hiệu, bỏ thành phần thiếu rồi chuẩn hóa lại các trọng số còn dương. Nếu không còn thành phần nào thì đánh dấu fallback và xếp sau nhóm có điểm, đồng hạng theo ID. Với ảnh không cạnh, G bằng 0 cho mọi nút. Báo cáo kết quả trên cả tập đầy đủ và tập có đủ tín hiệu để phát hiện ảnh hưởng của fallback. Không chọn trọng số bằng caption tham chiếu. Khóa cấu hình trước khi tạo K1 và giữ nguyên bộ sinh khi so sánh các OR.

## Từ đối tượng đến câu

1. **Content Selection.** Thử chọn đối tượng chính và một cạnh có liên quan. Ưu tiên cạnh có mẫu hợp lệ, kiểm tra đầu mút và loại dữ kiện trùng. Không suy ra hành động từ quan hệ vị trí.
2. **Content Planning.** Đặt chủ thể gốc trước động từ rồi đến bổ ngữ. Nếu đối tượng hạng đầu là đích của cạnh, vẫn giữ vai nghĩa gốc. Chọn thuộc tính không mâu thuẫn để bổ nghĩa. Không tự gộp các đối tượng cùng nhãn.
3. **Template Rule.** Bản thống kê ghi nhận 613.942 cạnh on, 229.054 has, 203.281 in, 123.186 wear và 34.281 hold. Kiểm tra ngữ cảnh thực tế trước khi áp dụng. Mỗi mẫu cần ID, cấu trúc yêu cầu, ràng buộc, độ ưu tiên, quy tắc biến hình, trường hợp loại và ví dụ kiểm thử.
4. **Rule Generator.** Với cạnh wear có chủ thể phù hợp, có thể dùng mẫu `{subject NP} {is/are} wearing {object NP}.` Với on chỉ mô tả vị trí khi phù hợp. Nếu thiếu cạnh, thử mẫu tồn tại từ danh từ và thuộc tính xác thực. Nếu thiếu cả nhãn dùng được, ghi lỗi. Không gọi LLM, không thêm sự kiện ngoài KG.

Đánh giá riêng độ phủ luật, tỷ lệ fallback và lỗi chiều cạnh. Chỉ sau khi đóng băng đầu ra mới dùng COCO để đánh giá câu. Điểm caption phản ánh toàn bộ chuỗi xử lý, không đo trực tiếp độ chính xác thứ hạng từng object.
