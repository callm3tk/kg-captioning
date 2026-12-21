# Semantic Preservation Evaluation 1.1

Đọc cùng [quy ước v1](semantic_preservation_evaluation.md). Phạm vi là fidelity với K1 trên 20 cặp cố định, không đánh giá ảnh hay độ giống COCO. Không dùng điểm số này để chứng minh mô hình tốt hơn.

## Chạy ngoại tuyến

~~~powershell
python -m experiments.evaluation.audit_semantic_preservation --seed 42 --output runs/k2_semantic_eval_repeat_v1_1
python -m unittest discover -s tests -p "test*.py"
~~~

Luôn dùng thư mục mới. Runner xác minh SHA-256 của K1 rút gọn, manifest và kết quả frozen. Cấu hình portable chỉ thay source bằng đường dẫn repo. Config và sha256.json gốc chứa đường dẫn máy nên được giữ tại chỗ và Git bỏ qua. Runner dùng pilot_v1_sha256_portable.json với 18 giá trị SHA-256 giữ nguyên. Quy tắc Git giữ byte gốc của JSON và JSONL frozen, kể cả LF/CRLF khác nhau. metrics.json lưu Git HEAD, trạng thái dirty, SHA-256 của mã evaluation và input, UTC, seed, version và nguồn review. Khi dirty, cần lưu đúng mã có hash tương ứng để tái lập. Các trường timestamp và trạng thái Git có thể khác giữa các lần chạy.

## Kiểm kê evidence

A gồm 209 fact có cấu trúc đã diễn đạt. B gồm 11 fact văn bản được xác nhận riêng. C gồm 0 fact đã chọn nhưng chưa diễn đạt. A và B có 100% agent review, 0% human review. Coverage của C không xác định vì mẫu số 0. Độ phủ theo metadata selected đã được kiểm tra lại với câu K1. C không đóng góp cho điểm. Xem inventory_groups và group_preservation trong metrics.json.

- STRUCTURED_KG đánh dấu liên kết tới provenance có cấu trúc của K1, không xác nhận sự thật trong ảnh. SELECTED_FACT cho fact được chọn trực tiếp. RELATION_ENDPOINT cho đối tượng ở đầu mút cạnh. Dùng khóa loại, ID, predicate và ID đích để gộp trùng. Không tạo thêm đối tượng từ đại từ. Đầu mút có thể đồng thời là entity đã chọn.
- EMBEDDED_LABEL và CAPTION_EXPLICIT chỉ ghi cho phần văn bản được đối chiếu trong inventory_review.json hoặc dấu hiệu số. Giữ nguyên nhãn ghép nếu chưa được thẩm định. Khi cùng thuộc tính đã có trong A, bổ sung evidence trên cùng khóa. Đặt sources rỗng cho thuộc tính chỉ có bằng chứng văn bản, giữ neo subject_id và cụm text_evidence. excluded cho phép ghi danh sách fact ID nhóm C sau khi đọc câu. Không suy coverage chỉ từ trùng từ.
- NUMBER_CUE là dấu hiệu số nhiều theo hình thái và ngữ cảnh K1, không phải số lượng thật. Chín dấu hiệu đã kiểm tra là people, hai lần train tracks ở hai ảnh, beams, sheep are, giraffes, birds, shoes và laces. Không đếm lại triple đã là thuộc tính. Không suy số lượng chính xác từ a/an. Quy tắc tiếng Anh có ngoại lệ cho danh từ khối, số nhiều bất quy tắc, dạng cố định và hòa hợp động từ. Vẫn cần đọc lại nhất là khi nhiều lần nhắc cùng danh từ.
- Tất cả 20 cặp được đọc lại. So sánh 218 khóa cũ với review mới độc lập về tệp. Không có thay đổi nhãn trên khóa cũ. Hai thuộc tính mới được agent xác nhận riêng từ cả hai câu. compare_reviews từ chối thiếu khóa hoặc lệch caption. inventory_changes.jsonl liệt kê thay đổi nội dung, không liệt kê việc thêm metadata đồng loạt.

## Bằng chứng thay đổi

| Ảnh | Điều chỉnh | Nguồn và kết luận agent |
|---|---|---|
| 2390803 | object 1246950 đổi nhãn phân tích thành woman, thêm smiling | F_ENT_1246950 chứa smiling woman. KG có attributes rỗng. K1 và K2 cùng nói smiling woman. PRESERVED cho từng phần. |
| 2340944 | object 3657770 và chủ thể cạnh inside dùng cheese, thêm melted | F_REL_3 có đích 3657769. KG ghi melted cheese với attributes rỗng. K2 contains melted cheese vẫn diễn đạt trạng thái và quan hệ. PRESERVED. |

Không tách train tracks, train depot, teddy bear hoặc living compartment. White của shirt 2876364, brown của giraffe 2417032, black của duck 4224634, small và miniature của train 548540 đã có thuộc tính được chọn. Hai mô tả cuối được giữ theo hai giá trị K1, chưa có căn cứ coi kích thước và loại tàu mô hình đồng nghĩa hoàn toàn. Tan của giraffe có trong KG nhưng không được chọn hay diễn đạt nên không thêm vào C.

Kiểm tra bổ sung ngoài pilot ở ảnh 2410985 từ selection_regression_cases.json và normalized graph. Plant 318014 có potted và green. Stove 318023 có white, gas, present. Teakettle 318020 có silver và shiny. Câu S5 trong báo cáo diễn đạt sáu thuộc tính đầu vào liên quan, không diễn đạt present. Không có bản selected facts của ảnh này trong snapshot 20, nên không quy present là lỗi coverage. Không đưa ảnh vào phép đo.

## Chỉ số

Các tỷ lệ kế thừa dùng định nghĩa v1. P + O + C + A = 198 + 3 + 1 + 18 = 220, trong đó C ở công thức là contradicted và A là ambiguous. Unsupported Fact Rate = Unsupported New Claims / All Reviewed New Claims = 6/12, chỉ xét claim mới. Mẫu số tổng bằng 0 trả null. Macro trung bình các tỷ lệ từng ảnh có mẫu dương. Micro chia tổng tử cho tổng mẫu.

| Chỉ số bổ sung | Công thức micro | Giới hạn |
|---|---|---|
| Unsupported Claim Caption Rate | số câu có ít nhất một UNSUPPORTED / N | Mỗi câu tối đa một lần, phụ thuộc phát hiện claim mới |
| Confirmed Failure Rate | số câu FAIL / N | Xác nhận theo nguồn review hiện tại, chưa được con người kiểm chứng |
| Ambiguous Caption Rate | số câu trạng thái AMBIGUOUS / N | FAIL được ưu tiên nếu đồng thời có fact mơ hồ |
| Review Coverage theo nguồn | số fact K1 có nhãn hợp lệ của nguồn / tổng fact tham chiếu A+B | AMBIGUOUS là đã review. Không tính claim mới hoặc nhóm C. Chỉ runner review đầy đủ mới xuất điểm |
| Known-fact Preservation Rate | P / (P + O + C) | Loại phần chưa rõ có thể làm tỷ lệ cao hơn. Chỉ dùng bổ sung |

Entity Merging Rate đếm hiện tượng gộp các lượt nhắc trên văn bản. Năm ảnh có hiện tượng này. Chưa đủ bằng chứng để xác nhận số vụ đồng nhất sai cá thể vật lý, không báo cáo số đó bằng 0. Các trường hợp chưa rõ giữ AMBIGUOUS ở cấp fact. Vẫn có thể FAIL vì một lỗi khác.

## Review mù

Chỉ gửi human_review.csv cho người chấm. Giữ private_mapping.csv, báo cáo và nhãn agent riêng. code nối nhóm dòng ứng viên với phương pháp và image_id. Hàm blind_review nhận nhiều phương pháp dùng chung tập ảnh và xáo trộn các nhóm bằng seed cố định. Pilot chỉ có một phương pháp nên chỉ hoán vị thứ tự ảnh, không loại bỏ thiên lệch do người chấm biết thiết kế.

Đọc K1 và candidate. Mỗi dòng đánh dấu 1 vào đúng một cột preserved, omitted, contradicted hoặc ambiguous. Ghi unsupported_additions, grammar, fluency ở dòng đầu mỗi code. Hai điểm độc lập từ 1 đến 5, 1 là rất kém, 5 là rất tốt. Ghi lý do hoặc bất đồng về inventory ở notes. Ô trống nghĩa là chưa chấm. Chưa có nhãn human hoặc trình tự động nhập điểm CSV. Trước khi tính chỉ số người chấm cần xác minh và liệt kê đầy đủ cả các claim mới supported và ambiguous theo schema v1.
