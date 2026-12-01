# Sinh và cải thiện chú thích ảnh từ thông tin có cấu trúc bằng mô hình ngôn ngữ lớn

Repository phục vụ Khóa luận tốt nghiệp (Ngành Công nghệ thông tin – Trường Đại học Sư phạm TP.HCM).

- **Sinh viên thực hiện:** Nguyễn Tuấn Khôi (MSSV: 49.01.104.074)
- **Giảng viên hướng dẫn:** ThS. Nguyễn Đỗ Thái Nguyên, ThS. Trần Đức Tâm

---

## 1. Tổng quan đề tài

Đề tài nghiên cứu quy trình kết hợp phương pháp sinh chú thích tiếng Việt từ thông tin có cấu trúc bằng mẫu câu/luật (`template/rule`) với bước cải thiện cách diễn đạt bằng mô hình ngôn ngữ lớn (LLM), nhằm nâng cao tính tự nhiên nhưng vẫn bảo toàn dữ kiện đầu vào và kiểm soát lỗi *hallucination*.

- **Đơn vị thực nghiệm:** Một vùng ảnh (*region*) trích xuất từ tập dữ liệu **Visual Genome**.
- **Đầu vào:** Knowledge Graph (KG) của vùng ảnh dưới dạng JSON thống nhất (gồm thực thể, thuộc tính, quan hệ có nguồn truy vết) và tri thức bổ sung được cấp phép (từ chỉ loại, từ đồng nghĩa).
- **4 kịch bản thực nghiệm đối chiếu:**
  - **K1 (Baseline):** Sinh chú thích tiếng Việt ban đầu bằng bộ mẫu câu và luật (`template/rule`).
  - **K2:** Cải thiện chú thích K1 bằng LLM với *prompt thông thường*.
  - **K3:** Cải thiện chú thích K1 bằng LLM với *prompt có ràng buộc* nhằm bảo toàn dữ kiện đã chọn và hạn chế bổ sung chi tiết thiếu căn cứ.
  - **K4:** K3 kết hợp *mô-đun kiểm tra và xử lý đầu ra* (đối chiếu vai trò chủ thể – đối tượng, phát hiện thông tin bị bỏ sót hoặc suy diễn sai).

---

## 2. Cấu trúc thư mục

```text
vietnamese-kg-captioning/
├── data/
│   └── samples/          # Dữ liệu mẫu JSON (sample_region.json) và ảnh minh họa vùng
├── docs/                 # Tài liệu định nghĩa cấu trúc dữ liệu (data-format.md), khảo sát phần cứng
├── src/
│   ├── rule_generator/   # Mô-đun sinh chú thích bằng template/rule (K1)
│   ├── llm_refiner/      # Mô-đun viết lại câu bằng LLM (K2, K3)
│   └── verifier/         # Mô-đun kiểm tra bảo toàn dữ kiện và hallucination (K4)
├── tests/                # Kiểm thử đơn vị và kiểm tra định dạng dữ liệu
├── .gitignore
└── README.md