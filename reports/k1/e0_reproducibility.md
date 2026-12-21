# Tái lập E0 trên dev_500

**500/500 kết quả khớp** với artifact gốc, gồm 497 caption và 3 graph rỗng. Cột thứ ba bên dưới là cả văn bản lịch sử lẫn văn bản do preset E0 sinh lại. Cột cuối ghi kết quả ở commit `8146a66` trước khi bổ sung preset.

## 13 ảnh từng lệch caption

| VG image_id | Sai lệch đầu tiên ảnh hưởng caption | E0 lịch sử và sau sửa | Chạy lại trước sửa |
| --- | --- | --- | --- |
| 2413475 | Ghép fragment 1 với 3 | A shirtless human man is standing on a grassy field. The man holding a red frisbee is standing on green manicured grass. | A shirtless human man holding a red frisbee is standing on a grassy field. The man is standing on green manicured grass. |
| 2401857 | Ghép fragment 1 với 3 | A male man doll is wearing an open gray tie. The doll wearing blue jeans wears a striped green shirt. | A male man doll is wearing an open gray tie and blue jeans. The doll wears a striped green shirt. |
| 2389348 | Ghép fragment 1 với 3 | A tan needing painting building is behind an orange in chinese sign. Green in background trees are behind the sign on a tall white pole. | A tan needing painting building is behind an orange in chinese sign on a tall white pole. Green in background trees are behind the sign. |
| 2385874 | Ghép fragment 1 với 3 | A clear white wall is behind a looking small cat. The wall is behind a small black tv. The cat is near a brown haired person. | A clear white wall is behind a looking small cat near a brown haired person. The wall is behind a small black tv. |
| 2382553 | Thuộc tính của 538551 · wearing → ∅ | Holding little girls push a black phone. A wearing she is wearing a black shirt and holding the phone. | Holding little girls push a black phone. A she is wearing a black shirt and holding the phone. |
| 2377209 | Ghép fragment 1 với 3 | A driver is inside a white bus. A man is inside the bus near a curb. | A driver is inside a white bus near a curb. A man is inside the bus. |
| 2366422 | Ghép fragment 1 với 3 | A black dog is running on green lush grass. The dog carrying an orange frisbee is playing in a park. | A black dog carrying an orange frisbee is running on green lush grass. The dog is playing in a park. |
| 2359125 | Ghép fragment 1 với 3 | A cutting woman is in a kitchen. Blue tiles are in the kitchen. The woman is holding a knife. | A cutting woman holding a knife is in a kitchen. Blue tiles are in the kitchen. |
| 2357688 | Thuộc tính của 809748 · riding, shooting curl → shooting curl, floating | A riding shooting curl surfer is in calm green water. Green rolling waves are in the water. The surfer is riding the waves. | A shooting curl floating surfer is in calm green water. Green rolling waves are in the water. The surfer is riding the waves. |
| 2353585 | Thuộc tính của 1962666 · wearing → ∅ | A wearing woman is wearing a pink dress. A wake is in dark murky water. A motor is pushing a ferry. | A woman is wearing a pink dress. A wake is in dark murky water. A motor is pushing a ferry. |
| 2343970 | Thuộc tính của 3915971 · wearing, light skinned → light skinned | A wearing light skinned man is wearing glasses and a black cap. The man is wearing a hat. | A light skinned man is wearing glasses and a black cap. The man is wearing a hat. |
| 2334989 | Ghép fragment 1 với 3 | A skiing man is standing in snow. A girl is wearing a green jacket. The man is holding a ski stick. | A skiing man holding a ski stick is standing in snow. A girl is wearing a green jacket. |
| 2333735 | Ghép fragment 1 với 3 | A man is watching a monitor. People are wearing blue sanitary scrubs. The man is wearing a headset. | A man wearing a headset is watching a monitor. People are wearing blue sanitary scrubs. |

## Đối chứng

SHA-256 của `data/processed/k1/E0_baseline/k1_captions.jsonl` trước và sau thử nghiệm là `52F4848AFCD6570542C8E21C62CCA56B2CAB1959F6AB5EF9586F98490172E2AA`. Đây là hash của file lịch sử. Các lần chạy mới có thời gian xử lý và trường chẩn đoán riêng.

Với cùng 500 ID, graph đầu vào, thứ tự OR5, điểm, primary ID, thứ tự quan hệ, điểm quan hệ và nguồn quan hệ đều khớp. Cả 13 trường hợp giữ nguyên lựa chọn quan hệ. Không thấy dấu hiệu đổi dataset, tie-breaking hoặc grammar/lexical fix bật sai. Mô tả thư viện của `TR_2REL_OBJ_LOC_EXT` hiện mở rộng cho `with`, nhưng các trường hợp ghép theo rule này ở đây dùng `on` hoặc `near`.

1. **Chọn thuộc tính, 4 ảnh.** Hàm `select_attributes` bổ sung dạng phân từ của wear, ride, hold vào tập từ bị chặn ngay cả khi grammar fix tắt. Ba trường hợp mất wearing, một trường hợp mất riding và floating được chọn thay. E0 chỉ chặn theo từ gốc của predicate và giữ các bộ lọc thông thường.
2. **Ghép câu, 9 ảnh.** Fragment đầu vào giống hệt. Khi fragment 1 không ghép được với 2, vòng tìm kiếm trong `aggregate_content` đưa 3 lên trước 2. Rule ghép nhận F_REL_1 và F_REL_3 trên cả chín ảnh. E0 chỉ thử ghép các fragment kề nhau theo thứ tự ban đầu.

Cả hai hành vi đã có trong commit `51b2162`. Không tìm thấy mã nguồn E0 nguyên thủy trong lịch sử Git đã kiểm tra. Kết luận dựa trên đối chứng hành vi trên dev_500, chưa xác định được commit đầu tiên đưa từng thay đổi vào.

### Thử nghiệm từng yếu tố

Dùng cùng ranked graphs OR5, baseline selection, tối đa ba quan hệ, không dedup, grammar fix, lexical fix hay refinement. Thay đổi độc lập `expand_predicate_stems` khi gọi `select_content` và `reorder_fragments` khi gọi `aggregate_content`. So sánh trường caption theo image_id.

| Mở rộng dạng động từ | Đổi thứ tự fragment | Khớp / 500 | Lệch |
| --- | --- | ---: | ---: |
| Có | Có | 487 | 13 |
| Có | Không | 496 | 4 |
| Không | Có | 491 | 9 |
| Không | Không | 500 | 0 |

Hai lần chạy E0 từ normalized graphs với PYTHONHASHSEED 17 và 91 cho kết quả giống nhau trên ba file JSONL sau khi bỏ processing_time. Các rule áp dụng, fragment, fact ID, nguồn dữ kiện gốc và caption khớp lịch sử. Schema mới có thêm thông tin như alias, feature, candidate trace và score breakdown. Nội dung chẩn đoán dropped_duplicates khác trên 137 ảnh và primary_object_reason khác trên 86 ảnh. Các khác biệt này không thay đổi primary ID, facts hay văn bản.

## Ảnh hưởng đến kết quả

| E0 | Lịch sử | Trước sửa | Preset E0 |
| --- | ---: | ---: | ---: |
| Caption hợp lệ | 497 | 497 | 497 |
| Số từ trung bình | 19,074 | 19,044 | 19,074 |
| Fact được bao phủ / đã chọn | 2328/2328 | 2326/2326 | 2328/2328 |
| Dynamic action selection | 158/237 | 158/237 | 158/237 |
| Background primary | 186/497 | 186/497 | 186/497 |

Các metric E0 khác do evaluate_k1_ablation tính khớp sau sửa khi bỏ thời gian. Tóm tắt semantic audit của E0 cũng khớp. E1–E4, K1_final, S0–S5, S5_agg_only và val_S0/val_S5 giữ nguyên cả ba JSONL so với lần chạy trước thay đổi sau khi bỏ thời gian. So với artifact cũ hơn, E1–E4 và K1_final có thêm trường chẩn đoán trong selected_facts. Các metric E1–E4 không đổi. Kết luận so sánh trong [báo cáo ablation](ablation_e0_e4_report.md) được giữ nguyên.

## Lệnh kiểm chứng

Chạy từ thư mục gốc sau khi cài package và chuẩn bị dữ liệu. Chọn thư mục output mới. Test đối chiếu toàn tập cần artifact lịch sử độc lập.

```powershell
python scripts/run_k1.py --method OR5 --selection-mode baseline --no-dedup --no-grammar-fix --full --image-ids data/manifests/dev_vg_ids.json --output runs/or5_control
python scripts/run_k1.py --preset-config E0 --full --image-ids data/manifests/dev_vg_ids.json --output runs/e0_reproduction
python -m unittest discover -s tests -p "test_e0_reproduction.py"
```
