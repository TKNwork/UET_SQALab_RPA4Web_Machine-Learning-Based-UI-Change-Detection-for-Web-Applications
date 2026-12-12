# Truy vết số liệu trong Tóm tắt và Kết luận

| Số công bố | Vị trí | Nguồn và phạm vi |
| --- | --- | --- |
| 500 cặp ảnh | Tóm tắt, Chương 5 và Bảng 5.1 | Dataset 1, ID 000–499. [Manifest phân tập](../splits/pairs.json). |
| 220/270 (81,48%) trên 131 cặp | Tóm tắt, Mục 5.2.1 và Kết luận | Độ phủ Geometry lịch sử. [Hồ sơ E01](paper-evaluation.md#hồ-sơ-e01) dẫn nguồn tử số. [Thống kê nhãn](paper-evidence-summary.json) xác nhận mẫu số và số cặp. |
| 73/95 (76,84%) trên 382 cặp | Tóm tắt, Bảng 5.4–5.5 và Kết luận | Content trên tập test theo website. [Kết quả Content](x11-test-intervals.json). |
| Recall 70,48%, Precision 12,14%, F1 20,71% trên 312 cặp | Tóm tắt, Bảng 5.3 và Kết luận | Regions ghép 148 vùng trên 210 vùng nhãn và 1.219 dự đoán. [Chỉ số Regions trên common_test](x11-test-intervals.json). |
| 3,816 và 2,447 giây/cặp trên 382 cặp | Mục 5.2.2 và Kết luận | Thời gian sau nhận diện, trung bình trong lượt đo gốc. [Biên bản phân tập và thời gian](paper-split-audit.json). |
| Hai chế độ Content cùng phủ 73/95 vùng | Mục 5.2.2 và Kết luận | Chấm đầu ra hai chế độ trên tập test. [Kết quả theo mẫu](content-reuse-evaluation.json). |
| 154/210 vùng, F1 20,71% và 10,32% | Mục 5.2.1, Bảng A.6 và Kết luận | Regions và Pixelmatch trên 312 cặp Visibility. [Chỉ số hai cấu hình trên common_test](x11-test-intervals.json). |
| F1 Content của đối sánh OCR cao hơn Pixelmatch | Bảng 5.4 và Kết luận | 22,80% so với 4,80% trên cùng 382 cặp. [Kết quả đối chiếu](pixelmatch-baseline-results.json). |

Chạy từ thư mục gốc để đối chiếu các số thập phân, tỷ lệ và quy mô mẫu trong Tóm tắt và Kết luận với hồ sơ đã lưu:

    python tools/check_numbers.py

Phép kiểm tra Geometry đối chiếu số tổng hợp trong hồ sơ E01 vì chưa có dự đoán lịch sử theo từng cặp. Phạm vi của phép kiểm tra tự động là Tóm tắt và Kết luận.
