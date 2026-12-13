# Truy vết số liệu trong Tóm tắt và Kết luận

| Số công bố | Vị trí | Nguồn và phạm vi |
| --- | --- | --- |
| 500 cặp ảnh | Tóm tắt, Chương 5 và Bảng 5.1 | Dataset 1, ID 000–499. [Manifest phân tập](../splits/pairs.json). |
| 220/270 (81,48%) trên 131 cặp | Tóm tắt, Mục 5.2.1 và Kết luận | Độ phủ Geometry lịch sử. [Hồ sơ E01](paper-evaluation.md#hồ-sơ-e01) dẫn nguồn tử số. [Thống kê nhãn](paper-evidence-summary.json) xác nhận mẫu số và số cặp. |
| 73/95 (76,84%) trên 382 cặp | Tóm tắt, Bảng 5.5–5.6 và Kết luận | Content trên tập test theo website. [Kết quả Content](x11-test-intervals.json). |
| Recall 70,48%, Precision 12,14%, F1 20,71% trên 312 cặp | Tóm tắt, Bảng 5.4 và Kết luận | Regions ghép 148 vùng trên 210 vùng nhãn và 1.219 dự đoán. [Chỉ số Regions trên common_test](x11-test-intervals.json). |
| 3,816 và 2,447 giây/cặp trên 382 cặp | Mục 5.2.2, Bảng 5.7 và Kết luận | Thời gian sau nhận diện, trung bình trong lượt đo gốc. [Biên bản phân tập và thời gian](paper-split-audit.json). |
| Hai chế độ Content cùng phủ 73/95 vùng | Mục 5.2.2, Bảng 5.7 và Kết luận | Chấm đầu ra hai chế độ trên tập test. [Kết quả theo mẫu](content-reuse-evaluation.json). |
| 154/210 vùng, F1 20,71% và 10,32% | Mục 5.2.1, Bảng 5.4, Bảng A.6 và Kết luận | Regions và Pixelmatch trên 312 cặp Visibility. [Chỉ số hai cấu hình trên common_test](x11-test-intervals.json). |
| F1 Content của đối sánh OCR và Pixelmatch | Tóm tắt, Bảng 5.5 và Kết luận | 22,80% so với 4,80% trên cùng 382 cặp. [Kết quả đối chiếu](pixelmatch-baseline-results.json). |

Chạy từ thư mục gốc để đối chiếu các số thập phân, tỷ lệ và quy mô mẫu trong Tóm tắt và Kết luận với hồ sơ đã lưu:

    python tools/check_numbers.py

Phép kiểm tra Geometry đối chiếu số tổng hợp trong hồ sơ E01 vì chưa có dự đoán lịch sử theo từng cặp. Bộ kiểm tra còn so từng hàng trong các bảng kết quả chính, quét phần trăm và phân số trong các chương, và báo lỗi nếu xuất hiện giá trị ngoài nguồn đối chiếu. Tùy chọn --inventory in danh sách các số đã quét.


## Đối chiếu các số từng có nhiều phiên bản

| Nhóm số | Cách dùng trong báo cáo | Hồ sơ gốc |
| --- | --- | --- |
| 72,9% và 72,88% | Bảng B.1 trình bày mAP của lần đánh giá có nhật ký, 72,9%. Giá trị 72,88% nằm trong metadata checkpoint chưa đối chiếu được với lượt có nhật ký. | [Nhật ký PixelWeb](pixelweb-validation-log.txt), [bằng chứng checkpoint](pixelweb-validation-evidence.md). |
| 533/691 và 77,13% | Tổng hai tập lưu ở E01. Bảng 5.2 chỉ dùng 220/270 của Dataset 1. | [Hồ sơ lịch sử](paper-evaluation.md#hồ-sơ-e01). |
| 76,23%, 72,97% và 11,99% | 76,23% là độ phủ Content 93/122 toàn Dataset 1. Hai số Visibility thuộc khảo sát gốc 500 cặp. | [Khảo sát và khoảng tin cậy](x11-test-intervals.json), khóa results. |
| 266/270 và 21/131 | Số vùng khớp selector và số cặp đo được dịch tâm qua DOM. | [Thống kê theo mẫu](geometry-cohort-statistics.json). |
| 3,807 và 2,411; 36,66% và 36,67% | Mức giảm 36,66% dùng thời gian gốc. Tính từ số đã làm tròn cho 36,67%. | [Nhật ký thời gian](paper-split-audit.json), khóa content_timing. |
| 1,99% và 2,19% | Chi phí giải lại trong hai lượt đo khác nhau trên cùng tập con. | [Lượt chính](geometry-assignment-timing.json), [lượt lặp](geometry-assignment-timing-repeat.json). |
| 49 và 48 hộp; 2,6497 và 0,7706 | Số hộp lần lượt sau WBF và sau chọn đại diện. Hai giá trị Δ thuộc hai cấu hình trên mẫu 031. | [Dấu vết nhận diện và đối sánh](chapter4-pipeline-evidence.md), [kiểm tra ma trận gán](britannica-assignment-audit.json). |
| 15/29, 14/29 và các số ở Bảng 6.1 | Lấy số theo loại nhánh, đơn vị, kết quả và dấu hiệu trong CSV. | [CSV chẩn đoán](paper-f01-cases.csv). |
| 24/24, 21/24 và các nhóm đối chứng | Phép thử sau nhận diện trên cặp tổng hợp trong Phụ lục B.2. | [Kết quả theo cặp](mixed-change-results.json). |
| Bảng B.3 (ablation Geometry) | Phân tích thành phần hồi cứu trên 97 cặp kiểm tra `geometry_first`. | [Kết quả ablation](geometry-ablation-results.json). |

Tham số của phép chấm và thuật toán thuộc các bảng Phụ lục A. Mức tin cậy 95%, hai phân vị bootstrap, giới hạn trục hình và ví dụ 1/2 ở Chương 3 là thiết lập hoặc số minh họa.

Hình 2.2 giữ bản đồ sai khác từ hình gốc ở commit d9ad4ef. Mặt nạ Pixelmatch lưu của đợt đối chiếu mới có 13.054 điểm khác biệt, đều nằm trong hai vùng chú thích. Hồ sơ này chưa xác nhận số 13.753 và 97,44% của hình cũ, nên các số cũ đã được rút khỏi phần diễn giải. Con số mới chỉ dùng để đối chiếu nguồn.


Ở Bảng 6.2 và Bảng 6.3, tỷ lệ cho từng dấu hiệu dùng mẫu số riêng của chín nhóm trong [CSV đã gán nhãn](paper-f01-cause-labels.csv) (259 ca, tối thiểu 20 ca đúng, 20 ca bỏ sót và 20 ca báo nhầm cho mỗi nhánh Geometry, Content và Visibility). Không dùng các tỷ lệ này để suy rộng về lượt Geometry lịch sử hoặc toàn bộ hộp dự đoán không được ghép.
