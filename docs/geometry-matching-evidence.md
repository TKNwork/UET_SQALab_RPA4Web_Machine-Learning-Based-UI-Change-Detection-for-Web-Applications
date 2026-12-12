# Đối chiếu phương pháp ghép hộp Geometry

Thí nghiệm X05 dùng 131 cặp Geometry tập đầu đã có hồ sơ kiểm tra theo từng mẫu. Mọi ảnh, nhãn và detection WBF được đối chiếu SHA-256 với biên bản lượt kiểm tra. Script kiểm tra mã ghép, phân nhóm và classifier của lượt tham chiếu. Hai đầu vào được chuẩn hóa và chọn đại diện bằng cùng mã với luồng đầy đủ. Sau khi ghép, cả ba đối chứng dùng edges8, hộp bao đơn và hợp các hộp bao thành viên để chấm bằng [evaluate.py](../evaluate.py). Kết quả đối sánh đầy đủ lấy từ lượt đã lưu, với độ phủ được đối chiếu lại ở mọi cặp test.

| Cấu hình | Cách chọn cặp | Khoảng cách được chọn trên dev |
|---|---|---:|
| B1 | Chọn cặp gần nhất trong số hộp chưa ghép; mỗi hộp dùng tối đa một lần | 0,25 |
| B2 | Hungarian ưu tiên số cặp hợp lệ, sau đó tối thiểu tổng khoảng cách chuẩn hóa và 1 − IoU | 0,25 |
| B3 | Ghép SIFT, RANSAC cục bộ, chiếu hộp rồi dùng cùng quy tắc gán với B2 | 0,08 |

Khoảng cách tâm được chia cho đường chéo ảnh. B3 dùng tối đa 1.800 đặc trưng trên mỗi ảnh, kiểm tra tỷ số 0,75 theo hai chiều và giữ các cặp tương hỗ. Mỗi biến đổi tương tự ước lượng từ các điểm trong hộp chuẩn nới 8 px, với ngưỡng sai số chiếu 3 px và ít nhất 4 điểm nội lai chiếm từ 50% trở lên. Hộp chưa có biến đổi hợp lệ được giữ ở trạng thái chưa ghép. Các mức 0,04, 0,08, 0,15 và 0,25 được so trên 34 cặp dev. Chọn theo F1 rồi ưu tiên ít dự đoán hơn và giới hạn nhỏ hơn nếu hòa.

[Tổng hợp](geometry-matching-results.json) ghi các thử nghiệm dev, kết quả cho 97 cặp test và hai nhóm phân tích. [CSV theo mẫu](paper-metrics/geometry-matching-test.csv) ghi số vùng, số hộp, độ phủ và cặp ghép. Cờ phần tử lặp dùng chuỗi OCR giống nhau trên ít nhất hai hộp đại diện trong cùng ảnh. Cờ dịch chuyển lớn chỉ áp dụng khi cùng selector truy được tới đúng một phần tử ở hai phía và đo được tọa độ DOM. Cả hai là tiêu chí chọn nhóm phân tích. Phép đánh giá chưa xác minh được tương ứng từng phần tử và không bao quát tập Geometry thứ hai.

Chạy với đường dẫn tới lượt kiểm tra Geometry đã lưu và tệp thống kê T04

    python tools/evaluate_geometry_matching_baselines.py --repo . --replay results/geometry/e01-replay-d9ad4ef --inventory results/geometry/t04-dataset-inventory/summary.json --output results/geometry/matching-baselines

## Bảng đối chiếu từ đầu ra đã lưu

Bảng dùng 97 cặp test và 190 vùng Geometry của Dataset 1. Đây là lượt đối chiếu bộ ghép trong hồ sơ phát triển. Bản báo cáo dùng riêng kết quả Geometry lịch sử.

| Phương pháp | Vùng được phủ | Precision | F1 |
| --- | ---: | ---: | ---: |
| B1 · Tâm gần nhất | 102/190 | 7,87% | 13,52% |
| B2 · Hungarian, IoU và tâm | 115/190 | 8,37% | 14,53% |
| B3 · SIFT và RANSAC | 97/190 | 9,49% | 15,59% |
| Phương pháp đầy đủ | 107/190 | 8,48% | 14,50% |

| Nhóm kiểm tra | B1 | B2 | B3 | Phương pháp đầy đủ |
| --- | ---: | ---: | ---: | ---: |
| Tâm dịch trên 100 px theo DOM (1 cặp), độ phủ | 2/2 | 2/2 | 2/2 | 0/2 |
| Có chuỗi OCR lặp (46 cặp), độ phủ | 43/88 | 50/88 | 35/88 | 44/88 |

Nhóm dịch lớn có một cặp đo được, nên kết quả chỉ mô tả cặp đó. Trong nhóm chuỗi lặp, B2 phủ nhiều vùng hơn phương pháp đầy đủ. Chuỗi OCR lặp là dấu hiệu dùng để chọn nhóm, còn độ chính xác ghép từng phần tử cần nhãn tương ứng độc lập.

SIFT và RANSAC được dùng làm đối chứng vì chạy với cùng hộp đầu vào mà không đòi hỏi huấn luyện thêm. LoFTR cần một mô hình ghép điểm học được và quy tắc chuyển các cặp điểm thành cặp hộp. Mục 7.3 của báo cáo trình bày sự khác biệt giữa hai cách biểu diễn.

## Đối chiếu nguồn của phương pháp DOM

Thông tin tác giả, tên đề tài, năm và đơn vị đào tạo của khóa luận Nguyễn Khánh Linh được đối chiếu trên bìa PDF trong hồ sơ nghiên cứu. SHA-256 của bản PDF đã xem là B4909887A2801A6D745047152C71183440B0222AB31D3428AAE844EE3D1E6D11. Mục 3.2.5 và Bảng 3.5 của khóa luận xác nhận phép chấm bounding box với IoU ≥ 0,50, chấm độc lập trên hai phía ảnh rồi cộng dồn trên toàn bộ 1.006 cặp. Báo cáo hiện tại chỉ tham chiếu định tính vì phạm vi dữ liệu, cách biểu diễn vùng và luật chấm khác nhau.
