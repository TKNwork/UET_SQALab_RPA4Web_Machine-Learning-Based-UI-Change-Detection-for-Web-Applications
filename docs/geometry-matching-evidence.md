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

## Đối chiếu nguồn của phương pháp DOM

Thông tin tác giả, tên đề tài, năm và đơn vị đào tạo của khóa luận Nguyễn Khánh Linh được đối chiếu trên bìa PDF trong hồ sơ nghiên cứu. SHA-256 của bản PDF đã xem là B4909887A2801A6D745047152C71183440B0222AB31D3428AAE844EE3D1E6D11. Mục 3.2.5 và Bảng 3.5 của khóa luận xác nhận phép chấm bounding box với IoU ≥ 0,50, chấm độc lập trên hai phía ảnh rồi cộng dồn trên toàn bộ 1.006 cặp. Báo cáo hiện tại chỉ tham chiếu định tính vì phạm vi dữ liệu, cách biểu diễn vùng và luật chấm khác nhau.
