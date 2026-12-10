# Thay đổi đồng thời hình học và nội dung

Tệp kết quả tách hai phép thử. Cả hai chạy mã so sánh đã lưu trong Git với hai chế độ Content gán riêng và tái sử dụng Geometry. [Dữ liệu theo cặp](mixed-change-results.json).

## Sáu cặp có nhận diện lưu sẵn

Chọn toàn bộ cặp trong 500 cặp đầu có cả hai loại Geometry và Content trong hồ sơ thay đổi. Các ca 187, 418, 437, 451 và 492 thuộc test theo website, còn 489 thuộc dev. Mẫu 187 là ca duy nhất ghi một sự kiện mang cả hai loại. Năm ca còn lại có hai sự kiện riêng trên cùng cặp ảnh.

Mỗi cặp dùng ảnh và JSON nhận diện đã kiểm mã băm bằng biên nhận. Bộ chấm tập hợp hộp bao của Geometry đơn lẻ và hợp hộp thành viên của nhóm Geometry. Content dùng hộp bao của dự đoán đơn lẻ hoặc nhóm. Ngưỡng công nhận vùng là IoU ≥ 0,30 hoặc CCR ≥ 0,50 theo bộ chấm chung. Hai chế độ cùng phủ 8/9 vùng Geometry và 3/14 vùng Content trên sáu cặp. Chỉ tính năm cặp test, kết quả là 7/8 và 2/13. Mẫu 187 có kết quả là 1/2 và 0/2.

## Phép thử sau nhận diện trên dữ liệu tổng hợp

Script dựng từng cặp ảnh với cùng nút và bốn mức dịch ngang 16, 64, 144 và 260 px. Nhãn ban đầu là “Subscribe Now”. Ba nhãn thay thế có tỷ số tương đồng lần lượt 0,786 (“Subscribe Today”), 0,296 (“Support Center”) và 0,500 (“Buy Now”). Mỗi tổ hợp chạy với và không có dòng chữ thứ hai giữ nguyên trong nút, tổng cộng 24 cặp. Bộ sinh cung cấp ảnh, hộp và nội dung chữ cho bước chuẩn hóa và đối sánh. Không dùng chung ID phần tử giữa hai ảnh. Phép thử dùng hộp và chữ đã biết để tách sai số ở bước đối sánh khỏi sai số của YOLO, OCR, OpenCV và WBF.

| Bố cục | Số cặp | Nút Geometry | Nhãn Content | Cả hai | Một cặp nhãn sinh bản ghi hai loại |
| --- | ---: | ---: | ---: | ---: | ---: |
| Không có chữ giữ nguyên trong nút | 12 | 12 | 9 | 9 | 5 |
| Có chữ giữ nguyên trong nút | 12 | 12 | 12 | 12 | 5 |
| Tổng | 24 | 24 | 21 | 21 | 10 |

Hai chế độ cho cùng kết quả trên các chỉ số trong bảng. Ba mẫu Content bỏ sót đều dịch 260 px và không có dòng chữ giữ nguyên trong nút. Cả 24 nhãn đổi chữ đều không được khóa làm mốc OCR. Hai nhóm kiểm soát giữ nguyên chữ hoặc giữ nguyên vị trí nút. Với 8 ca giữ nguyên chữ, Geometry định vị đủ các nút và Content không báo đổi chữ trên nhãn mục tiêu. Với 6 ca giữ nguyên vị trí nút, Content định vị đủ nhãn và Geometry không báo dịch chuyển ở hộp nút. Hộp OCR có thể đổi kích thước khi chữ thay đổi.

Chạy từ thư mục gốc bằng môi trường trong requirements/matching.txt. Cần có ảnh, biên nhận và JSON nhận diện lưu của sáu cặp thật. Script tạo các ảnh tổng hợp và tệp hộp trong thư mục tạm.

    python tools/evaluate_mixed_changes.py --repo . --output results/mixed-change-results.json
