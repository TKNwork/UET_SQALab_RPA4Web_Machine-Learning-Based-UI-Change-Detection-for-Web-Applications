# Độ phủ Content và thời gian xử lý khi tái sử dụng cặp Geometry

## Chấm lại Content trên 500 cặp

[Kết quả theo mẫu](content-reuse-evaluation.json) sử dụng hai ảnh và hai tệp JSON nhận diện được đối chiếu với biên nhận SHA-256 của từng mẫu. Hai chế độ chạy xen kẽ thứ tự gán riêng và tái sử dụng theo tính chẵn lẻ của ID. Bộ chấm lấy hộp bao của từng dự đoán đơn lẻ hoặc nhóm và dùng ngưỡng IoU ≥ 0,30 hoặc CCR ≥ 0,50. Chỉ số trong mảng `covered_gt_indices` là vị trí của vùng trong tệp nhãn gốc, bắt đầu từ 0.

| Tập | Cặp ảnh | Độ phủ gán riêng | Độ phủ tái sử dụng | Dự đoán đơn lẻ | Số nhóm mỗi chế độ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Test theo website | 382 | 73/95 | 73/95 | 498 → 497 | 21 |
| Toàn bộ | 500 | 93/122 | 93/122 | 624 → 623 | 26 |

Danh sách vùng nhãn được phủ của hai chế độ giống nhau ở từng cặp. Mẫu `223_alistapart_com` giảm từ 7 xuống 6 dự đoán đơn lẻ và có 0 vùng Content trong nhãn. Kết quả Geometry trùng khớp trên toàn bộ 500 cặp.

Lượt đo gốc có trung bình 3,806997750 và 2,411237205 giây/cặp trên 500 cặp, tương ứng mức giảm 36,66% khi dùng số chưa làm tròn theo [biên bản phân tập](paper-split-audit.json). Dùng trực tiếp 3,807 và 2,411 trong công thức cho 36,67%. Bảng 382 cặp test dùng 35,86% từ log gốc. Lượt kiểm chứng chạy trên CPU Intel Core Ultra 5 125H với bốn tiến trình, các luồng toán học được giới hạn một luồng mỗi tiến trình. Lượt kiểm chứng ghi 1,354 và 0,854 giây/cặp trên test, tương ứng 36,90%.

    $env:OMP_NUM_THREADS = '1'
    $env:OPENBLAS_NUM_THREADS = '1'
    $env:MKL_NUM_THREADS = '1'
    python tools/evaluate_content_geometry_reuse.py --repo . --workers 4 --output results/content-reuse-evaluation.json

## Tách thời gian theo giai đoạn

[Kết quả ngoại tuyến](offline-recognition-timing.json) chạy trên 97 cặp test của tập Geometry đầu, dùng một tiến trình, một luồng OpenCV và bốn luồng PyTorch. Máy dùng Intel Core Ultra 5 125H (14 lõi, 18 luồng logic), 15,61 GiB RAM khả dụng và Intel Arc tích hợp (driver 32.0.101.8801). Lượt đo nhận diện chạy trên CPU. Tệp kết quả ghi phiên bản thư viện và mã băm trọng số.

Chương trình làm nóng mô hình trước khi đo. Mỗi ảnh chạy YOLO, OpenCV và WBF bằng pipeline gốc. Phản hồi Cloud Vision đã lưu được kiểm mã băm, đưa vào pipeline và xử lý bằng bộ phân tích OCR gốc. Hộp và dữ liệu OCR được so sánh với tệp nhận diện đã lưu sau chuẩn hóa. Lượt đối sánh dùng JSON tái tạo, chọn chế độ tái sử dụng Geometry và ghi nhận thời gian lập ứng viên Visibility trong mục thao tác khác. Lượt đo chỉ dùng pipeline chính và không chạy đối chứng Regions. Tổng ngoại tuyến cộng thời gian nhận diện cục bộ và thời gian đối sánh, loại thời gian kiểm tra bằng chứng và khởi động mô hình. Thời gian OCR chỉ gồm giải nén, đọc JSON và trích đoạn chữ. Lượt đo chưa có độ trễ gọi OCR trực tiếp hay số đo VLM trên cùng cặp.

Chạy từ thư mục gốc với Python, PyTorch CPU, Ultralytics và OpenCV. Đầu vào gồm biên bản Geometry và tài sản lưu theo biên nhận. Các trường phụ thuộc và bước tạo dữ liệu được ghi trong [hướng dẫn thực nghiệm](paper-evaluation.md#loại-bỏ-thành-phần-và-quét-ngưỡng-geometry).

    $env:OMP_NUM_THREADS = '4'
    $env:OPENBLAS_NUM_THREADS = '1'
    $env:MKL_NUM_THREADS = '4'
    $env:YOLO_AUTOINSTALL = 'false'
    python tools/measure_offline_recognition_pipeline.py --repo . --replay-dir results/geometry/e01-replay-d9ad4ef --output results/offline-recognition-timing.json
    python tools/build_offline_timing_figure.py --timing results/offline-recognition-timing.json --output KLTN_Thay_doi_giao_dien_Web/figures
