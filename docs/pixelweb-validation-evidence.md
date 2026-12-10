# Đối chiếu xác thực YOLO26m trên PixelWeb

Cell thứ 5 của `ylv26 (1).ipynb` ghi kết quả xác thực `pixelweb_ui_v26/weights/best.pt` trên 997 ảnh và 22.032 hộp. Hai bản notebook lưu cục bộ có cùng SHA-256 và cho cùng kết quả khi trích xuất. Chỉ số gốc trong log là Precision 0,891, Recall 0,748, mAP50 0,8 và mAP50–95 0,729. [Trích log xác thực](pixelweb-validation-log.txt) · [Cấu hình và chỉ số](pixelweb-validation.json)

Notebook phân ảnh bằng `random.random()` với tỷ lệ huấn luyện mục tiêu 0,9 trước khi gọi Ultralytics. Seed 0 trong log thuộc bước huấn luyện. Notebook có tên tệp checkpoint ở thư mục chạy Kaggle và số ảnh khi quét thư mục. Hồ sơ hiện có thiếu bản trọng số của đúng lượt PixelWeb và danh sách 997 ID xác thực. Vì vậy, các chỉ số theo kích thước và số hộp chú thích từng nhóm vẫn cần xác minh.

Tệp [checkpoint triển khai](<../OCR + Yolo26/yolo/models/yl26best.pt>) có SHA-256 `401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7`, khớp bản `yolo26m.zip` và cấu hình nhận diện 500 cặp ảnh. Kiểm tra opcode của `best/data.pkl` xác nhận metadata 80 epoch, batch 128 và mAP50–95 0,52456. Các số mAP theo kích thước 0,36126, 0,56831 và 0,68537 cũng nằm trong metadata này. Lượt notebook dùng 50 epoch và batch 32. Bản thảo báo chỉ số từ lượt xác thực được xác định trong nhật ký PixelWeb.

Ngưỡng confidence theo nhóm trong pipeline dùng diện tích hộp trên ảnh gốc. Nhật ký PixelWeb báo chỉ số tổng thể. Mã Ultralytics 8.4.121 xác nhận lịch giảm tuyến tính khi `cos_lr=False` và nhánh loss khoảng cách `L1` của đầu hồi quy trực tiếp. Khâu OCR dùng Cloud Vision API v1 với dò ngôn ngữ tự động. [Mã lịch học](https://github.com/ultralytics/ultralytics/blob/v8.4.121/ultralytics/engine/trainer.py#L226-L232) · [Mã loss](https://github.com/ultralytics/ultralytics/blob/v8.4.121/ultralytics/utils/loss.py#L113-L140) · [Ngôn ngữ OCR Cloud Vision API](https://docs.cloud.google.com/vision/docs/languages)

Trích lại log và cấu hình từ notebook gốc bằng [script](../tools/extract_pixelweb_validation.py).

    python tools/extract_pixelweb_validation.py <notebook.ipynb> --output-dir docs
