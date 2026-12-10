# Chấm cấp sự kiện và tỷ lệ diện tích

Kết quả dùng đầu ra lưu sẵn của 97 cặp Geometry tập đầu và 382 cặp Content thuộc test theo website. Nhãn vùng được đối chiếu với nhãn gốc. Các chỉ số cấp vùng được chấm lại bằng evaluate.py và các tổng về số vùng, dự đoán, cặp ghép và vùng được phủ đều khớp báo cáo trước đó. [Kết quả theo cặp ảnh](paper-event-subset-results.json) · [Báo cáo chấm cấp vùng](paper-evaluation-results.json).

## Xác định sự kiện từ hồ sơ lần chèn

Một sự kiện là một mục trong danh sách changes có loại thay đổi đang chấm. Mỗi vùng nhãn được gắn với mục duy nhất có selector đích trùng nguyên văn. Mọi vùng và mọi lần chèn cùng loại trong cặp ảnh phải có liên kết. Hộp dự phòng vẫn được dùng khi selector kết nối duy nhất tới một lần chèn. Nhiều vùng, kể cả G0 và G1 của Britannica, có thể thuộc cùng mục. Chương trình nối sự kiện trước khi chấm dự đoán và không suy ID từ thứ tự vùng hoặc số cặp ảnh.

Phép chấm cấp sự kiện bao gồm mọi cặp test có vùng nhãn của hai nhánh trong phạm vi đầu ra lưu. Mẫu Content 416 có một lần chèn với loại Content và thiếu vùng nhãn cho lần chèn. Hai dự đoán Content ở mẫu này vẫn được đếm khi tính Precision cấp vùng. Mẫu không tham gia chấm cấp sự kiện.

| Nhánh | Cặp test | Vùng được phủ | Cặp ghép một–một | Dự đoán | Sự kiện được phủ | Tỷ lệ diện tích trung bình |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Geometry tập đầu | 97 | 107/190 | 95 | 1.120 | 55/97 | 1,8793 |
| Content OCR | 382 | 73/95 | 70 | 519 | 59/72 | 1,9099 |

Một sự kiện được tính là phủ khi từng vùng thành viên đủ IoU hoặc CCR với ít nhất một dự đoán. Tỷ lệ diện tích lấy trung bình của tỷ số diện tích vùng dự đoán trên diện tích nhãn cho các liên kết 1–1 đã chọn. Với dự đoán có nhiều hộp, dùng diện tích hợp hình học của các hộp. Tệp kết quả lưu chỉ số nhãn gốc, chỉ số dự đoán và tỷ lệ diện tích cho mỗi liên kết được chọn.

Kết quả lịch sử 533/691 có phạm vi riêng. Phần test của Geometry tập thứ hai cần đầu ra tương đương để mở rộng phép chấm.

Chạy từ thư mục gốc với ảnh, nhãn và bản lưu dự đoán của hai nhánh. Lệnh dưới đây dùng môi trường requirements/evaluation.txt.

    python tools/evaluate_paper_event_subset.py --repo . --geometry results/geometry/e01-replay-d9ad4ef/per_sample --content output_dataset1/content/results/restored_inputs/full_hierarchy_ocr_first500_v1 --output results/paper-event-subset-results.json
