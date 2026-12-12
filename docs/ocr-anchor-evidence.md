# Mốc OCR và độ phủ Geometry

## Phạm vi và cách chấm

Lượt kiểm tra chạy Geometry trên 500 cặp đầu có ảnh, đầu ra nhận diện và biên nhận SHA-256. Cấu hình lấy từ biên bản Geometry. Đối với 131 cặp Geometry thuộc tập đầu, script đối chiếu nhãn và xác nhận các vùng dự đoán của cấu hình đầy đủ trùng với bản lưu. Bảng trong báo cáo dùng 97 cặp test theo website. Geometry được chấm với hộp bao của từng cặp, hợp các hộp bao thành viên của nhóm, và ngưỡng IoU 0,30 hoặc CCR 0,50. [Dữ liệu Geometry theo mẫu](ocr-anchor-coverage.json).

Trong 500 cặp, tất cả có ít nhất một mốc đã khóa. Tỷ lệ gán trực tiếp theo mốc là 10.734/16.705 cặp ghép được chấp nhận (64,26%). Chỉ tính 97 cặp Geometry test, tỷ lệ này là 1.949/3.142 (62,03%). Tập Geometry thứ hai thiếu đầu ra nhận diện kiểm chứng được cho cùng phép thử.

Ba trục phân tầng được tính riêng:

- **Mốc cấp cặp ảnh** dựa vào việc có ít nhất một mốc được khóa trong cấu hình đầy đủ.
- **Bằng chứng OCR cấp vùng** dựa vào một hộp đại diện OCR được vùng chú thích chứa ít nhất 80% diện tích ở một trong hai ảnh.
- **Lặp hoặc duy nhất** dựa vào tần suất chuỗi OCR chuẩn hóa dài ít nhất ba ký tự giữa các hộp đại diện trong từng ảnh. Nếu vùng chứa nhiều chuỗi thì chỉ cần một chuỗi lặp để xếp vào nhóm lặp. Nhóm thiếu chuỗi bao gồm vùng trống và vùng chỉ có chữ ngắn.

Với cả hai cấu hình, kết quả test là 107/190. Hai vùng đổi kết quả khi so từng vùng. Cấu hình đầy đủ phủ vùng 0 ở mẫu 028 và bỏ sót vùng 0 ở mẫu 187. Nhóm lặp có độ phủ 12/26 và nhóm duy nhất có 69/108. Nhóm có bằng chứng OCR đạt 88/144 và nhóm thiếu OCR đạt 19/46. Tần suất chuỗi OCR có thể khác tần suất phần tử thật nếu OCR đọc sai hoặc gộp các dòng. Kết quả theo nhóm mô tả dữ liệu quan sát, còn phép loại mốc kiểm tra chênh lệch trên cùng vùng.

## Bảng phân tầng từ hồ sơ đã lưu

| Trục phân tầng | Nhóm | Vùng nhãn | Độ phủ đầy đủ | Độ phủ khi tắt mốc |
| --- | --- | ---: | ---: | ---: |
| Mốc OCR trên cặp ảnh | Có | 190 | 107/190 | 107/190 |
| Mốc OCR trên cặp ảnh | Thiếu | 0 | — | — |
| OCR trong vùng nhãn | Có | 144 | 88/144 | 88/144 |
| OCR trong vùng nhãn | Thiếu | 46 | 19/46 | 19/46 |
| Tần suất chuỗi | Lặp | 26 | 12/26 | 12/26 |
| Tần suất chuỗi | Duy nhất | 108 | 69/108 | 69/108 |
| Tần suất chuỗi | Thiếu chuỗi đủ dài | 56 | 26/56 | 26/56 |

Lượt này có mốc hợp lệ trên 500/500 cặp. Không có vùng thuộc nhóm cặp ảnh thiếu mốc, nên bảng để trống tỷ lệ cho nhóm đó. Độ phủ quan sát thấp hơn ở vùng có chuỗi lặp hoặc thiếu hộp OCR. Tổng độ phủ bằng nhau khi bật và tắt mốc, nên khác biệt giữa các nhóm chưa đủ để quy nguyên nhân cho mốc OCR. Bảng ghi kết quả của lượt kiểm tra hồi cứu đã lưu, với phạm vi riêng so với báo cáo Geometry lịch sử.

## Đối chiếu một số hệ chữ

Quét DOM của các ảnh có vị trí cuộn bằng 0 và lấy văn bản một dòng dài 3–120 ký tự với hộp nằm trọn trong ảnh. Nhóm tiếng Việt yêu cầu website miền .vn và có ký tự đặc trưng trong văn bản. Nhóm CJK yêu cầu có ký tự Hán, Kana hoặc Hangul. Nếu hai hộp DOM có cùng văn bản và IoU từ 0,60, giữ hộp nhỏ hơn. Một đoạn DOM được xem là trùng khi tìm thấy một hộp OCR với IoU từ 0,30 và chuỗi trùng sau chuẩn hóa Unicode NFC, chữ thường và khoảng trắng. Kết quả phản ánh cả sai khác phân đoạn và định vị, ngoài nội dung OCR. [Đối chiếu DOM–OCR theo ảnh](ocr-script-sample-audit.json).

| Nhóm | Đoạn DOM | Trùng sau chuẩn hóa | Có hộp chồng lấn nhưng chuỗi khác | Thiếu hộp chồng lấn đạt ngưỡng |
| --- | ---: | ---: | ---: | ---: |
| Tiếng Việt trên miền .vn | 100 | 24 | 18 | 58 |
| Ký tự CJK | 20 | 0 | 6 | 14 |

Chạy từ thư mục gốc bằng môi trường trong requirements/matching.txt. Dùng bản lưu nhận diện, ảnh và biên nhận của tập đầu.

    python tools/audit_ocr_anchor_coverage.py --repo . --replay results/geometry/e01-replay-d9ad4ef --workers 4 --output results/ocr-anchor-coverage.json
    python tools/audit_ocr_script_samples.py --repo . --output results/ocr-script-sample-audit.json
