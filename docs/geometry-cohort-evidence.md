# Thống kê nhãn Geometry và chi phí giải gán

Hai tập có 131 và 165 cặp, tương ứng 270 và 421 vùng nhãn Geometry. Đơn vị lần chèn là một mục `metadata.changes` có `geometry` trong `type`. Mỗi cặp trong hai tập có đúng một mục như vậy, tổng cộng 296 lần chèn. So nguyên văn selector của vùng nhãn với selector đích của lần chèn cho 266/270 vùng ở tập đầu và 418/421 ở tập sau. Kết quả đối chiếu selector không bổ sung ID sự kiện vào bộ nhãn. [Thống kê hai tập](geometry-cohort-statistics.json)

Mục 3.1.2 của khóa luận nguồn mô tả sinh hộp từ pixel diff trong phần tử chịu tác động, vẽ hộp lên hai ảnh để kiểm tra trực quan và chỉnh nhãn bất thường. README của bộ dữ liệu mô tả `fallback` cho hộp DOM. Nhãn 031 chứa hai hộp Geometry có cùng selector, tại vị trí trước và sau của nút Britannica. Hồ sơ hiện có chưa ghi người duyệt từng mẫu hay phép đo đồng thuận giữa người chú thích.

Đo từ ảnh và metadata cục bộ, giữ lại các trường hợp mỗi selector tìm được đúng một hộp ở cả hai phía, hộp có kích thước hợp lệ và vị trí cuộn giữ nguyên. Dùng khoảng cách Euclid giữa hai tâm. Tần số theo khoảng, tứ phân vị, loại thẻ và số phần tử thay đổi kích thước chỉ tính trên các trường hợp đủ điều kiện này. [Script thống kê](../tools/report_geometry_cohort_statistics.py)

    python tools/report_geometry_cohort_statistics.py --summary-only --output results/t04/summary.json

Đo thời gian giải gán trên 97 cặp test của Geometry tập đầu từ hộp và ảnh đã lưu. Script kiểm tra SHA-256 đầu vào suy luận và mã đối sánh, khởi động một lượt trước khi đo, rồi ghi thời gian giải đầu tiên và tổng thời gian gọi solver khi cấm từng cạnh. Đồng hồ solver không tính sao chép ma trận. Phép đo suy luận Geometry bắt đầu sau khi giải mã ảnh và nạp hộp. SciPy dùng biến thể Jonker–Volgenant cho phép gán. Kích thước ma trận và số cạnh cần giải lại khớp hoàn toàn giữa hai lượt. [Bộ đo](../tools/measure_geometry_assignment_cost.py) · [Lượt đầu](geometry-assignment-timing.json) · [Lượt lặp](geometry-assignment-timing-repeat.json) · [Tài liệu của SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html)

    python tools/measure_geometry_assignment_cost.py --replay-dir results/geometry/e01-replay-d9ad4ef --output results/t05/timing.json
