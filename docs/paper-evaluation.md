# Giao thức đánh giá báo cáo

Bản báo cáo dùng Dataset 1 (ID 000–499) cho kết quả thực nghiệm chính. Các tệp kết quả trong repo vẫn lưu phạm vi của từng lượt đo để có thể đối chiếu với các bản trước.

## Hồ sơ E01

Kết quả Geometry lịch sử với edges8 và union_support là **533/691 vùng (77,13%) trên 296 cặp**, gồm **220/270** ở tập đầu và **313/421** ở tập sau. Kết quả này có phạm vi gộp hai tập và được lưu ở đây để truy vết. Báo cáo dùng riêng số lịch sử của Dataset 1, **220/270 vùng (81,48%) trên 131 cặp**. Các lượt chấm lại theo split dưới đây được lưu để truy vết. Tử số lấy từ hồ sơ tổng hợp lịch sử, còn mẫu số đã đối chiếu với bộ nhãn. [Issue E01](https://github.com/TKNwork/UET_SQALab_RPA4Web_Machine-Learning-Based-UI-Change-Detection-for-Web-Applications/issues/1) · [Nguồn Geometry](https://github.com/TKNwork/UET_SQALab_RPA4Web_Machine-Learning-Based-UI-Change-Detection-for-Web-Applications/blob/1cc3a31ac7838dd93af7c32d069ab9828d2a3fc4/output_dataset1/geometry/README.md) · [Mã phân tích tập sau](https://github.com/TKNwork/UET_SQALab_RPA4Web_Machine-Learning-Based-UI-Change-Detection-for-Web-Applications/blob/1cc3a31ac7838dd93af7c32d069ab9828d2a3fc4/output_dataset1/geometry/scripts/analyze_dataset2_failures.py).

## Phân chia theo website

[dev.txt](../splits/dev.txt) và [test.txt](../splits/test.txt) lưu ID cặp ảnh. [pairs.json](../splits/pairs.json) ghi website, tên mẫu, bộ dữ liệu và số vùng nhãn theo từng tập. Một cặp có thể tham gia nhiều phép đánh giá và chỉ thuộc một split. Content và Visibility giữ cả cặp có 0 vùng mang nhãn tương ứng.

[Script tạo split](../tools/build_paper_website_split.py) xếp website theo SHA-256 của chuỗi seed 20261210 và tên website, rồi chọn 30% số website vào dev. Website được nhóm từ tên miền trong metadata, gộp tên miền phụ và các bí danh trong manifest. Quy tắc tên miền áp dụng cho các hậu tố có trong hai bộ dữ liệu hiện tại. Việc chia tập dựa trên tên website và seed cố định.

| Phạm vi | Cặp dev | Cặp test | Vùng dev | Vùng test |
|---|---:|---:|---:|---:|
| Geometry tập đầu | 34 | 97 | 80 | 190 |
| Geometry tập sau | 60 | 105 | 135 | 286 |
| Content | 118 | 382 | 27 | 95 |
| Visibility | 118 | 382 | 66 | 267 |

Toàn bộ 665 cặp khác nhau gồm 178 cặp thuộc 58 website dev và 487 cặp thuộc 134 website test. Split được cố định sau khi dữ liệu đã được sử dụng trong nghiên cứu. Đối chiếu dự đoán đã lưu trên split này là phân tích hồi cứu. Kết quả Geometry lịch sử 533/691 thiếu tử số theo mẫu nên giữ phạm vi đánh giá gốc. Thử nghiệm mới dùng dev để tinh chỉnh và dùng test để đánh giá cấu hình đã cố định.

## Nguồn ngưỡng trong bản thảo

| Khâu | Giá trị báo cáo | Nguồn chọn |
|---|---|---|
| YOLO26 | Mốc diện tích 1.024 và 9.216 px². Confidence 0,10 / 0,50 / 0,85 | Ngưỡng cấu hình nhận diện. Chưa truy được thử nghiệm dùng để chọn các ngưỡng confidence. [Mã lọc YOLO](<../OCR + Yolo26/yolo/test_yolo_inference.py>) |
| OCR | Confidence 0,80 | Mặc định của lượt batch đã lưu. Chưa có hồ sơ chọn trên dev độc lập. [Luồng batch](<../OCR + Yolo26/run_dataset1_combine_pipeline.py>) |
| WBF | IoU tối thiểu 0,85. Trọng số nguồn YOLO 1,2, OCR và OpenCV 1,0 | Trọng số thuộc cấu hình batch. Bốn giá trị IoU 0,70, 0,80, 0,85 và 0,90 cho cùng F1 trên dev Geometry tập đầu, nên giữ mốc 0,85. [Mã WBF](<../OCR + Yolo26/eval_groundtruth/01_deduplicate.py>) · [Kết quả quét](geometry-ablation-results.json) |
| Gom trùng và quan hệ chứa | IoU 0,70, tương đồng OCR 0,92, tỷ lệ chứa 0,85 | Mặc định của bước chuẩn bị đối sánh sau WBF. [Mã so khớp](../output_dataset1/shared/matching.py) |
| Geometry | Tâm hoặc cạnh dịch quá 8 px, hoặc kích thước đổi tương đối quá 15% | Cấu hình edges8 của mã và đánh giá lịch sử. Hồ sơ chọn ngưỡng theo website chưa truy được. [Luồng Geometry](../output_dataset1/geometry/pipeline.py) |
| Content | Tỷ lệ điểm ảnh đổi tối thiểu 0,025 | Ngưỡng của bằng chứng ảnh trong cấu hình Content. Chưa có hồ sơ chọn trên dev độc lập. [Mã Content](../output_dataset1/content/pipeline.py) |
| Regions | RGB 20, kernel 9 × 5, tương đồng ảnh < 0,65 | RGB 20 là cấu hình thu đề xuất. Kiến trúc và ngưỡng tương đồng được chọn trên 75 cặp phát triển của nghiên cứu Visibility trước đây, dùng cách chia khác manifest hiện tại. [Mô tả Regions](../KLTN_Thay_doi_giao_dien_Web/chapters/04-phuong-phap-de-xuat.tex) |
| Giao thức chấm | IoU ≥ 0,30 hoặc CCR ≥ 0,50 | Ngưỡng chồng lấn với nhãn của phép đo dùng trong hồ sơ đã lưu. [Bộ chấm Visibility](../output_dataset1/evaluate_visibility.py) |

## Bộ chấm thống nhất

Dùng [evaluate.py](../evaluate.py) cho baseline và ablation mới. Cài môi trường theo [requirements/evaluation.txt](../requirements/evaluation.txt). Dự đoán và nhãn là hai JSON, khai báo loại thay đổi và có khóa cặp ảnh dạng chuỗi.

**Dự đoán**

    {"type":"geometry","pairs":{"031":[{"boxes":[[661,268,1220,319]]}]}}

**Nhãn chuẩn**

    {"type":"geometry","pairs":{"031":[{"bbox":[663,269,818,317],"event_id":"move_button"},{"bbox":[1063,269,1218,317],"event_id":"move_button"}]}}

Tọa độ dùng xyxy trên ảnh gốc. Một dự đoán có thể có nhiều hộp thành viên. Bộ chấm lấy hợp hình học của các hộp. Với nhánh dùng hộp bao, đầu vào chứa chính hộp bao. Một cặp có mặt nhưng không có đầu ra cần ghi mảng rỗng. Bộ chấm báo lỗi nếu thiếu cặp trong phạm vi đã chọn hoặc số vùng nhãn không khớp manifest.

Ví dụ chấm một cấu hình đã cố định trên test

    python evaluate.py --type content --split test --predictions predictions.json --labels labels.json --output results/content/test

Khi thử cấu hình, truyền thêm **--tune** cùng **--split dev**. Bộ chấm từ chối chế độ này trên test và all. Chọn **--geometry-cohort geometry_first** cho hồ sơ chỉ có tập đầu. Kết quả gồm **evaluation.json** có liên kết hợp lệ và các cặp được chọn, cùng **per_sample.csv** có số lượng và chỉ số theo từng mẫu.

Độ phủ vùng đếm mọi vùng chuẩn có ít nhất một dự đoán đủ điều kiện. Precision, Recall và F1 dùng ghép một–một, tối đa số liên kết hợp lệ rồi tối đa tổng IoU. Recall cấp sự kiện chỉ xuất khi mọi vùng có ID sự kiện đã chú thích độc lập. Một sự kiện được phủ khi tất cả các vùng của nó được phủ. ID cặp và thứ tự vùng không được dùng để suy ra sự kiện.

[Script chuyển định dạng](../tools/export_paper_evaluation.py) đọc hồ sơ đã lưu của Geometry, Content và Visibility. Với Geometry, script dùng hộp bao cho dự đoán đơn và hợp các hộp bao thành viên cho dự đoán nhóm. Với Content, script dùng hộp bao theo giao thức IoU/CCR chính.

[Đối chiếu trên hồ sơ đã lưu](paper-evaluation-results.json) tái hiện độ phủ 158/270 của lượt kiểm tra Geometry tập đầu, 93/122 của Content và 255/333 của Visibility. Với Visibility, phép ghép một–một tái hiện 243/333. Bộ chấm chưa xác minh được kết quả Geometry lịch sử 533/691 vì thiếu dự đoán theo từng cặp. Kết quả theo split mới dùng để đối chiếu hồi cứu.

    python -m pytest tests/test_paper_evaluate.py

## Kiểm tra trùng website với lượt chọn Visibility gốc

Hai lượt chọn Image V2 và Regions cùng ghi 75 cặp dev. Khi đối chiếu website đã chuẩn hóa với split chung, có 70 trong 382 cặp Visibility test thuộc 9 website từng dùng để chọn cấu hình. [Biên bản](paper-split-audit.json) ghi các website, danh sách 312 cặp còn lại và kết quả của cả ba cấu hình trước và sau khi áp dụng điều kiện này. Script đối chiếu bộ nhãn giữa các cấu hình và xác nhận kết quả chấm lại khớp sổ chấm ở cả 500 cặp trước khi lấy tập con. Biên bản cũng tách thời gian và số dự đoán Content trên 382 cặp test từ nhật ký 500 cặp, không suy ra độ phủ từ số dự đoán.

    python tools/audit_paper_website_split.py --repo . --output results/paper-split-audit.json

## Đối chứng Pixelmatch

Cài hai package đã khóa phiên bản rồi dùng [script đối chứng](../tools/evaluate_pixelmatch_baseline.py). Thư mục đầu vào chỉ định bằng **--frozen** chứa các thư mục geometry, content và visibility do script chuyển định dạng tạo ra. Có thể dùng thư mục làm việc bên ngoài repo cho ảnh mặt nạ.

    npm ci --prefix tools/pixelmatch --ignore-scripts
    python tools/evaluate_pixelmatch_baseline.py --repo . --packages tools/pixelmatch --frozen results/paper-inputs --work results/pixelmatch-masks --output results/pixelmatch-baseline.json

[Kết quả đã lưu](pixelmatch-baseline-results.json) ghi đủ chín tổ hợp gom vùng trên dev, cấu hình cố định và chỉ số test. Kết quả so sánh Geometry dùng tập đầu có dự đoán đã lưu. Bảng riêng của tập sau chỉ có kết quả Pixelmatch và chưa có đối chứng cho phương pháp Geometry. Các nhánh được so sánh trên dữ liệu đã quan sát, theo cùng split và phép chấm. Pixelmatch yêu cầu hai ảnh cùng kích thước và báo lỗi nếu không trùng.

## Khoảng tin cậy của Content và Visibility

Các chỉ số chính dùng IoU 0,30 hoặc CCR 0,50. Độ phủ Content với điều kiện bao chứa bổ sung được ghi riêng. Trên 500 cặp khảo sát và lượt kiểm tra Regions gốc, bootstrap dùng hostname. Trên test chung 382 cặp và tập con Visibility 312 cặp, bootstrap dùng website đã chuẩn hóa theo manifest. Cả hai cách dùng 10.000 lượt lấy mẫu và hạt giống 20261210. Trên tập con 312 cặp, Pixelmatch và Regions cùng phủ 154/210 vùng, còn F1 lần lượt là 10,32% và 20,71%. [Chỉ số và khoảng tin cậy](x11-test-intervals.json).

Chạy sau khi tạo mặt nạ Pixelmatch bằng lệnh đối chứng ở trên. Thay đường dẫn bằng đúng thư mục truyền cho đối số --work.

    python tools/bootstrap_paper_x11.py --repo . --pixelmatch-masks results/pixelmatch-masks --output results/x11-test-intervals.json

## Độ nhạy với IoU và CCR

[CSV độ nhạy](paper-overlap-sensitivity.csv) ghi 25 tổ hợp cho mỗi nhánh trên dev. IoU được tăng từ 0,10 đến 0,50 và CCR từ 0,30 đến 0,70, theo bước 0,10. Dự đoán và phạm vi dữ liệu giữ cố định trong toàn bộ phép đối chiếu. Geometry dùng hồ sơ lượt kiểm tra tập đầu, Content dùng dự đoán OCR đã lưu và Visibility dùng Regions. Trên test, chỉ báo kết quả theo cặp ngưỡng IoU 0,30 và CCR 0,50 đã dùng trong báo cáo.

| Nhánh | Khoảng độ phủ trên dev | Khoảng Precision trên dev | Khoảng Recall trên dev |
|---|---:|---:|---:|
| Geometry tập đầu | 55,00–76,25% | 11,61–15,86% | 51,25–70,00% |
| Content | 74,07–77,78% | 14,50–15,27% | 70,37–74,07% |
| Visibility | 77,27–78,79% | 12,14–12,38% | 75,76–77,27% |

Giữ cặp ngưỡng 0,30/0,50 để đối chiếu với đánh giá trước đây. Lưới này cho biết độ nhạy của phép chấm, còn tác động của ngưỡng phát hiện, WBF và đối sánh văn bản cần thay cấu hình tạo dự đoán.

    python tools/sweep_paper_overlap.py --frozen results/paper-inputs --output results/paper-overlap-sensitivity.csv

## Ghép hộp Geometry

[Giao thức và kết quả X05](geometry-matching-evidence.md) mô tả ba baseline ghép hộp, dữ liệu đầu vào theo biên bản lượt Geometry đã lưu và các nhóm phân tích. Dùng cùng split, bộ chấm và định nghĩa vùng như trong bảng của báo cáo.

## Loại bỏ thành phần và quét ngưỡng Geometry

[Kết quả tổng hợp X08/X03](geometry-ablation-results.json) và [CSV theo cặp](paper-metrics/geometry-ablation.csv) dùng 34 cặp dev và 97 cặp test của tập Geometry đầu. Tất cả ảnh, hộp sau WBF và nhãn được đối chiếu SHA-256. Cấu hình đầy đủ phải tái tạo đúng vùng dự đoán và độ phủ đã lưu trên mỗi cặp. Kết quả chấm theo vùng dùng `evaluate.py`, IoU 0,30 hoặc CCR 0,50, giữ riêng độ phủ và Recall ghép một–một. Số cặp phần tử được thuật toán chấp nhận, cặp thiếu chắc chắn và ứng viên mốc được ghi riêng trong CSV. Đánh giá ghép đúng danh tính phần tử cần nhãn tương ứng ở cấp phần tử.

Thí nghiệm giữ nguyên điểm tương đồng của hai chuỗi trong hàm chi phí khi bỏ khóa mốc OCR và dịch chuyển cục bộ. Cấu hình tắt riêng hai tác động trực tiếp của mốc vẫn dùng các mốc đúng chữ làm đầu vào cho tín hiệu khung chứa. Cấu hình tắt cả mốc lẫn khung chứa dùng chế độ `no_anchor` của Geometry. Khi tắt nhóm vùng, phép gán và vùng đơn giữ nguyên. Kết quả trên 131 cặp (gồm dev và test) được tách khỏi kết quả test và khỏi các số lịch sử 210/270, 220/270.

Lưới ngưỡng chuyển động dùng bốn mức tuyệt đối hoặc bốn tỷ lệ đường chéo ảnh trước, kết hợp bốn mức thay đổi kích thước. Thử ba mức ngưỡng loại cặp OCR xung đột và ba mức ngưỡng chung cho ứng viên mốc gần đúng và gom hộp OCR gần trùng trên dev. Chọn cấu hình theo F1 trên dev, ưu tiên mốc tham chiếu nếu hòa, rồi ưu tiên ít dự đoán hơn. Chấm riêng cấu hình được chọn trên test với cùng ngưỡng IoU/CCR. Các cấu hình đối sánh dùng cùng hộp đầu vào sau WBF.

    python tools/evaluate_geometry_ablation.py --repo . --replay results/geometry/e01-replay-d9ad4ef --output results/geometry/matching-ablation --workers 4

Đối chứng WBF và nguồn hộp chạy YOLO/OpenCV cục bộ với checkpoint cùng SHA-256 và phản hồi OCR lưu sẵn đã được đối chiếu biên nhận ở cả hai ảnh. Lượt này dùng PyTorch 2.12.1 CPU và Ultralytics 8.4.128. Cấu hình đầy đủ tái tạo đúng hộp sau chuẩn hóa trên cả 262 ảnh. Lưới WBF được chấm trên dev, sau đó chỉ chấm ngưỡng chọn và các cấu hình loại bỏ định trước trên test. Hai lệnh dưới đây tạo dữ liệu hộp đối chứng và chạy lại bản tổng hợp đầy đủ. [Hướng dẫn cài PyTorch cục bộ](https://pytorch.org/get-started/locally/).

    python tools/replay_geometry_perception.py --repo . --replay results/geometry/e01-replay-d9ad4ef --output results/geometry/perception-ablation
    python tools/evaluate_geometry_ablation.py --repo . --replay results/geometry/e01-replay-d9ad4ef --perception results/geometry/perception-ablation --output results/geometry/matching-ablation --workers 4

Hai hình quét ngưỡng Geometry trong hồ sơ đối chứng, ngoài kết quả lịch sử của Chương 5, đọc trực tiếp từ bảng IoU/CCR và khóa `dev` trong kết quả ablation. Script ghi mã TikZ để biên dịch cùng LaTeX.

    python tools/build_geometry_sensitivity_figures.py --overlap docs/paper-overlap-sensitivity.csv --ablation docs/geometry-ablation-results.json --output KLTN_Thay_doi_giao_dien_Web/figures

## Kiểm chứng chi phí đối sánh trên Britannica

[Biên bản tính lại](britannica-assignment-audit.json) ghi phiên bản và SHA-256 của nhật ký gán, chi phí từng hạng tại cạnh nút, tổng chi phí và kết quả giải lại khi cấm cạnh đó. Script dựng ma trận từ các hạng chi phí lưu trên từng cặp và kiểm tra chênh lệch bằng một lượt giải độc lập với hàm đối sánh của dự án. Nhật ký đầy đủ nằm trong hồ sơ nghiên cứu cục bộ. Nếu có nhật ký, chạy lệnh sau từ thư mục gốc.

    python tools/audit_britannica_assignment.py --evidence artifacts/motivation-example/evidence.json --output results/britannica-assignment-audit.json

## Biên dịch báo cáo

Trong thư mục báo cáo, chạy XeLaTeX, Biber rồi XeLaTeX hai lần để cập nhật danh mục tài liệu IEEE và tham chiếu. Cần các gói biblatex, biblatex-ieee, csquotes và logreq.

    xelatex -interaction=nonstopmode -halt-on-error main.tex
    biber main
    xelatex -interaction=nonstopmode -halt-on-error main.tex
    xelatex -interaction=nonstopmode -halt-on-error main.tex


## Biểu đồ Precision và Recall

Biểu đồ đối chiếu ở Mục 5.2.1 dùng bốn điểm từ các cấu hình cố định trên test chung gồm 382 cặp. Hình A.1 dùng bốn ngưỡng tương đồng đã lưu cho Regions trên 75 cặp phát triển gốc. Hai hình dùng các tệp kết quả đã lưu và có phạm vi đánh giá riêng.

    python tools/build_paper_precision_recall_figure.py docs/pixelmatch-baseline-results.json KLTN_Thay_doi_giao_dien_Web/figures/content-visibility-pr-points.tex --regions-dev artifacts/visibility_research_v3/ablation_dev.csv KLTN_Thay_doi_giao_dien_Web/figures/regions-pr-dev.tex


## Hình đối chiếu mẫu 043 và chi phí giải gán

Bốn cấu hình dùng cùng cặp ảnh và cùng vùng cắt trên Dataset 1. [Hộp đã trích và SHA-256 nguồn](paper-metrics/visibility-comparison-043.json) lưu các đầu ra từ bộ chấm Baseline, Image V2 và Regions. [Mặt nạ Pixelmatch](paper-metrics/pixelmatch-mask-043.png) được nhóm bằng phần tử cấu trúc 15 × 9 và giữ thành phần liên thông 8 hướng có ít nhất 128 pixel, theo cấu hình đã chốt trong hồ sơ Pixelmatch. Hộp Pixelmatch được chiếu vào cả hai ảnh vì bản đồ sai khác không gán phía.

    python tools/build_visibility_comparison_043.py --repo . --evidence docs/paper-metrics/visibility-comparison-043.json --output KLTN_Thay_doi_giao_dien_Web/figures/visibility-comparison-043.png

[Nhật ký giải gán](geometry-assignment-timing.json) lưu kích thước ma trận và thời gian giải lại theo từng mẫu. Biểu đồ dùng thang log cho các thời gian dương và báo số mẫu bằng 0 riêng. Dữ liệu đo thời gian chưa gắn nhãn đúng sai cho các cặp phần tử.

    python tools/build_geometry_solver_plot.py docs/geometry-assignment-timing.json KLTN_Thay_doi_giao_dien_Web/figures/geometry-solver-cost.tex
