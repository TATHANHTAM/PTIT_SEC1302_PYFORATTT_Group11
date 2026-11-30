# PHÂN CÔNG CÔNG VIỆC NHÓM 11

**Đề tài:** Topic 05 — Malware Family and Category Classification from Memory Artifacts (CIC-MalMem-2022).

**Kế hoạch:** 4 tuần triển khai và 1 tuần nộp báo cáo, trình bày, bảo vệ đồ án lớn.

Tài liệu ghi nhận kế hoạch phân công và sản phẩm cần bàn giao. Tiến độ thực tế được xác nhận bằng source code, kết quả kiểm thử, kết quả thực nghiệm và lịch sử đóng góp trên repository.

## 1. Thành viên và trách nhiệm chính

| Thành viên | Vai trò | Phần việc phụ trách |
|---|---|---|
| **Tạ Thanh Tâm** | Nhóm trưởng, phát triển mô hình | Điều phối tiến độ, huấn luyện mô hình, tổng hợp lựa chọn mô hình và hồ sơ bàn giao. |
| **Lê Văn Tạo** | Đánh giá mô hình | Kiểm tra chỉ số, đánh giá trên test, phân tích Coverage–Accuracy và tổng hợp kết quả thực nghiệm. |
| **Lê Nguyên Bảo** | Chia tập và tiền xử lý | Tạo master split, chuẩn bị features/nhãn, xây dựng preprocessing và kiểm tra rò rỉ dữ liệu. |
| **Phạm Phương Huy** | Audit dữ liệu | Đối chiếu nguồn dữ liệu, thống kê chất lượng dữ liệu, phân phối nhãn và nguy cơ shortcut learning. |
| **Nguyễn Hồng Anh** | Ứng dụng web | Xây dựng Streamlit, kiểm tra đầu vào, tích hợp pipeline và hiển thị dự đoán, xác suất, Uncertain, Top-3 đặc trưng. |

## 2. Kế hoạch theo tuần

| Tuần | Giai đoạn / Mục tiêu | Sản phẩm bàn giao | Tạ Thanh Tâm — Leader | Lê Văn Tạo | Lê Nguyên Bảo | Phạm Phương Huy | Nguyễn Hồng Anh |
|---|---|---|---|---|---|---|---|
| **1** | Audit dữ liệu. Đối chiếu các CSV giảng viên cung cấp với nguồn GitHub. | Code audit, bảng so sánh hai nguồn, thống kê cột, nhãn, dữ liệu thiếu và mẫu trùng. | Chốt dữ liệu dùng cho từng mục đích. | Kiểm tra phân bố nhãn của hai task. | Rà soát cột định danh và cột có thể tiết lộ nhãn. | **Phụ trách audit**, thống kê và trình bày khác biệt giữa hai nguồn. | Rà soát định dạng CSV đầu vào cho web. |
| **2** | Chia tập và tiền xử lý. Tạo master split dùng chung cho hai task. | Module preprocessing, train/validation/test, danh sách đặc trưng và kết quả kiểm thử. | Duyệt cách chia tập và kiểm tra notebook đọc được dữ liệu. | Kiểm tra tập test đủ lớp và các tập không chồng lấn. | **Phụ trách split và preprocessing**, kiểm tra pipeline chỉ fit trên train. | Đối chiếu dữ liệu sau xử lý với báo cáo audit. | Thống nhất tên và thứ tự cột đầu vào với người phụ trách preprocessing. |
| **3** | Phát triển mô hình. Huấn luyện Random Forest và LightGBM cho cả hai task. | Bốn notebook, pipeline ứng viên đã fit và bảng kết quả validation. | **Phụ trách phát triển mô hình**, huấn luyện và lưu kết quả validation. | Rà soát Macro-F1 và các chỉ số theo lớp. | Xác nhận bốn notebook dùng cùng master split và cấu hình tiền xử lý. | Kiểm tra danh sách đặc trưng đầu vào. | Kiểm tra khả năng nạp pipeline và lấy xác suất từng lớp. |
| **4** | Đánh giá và tích hợp web. Chốt model và tau trên validation, chạy test cuối và kiểm tra demo. | Kết quả test hai task, confusion matrices, Precision/Recall/F1 từng lớp, Coverage–Accuracy, feature importance, model đã lưu và Streamlit chạy được. | Duyệt model và tau trước khi chạy test, điều phối bàn giao pipeline cho web. | **Phụ trách đánh giá**, chạy test và tổng hợp kết quả cho báo cáo. | Xác minh đúng test split và chuẩn bị mẫu CSV demo đúng cấu trúc cột. | Hỗ trợ giải thích các đặc trưng bộ nhớ nổi bật. | **Phụ trách web**, hoàn thiện upload CSV, dự đoán, biểu đồ xác suất, Uncertain và Top-3 đặc trưng. |
| **5** | Nộp báo cáo và bảo vệ đồ án lớn. Trình bày kết quả, demo trực tiếp và trả lời câu hỏi cá nhân. | Báo cáo kỹ thuật, repository có README và lịch sử commit, model đã huấn luyện, dữ liệu test và GUI tương tác. | Tổng hợp hồ sơ nộp, dẫn dắt phần trình bày và giải thích lựa chọn mô hình. | Trình bày kết quả test, cách chọn tau và ảnh hưởng đến Coverage–Accuracy. | Trình bày cách chia tập, pipeline tiền xử lý và bằng chứng kiểm tra rò rỉ dữ liệu. | Trình bày hai nguồn dữ liệu và giải thích đặc trưng liên quan đến dự đoán Trojan. | Demo mẫu giảng viên nhập, giải thích xác suất, Top-3 và trình diễn mẫu trả Uncertain. |

## 3. Nội dung chi tiết theo thành viên

### 3.1. Tạ Thanh Tâm — Nhóm trưởng và phát triển mô hình

**Công việc thực hiện**

- Theo dõi tiến độ, thống nhất đầu vào và đầu ra giữa các thành viên, tổ chức kiểm tra chéo trước khi tích hợp.
- Phối hợp với Phạm Phương Huy chốt dữ liệu thực nghiệm và với Lê Nguyên Bảo chốt master split, schema, cách gọi preprocessing.
- Triển khai bốn notebook cho Binary Random Forest, Binary LightGBM, Multiclass Random Forest và Multiclass LightGBM.
- Huấn luyện pipeline trên train, ghi cấu hình và lưu kết quả validation theo từng task và thuật toán.
- Phối hợp với Lê Văn Tạo so sánh mô hình và ghi nhận quyết định lựa chọn model, tau dựa trên validation trước khi đánh giá test.
- Bàn giao pipeline đã fit và thông tin cần thiết cho Nguyễn Hồng Anh tích hợp vào web.
- Tổng hợp README, phần kiến trúc, phân công và hồ sơ nộp của nhóm.

**Sản phẩm và bằng chứng**

- Bốn notebook có phần giải thích, code và output thực nghiệm.
- Pipeline đã fit, cấu hình huấn luyện, schema và thứ tự lớp tương ứng.
- Bảng so sánh validation và lý do chọn model cho từng task.
- Hồ sơ nộp có đầy đủ các thành phần đã thống nhất.

**Nội dung bảo vệ**

Giải thích Random Forest và LightGBM, cách xây dựng Pipeline, tham số sử dụng, sự khác nhau giữa hai task và căn cứ lựa chọn mô hình.

### 3.2. Lê Văn Tạo — Đánh giá mô hình

**Công việc thực hiện**

- Rà soát cách tính các chỉ số và xác nhận dữ liệu, nhãn, thứ tự lớp được dùng khi đánh giá.
- Tổng hợp Precision, Recall, F1 từng lớp và Macro-F1 trên validation cho bốn thực nghiệm.
- Phân tích Coverage–Accuracy khi thay đổi tau, phối hợp chốt ngưỡng theo validation và ghi rõ lý do lựa chọn.
- Đánh giá trên test sau khi nhóm chốt model, cấu hình và tau.
- Xuất confusion matrices, bảng chỉ số theo lớp, Coverage–Accuracy và feature importance rankings.
- Đối chiếu các giá trị ghi trong báo cáo với output thực tế, phân tích những lớp dễ nhầm và giới hạn của kết quả.
- Phối hợp kiểm tra xác suất và quyết định Uncertain trên ứng dụng theo đúng cấu hình đã bàn giao.

**Sản phẩm và bằng chứng**

- Các bảng đánh giá ghi rõ task, model và tập validation/test.
- Confusion matrices, bảng Precision/Recall/F1, Macro-F1, Coverage–Accuracy và xếp hạng đặc trưng.
- Phần kết quả thực nghiệm, nhận xét và hạn chế trong báo cáo kỹ thuật.

**Nội dung bảo vệ**

Giải thích ý nghĩa từng chỉ số, cách tính Macro-F1, quy tắc chọn tau, mẫu số của accuracy trên các mẫu được nhận và sự đánh đổi giữa coverage với sai số.

### 3.3. Lê Nguyên Bảo — Chia tập và tiền xử lý

**Công việc thực hiện**

- Đọc kết quả audit để xác định features, nhãn và các cột định danh cần loại khỏi đầu vào mô hình.
- Tạo nhãn binary Benign/Malicious và nhãn multiclass Benign/Ransomware/Spyware/Trojan, ghi rõ mapping với tên nhãn trong CSV nguồn.
- Tạo và lưu master split dùng chung cho cả bốn notebook, kèm thông tin để tái lập và kiểm tra tính toàn vẹn.
- Kiểm tra mẫu trùng hoặc liên quan giữa các tập theo quy tắc nhóm đã chọn và bảo đảm dữ liệu khớp với nhãn.
- Xây dựng preprocessor chưa fit gồm xử lý thiếu, phát hiện outlier và scaling bằng Scikit-learn.
- Kiểm tra các thống kê preprocessing được học từ train và được tái sử dụng khi transform validation/test.
- Kiểm tra bốn notebook đọc cùng split và cùng cấu hình preprocessing ban đầu.
- Bàn giao schema và chuẩn bị CSV demo có thể đối chiếu với nhãn gốc cho người phụ trách web.

**Sản phẩm và bằng chứng**

- Module preprocessing, master split, metadata và các tập dữ liệu đã xuất.
- Danh sách tên và thứ tự features, mapping nhãn, phân bố lớp theo split.
- Kết quả kiểm tra split, xử lý missing/outlier/scaling và khả năng nạp lại pipeline.

**Nội dung bảo vệ**

Giải thích lý do chia train/validation/test, cách tránh leakage, fit/transform, cách phát hiện outlier và cách duy trì cùng schema khi huấn luyện và dự đoán.

### 3.4. Phạm Phương Huy — Audit dữ liệu

**Công việc thực hiện**

- Thống kê riêng các file Output do giảng viên cung cấp và CSV tải từ GitHub, ghi rõ nguồn và mục đích sử dụng.
- Kiểm tra số dòng, số cột, kiểu dữ liệu, dữ liệu thiếu, giá trị vô cực, cột hằng và mẫu trùng.
- Kiểm tra phân phối các đặc trưng và cân bằng lớp cho hai task khi nguồn có đủ nhãn.
- Rà soát identifier và nguy cơ shortcut learning, trao đổi với người phụ trách preprocessing về cách loại bỏ hoặc giữ lại thông tin.
- Ghi nhận chênh lệch giữa dữ liệu thực tế và mô tả trong đề, đối chiếu định danh và đặc trưng giữa hai nguồn bằng phương pháp được ghi rõ.
- Đối chiếu dữ liệu sau preprocessing với kết quả audit ban đầu.
- Chuẩn bị giải thích ý nghĩa các nhóm đặc trưng bộ nhớ và liên hệ với kết quả mô hình, đặc biệt các đặc trưng liên quan đến Trojan.

**Sản phẩm và bằng chứng**

- Code audit, bảng so sánh nguồn và các bảng thống kê được tính từ CSV thực tế.
- Báo cáo về chất lượng dữ liệu, phân bố nhãn, trùng lặp và giới hạn nguồn dữ liệu.
- Nội dung phần dữ liệu và audit trong báo cáo kỹ thuật.

**Nội dung bảo vệ**

Giải thích nguồn dữ liệu, khác biệt giữa các bộ CSV, các quyết định audit và ý nghĩa các nhóm như malfind, handles, ldrmodules trong phạm vi đã phân tích.

### 3.5. Nguyễn Hồng Anh — Ứng dụng web

**Công việc thực hiện**

- Thống nhất cấu trúc CSV đầu vào và danh sách đặc trưng với Lê Nguyên Bảo.
- Xây dựng Streamlit cho phép upload memory feature vectors và chọn task tương ứng.
- Kiểm tra tên cột, kiểu dữ liệu và giá trị đầu vào, cung cấp thông báo hướng dẫn khi dữ liệu chưa hợp lệ.
- Nạp đúng pipeline đã fit, schema, thứ tự lớp và tau được bàn giao.
- Hiển thị nhãn dự đoán, điểm xác suất các lớp và trạng thái Uncertain theo quy tắc xác suất lớn nhất nhỏ hơn tau.
- Tích hợp giải thích Top-3 đặc trưng đóng góp cho từng mẫu bằng phương pháp đã thống nhất với nhóm.
- Phối hợp với Lê Văn Tạo đối chiếu kết quả trên giao diện với kết quả pipeline.
- Chuẩn bị hướng dẫn chạy, kịch bản demo mẫu giảng viên nhập và mẫu kích hoạt Uncertain.

**Sản phẩm và bằng chứng**

- Code ứng dụng, danh sách thư viện và hướng dẫn chạy local.
- GUI upload và dự đoán cho hai task, biểu đồ xác suất, Uncertain và Top-3 đặc trưng.
- Kết quả kiểm tra đầu vào hợp lệ, đầu vào lỗi và sự nhất quán với pipeline.

**Nội dung bảo vệ**

Giải thích luồng CSV → kiểm tra schema → pipeline → xác suất → áp dụng tau → giải thích và hiển thị. Demo trực tiếp và xử lý các tình huống đầu vào theo yêu cầu giảng viên.

## 4. Bàn giao giữa các phần

| Bên bàn giao | Bên tiếp nhận | Nội dung cần bàn giao |
|---|---|---|
| Phạm Phương Huy | Lê Nguyên Bảo | Dữ liệu đã audit, mô tả nhãn, identifier, thống kê chất lượng và nguy cơ leakage. |
| Lê Nguyên Bảo | Tạ Thanh Tâm, Lê Văn Tạo | Master split, features/nhãn, metadata, preprocessor chưa fit và kết quả kiểm thử. |
| Tạ Thanh Tâm | Lê Văn Tạo | Pipeline ứng viên, cấu hình, output validation và thông tin tái lập. |
| Tạ Thanh Tâm, Lê Văn Tạo | Nguyễn Hồng Anh | Pipeline đã chốt, schema, thứ tự lớp, tau, quy tắc Uncertain và kết quả tham chiếu. |
| Lê Nguyên Bảo | Nguyễn Hồng Anh | CSV demo đúng schema và nhãn đối chiếu, thông tin nguồn split của các mẫu. |
| Tất cả thành viên | Tạ Thanh Tâm | Nội dung báo cáo theo phần phụ trách, bằng chứng kiểm chứng và nội dung chuẩn bị bảo vệ. |

## 5. Nguyên tắc cộng tác và nộp bài

- Mỗi thành viên commit bằng tài khoản cá nhân, mô tả rõ công việc đã thực hiện. Phát triển trên nhánh feature/* hoặc fix/*, tích hợp bằng PR/MR có mô tả và kiểm tra chéo theo quy định chung của đề.
- Lưu kết quả thực nghiệm có thông tin task, model và split. Mỗi kết luận trong báo cáo cần đối chiếu được với output thực tế.
- Chọn model và tau trên validation trước khi đánh giá test. Bốn notebook sử dụng cùng master split.
- Theo điều chỉnh giảng viên đã chấp thuận với nhóm, phần train và evaluate được tích hợp trong bốn notebook.
- Cuối tuần 4, các phần dữ liệu, preprocessing, model, evaluation và web cần sẵn sàng cho chạy thử tích hợp. Tuần 5 dành cho hoàn thiện hồ sơ nộp, trình bày và bảo vệ.
- Hồ sơ bàn giao gồm repository và README, lịch sử commit, model đã huấn luyện, test split datasets, GUI tương tác và báo cáo kỹ thuật theo Topic 05.
- Từng thành viên chuẩn bị giải thích phần đóng góp và sẵn sàng live-code hoặc troubleshooting theo yêu cầu giảng viên.

**Căn cứ phân công:** bảng kế hoạch nhóm, quy định chung tại trang 1–2 và Topic 05 tại trang 16–18 của `Final term.pdf`. Phân công preprocessing cho Lê Nguyên Bảo và web cho Nguyễn Hồng Anh được cập nhật theo quyết định của nhóm.
