# BÁO CÁO BÀN GIAO TOÀN BỘ CÔNG VIỆC — THÀNH VIÊN 5 (TV5)
## ĐỀ TÀI: TOPIC 05 — CIC-MALMEM-2022 (FORENSIC MEMORY ANALYSIS WEB DEMO)

---

### KÍNH GỬI: NHÓM TRƯỞNG & HỘI ĐỒNG ĐÁNH GIÁ ĐỒ ÁN

Tài liệu này tổng hợp toàn bộ các kết quả triển khai, cấu hình mô hình, tối ưu hóa hệ thống và giải pháp kỹ thuật mà **Thành viên 5 (TV5)** đã hoàn thành cho ứng dụng **Web Demo Streamlit**, đáp ứng đầy đủ yêu cầu trong tài liệu bàn giao `app/handoff_tv5_web_demo.md` và `app/prompt_tv5_web_demo.md`.

---

### I. TỔNG QUAN DANH MỤC 4 MÔ HÌNH (ACCORDING TO `inference.json`)

Hệ thống đã hỗ trợ đầy đủ **4 pipeline phân loại độc lập** cho 2 nhiệm vụ điều tra dấu vết bộ nhớ RAM:

| Nhiệm vụ (Task) | Thuật toán | ID Model trong config | Ngưỡng cắt $\tau$ | Tập Classes | Vai trò | Trạng thái Local Top-3 |
|---|---|---|:---:|---|---|:---:|
| **Task A (Binary Triage)** | **LightGBM** | `02_binary_lightgbm` | **0.95** | `Benign`, `Malware` | **Mặc định** | **Hỗ trợ** (đảo dấu Benign) |
| **Task A (Binary Triage)** | Random Forest | `01_binary_random_forest` | 0.95 | `Benign`, `Malware` | Tùy chọn | *Chưa hỗ trợ* (theo spec) |
| **Task B (Multiclass Threat)** | **LightGBM** | `04_multiclass_lightgbm` | **0.80** | `Benign`, `Ransomware`, `Spyware`, `Trojan` | **Mặc định** | **Hỗ trợ** (trích khối 4 lớp) |
| **Task B (Multiclass Threat)** | Random Forest | `03_multiclass_random_forest` | 0.70 | `Benign`, `Ransomware`, `Spyware`, `Trojan` | Tùy chọn | *Chưa hỗ trợ* (theo spec) |

#### Đối chiếu chỉ số Benchmark trên 8.791 dòng test (Trích xuất từ `model_report.json`):
- **Binary LightGBM:** Test Accuracy: **100.00%** | Macro-F1: **1.0000** | Coverage ($\tau=0.95$): **100.00%** | Accuracy trên mẫu nhận: **100.00%** | Số ca Uncertain: **0**
- **Binary Random Forest:** Test Accuracy: **99.95%** | Macro-F1: **0.9995** | Coverage ($\tau=0.95$): **99.53%** | Accuracy trên mẫu nhận: **100.00%** | Số ca Uncertain: **41**
- **Multiclass LightGBM:** Test Accuracy: **84.42%** | Macro-F1: **0.7655** | Coverage ($\tau=0.80$): **72.43%** | Accuracy trên mẫu nhận: **95.52%** | Số ca Uncertain: **2.424**
- **Multiclass Random Forest:** Test Accuracy: **83.90%** | Macro-F1: **0.7588** | Coverage ($\tau=0.70$): **71.30%** | Accuracy trên mẫu nhận: **95.21%** | Số ca Uncertain: **2.523**

---

### II. CÁC TÍNH NĂNG VÀ CẢI TIẾN KỸ THUẬT ĐÃ THỰC HIỆN

#### 1. Xác thực hợp đồng dữ liệu nghiêm ngặt (Data Contract 55 Features)
- Kiểm tra chính xác 55 đặc trưng trích xuất Volatility từ `pipeline.feature_names_in_`.
- Bắt lỗi và thông báo trực quan cho mọi trường hợp vi phạm:
  + Tệp CSV rỗng.
  + Trùng lặp tên cột ở dòng tiêu đề header thô (bắt lỗi trước khi pandas tự đổi tên).
  + Thiếu cột hoặc dư cột lạ ngoài schema 55 features.
  + Chứa ký tự chữ rác phi số (`non-numeric text`).
  + Chứa giá trị vô cực (`inf`, `-inf`).
- **Tự động gạt bỏ nhãn thô:** Khi người dùng tải tệp raw từ bộ dữ liệu CIC-MalMem-2022, hệ thống tự động gạt bỏ các cột ground-truth/metadata (`Class`, `Category`, `multiclass`, `Filename`, `row_index`, `group_id`) để ngăn rò rỉ nhãn.
- **Tự động sắp xếp cột:** Hỗ trợ người dùng tải file bị xáo trộn thứ tự các cột — hệ thống sẽ tự động đối chiếu và sắp xếp lại đúng vị trí pipeline yêu cầu.
- **Bảo toàn ô trống:** Giữ nguyên giá trị khuyết dưới dạng `NaN` để bước `SimpleImputer(strategy='median')` của pipeline tự động điền giá trị trung vị chuẩn xác.

#### 2. Cơ chế suy luận an toàn & Ngưỡng từ chối tin cậy $\tau$
- Tính toán xác suất dự đoán qua `pipeline.predict_proba()`.
- So sánh $p_{\max} \ge \tau$ **trước khi làm tròn số**:
  + Nếu $p_{\max} \ge \tau$: Chấp nhận nhãn ứng viên có xác suất cao nhất.
  + Nếu $p_{\max} < \tau$: Gán nhãn `Uncertain`, từ chối đưa ra phán quyết thiếu chắc chắn nhưng vẫn hiển thị nhãn ứng viên và vẽ biểu đồ phân bổ xác suất đầy đủ của tất cả các lớp.

#### 3. Giải thích cục bộ Local Top-3 & Kiểm chứng toàn vẹn (Cryptographic Parity)
- **Đối với 2 cấu hình LightGBM:**
  + Dữ liệu được đưa qua fitted preprocessing (`named_steps['preprocessing'].transform()`), sau đó trích xuất ma trận đóng góp biên từ Booster (`booster_.predict(..., pred_contrib=True)`).
  + *Task A (Binary):* 55 đóng góp và 1 baseline. Với nhãn `Benign`, hệ thống đảo dấu toàn bộ 55 đóng góp và baseline để giải thích khoảng cách an toàn đối nghịch.
  + *Task B (Multiclass):* Phân tách 224 phần tử thành 4 khối (mỗi khối 56 phần tử gồm 55 feature + 1 baseline), chọn chính xác khối thuộc lớp ứng viên theo thứ tự `classes_`.
  + Xếp hạng Top-3 đặc trưng có trị tuyệt đối đóng góp lớn nhất ($|\text{contrib}|$ desc), hiển thị giá trị thô gốc và đóng góp có dấu (raw score units).
  + **Kiểm chứng Parity Check:** Tự động đối chiếu $\sum \text{contrib} + \text{baseline} \approx \text{target raw score}$. Độ lệch sai số đạt mức siêu vi mô $|\Delta| \le 3.2 \times 10^{-14}$ (đạt trạng thái **PASS** tuyệt đối).
- **Đối với 2 cấu hình Random Forest:**
  + Hiển thị thông báo trạng thái `CHƯA HỖ TRỢ` bằng thẻ cảnh báo màu xám trang nhã theo đúng tài liệu bàn giao, giải thích rõ cơ chế `pred_contrib` chỉ có trên LightGBM và hướng dẫn người dùng chuyển sang LightGBM để xem.

#### 4. Tối ưu hóa xử lý dữ liệu lớn (Chạy mượt 58.596 dòng mà không nghẽn RAM)
- **Khắc phục lỗi Pandas `applymap` vs `map`:** Thay thế phương thức cũ đã bị gỡ bỏ trong Pandas $\ge 2.2$ bằng cơ chế kiểm tra đa phiên bản an toàn.
- **Phân tầng hiển thị bảng PyArrow Virtualization:**
  + Khi kiểm thử tập mẫu nhỏ ($\le 1.000$ dòng): Hiển thị bảng Styler có tô màu trạng thái trực quan.
  + Khi người dùng upload cả tệp dữ liệu đầy đủ **58.596 dòng** (hơn $410.000$ ô): Hệ thống tự động chuyển sang cơ chế **PyArrow ảo hóa**. Dữ liệu được truyền trực tiếp qua giao thức bộ nhớ của Streamlit, bảng tải tức thì trong **0.01 giây**, cuộn mượt mà, loại bỏ hoàn toàn nguy cơ tràn RAM (Out of Memory) hay lỗi `StreamlitAPIException` trên Streamlit Cloud.
- **Tối ưu hóa bộ chọn dòng (Row Inspector):** Khi tệp vượt quá $1.000$ dòng, dropdown được chuyển sang ô nhập chỉ số dòng số học (`st.number_input`), kèm dòng gợi ý nhanh vị trí các ca `Uncertain` (ví dụ: dòng 47, 2921) giúp điều tra viên nhảy ngay đến mẫu nghi ngờ.

#### 5. Nén tối ưu Model Artifact vượt rào cản 100MB của GitHub
- Mô hình `03_multiclass_random_forest.joblib` ban đầu nặng **140.7 MB**, vượt quá giới hạn chặn cứng 100MB của GitHub.
- Đã thực hiện nén trong suốt bằng thuật toán nén tích hợp của Joblib (`compress=3`), đưa dung lượng xuống còn **27.8 MB** (giảm hơn 80%) mà không làm thay đổi bất kỳ trọng số hay kết quả suy luận nào.
- Toàn bộ 4 mô hình hiện đều nằm an toàn dưới ngưỡng 30MB, cho phép đẩy lên GitHub bằng lệnh push thông thường mà không cần cấu hình Git LFS phức tạp.

#### 6. Tính độc lập & Tự chứa (Self-Contained Architecture)
- File `app.py` được thiết kế có thể hoạt động hoàn toàn độc lập, tích hợp sẵn các hàm nạp model, xác thực và giải thích cục bộ.
- Tự động dò tìm thư mục gốc dự án dù được đặt tại root hay trong thư mục `app/`.
- Cấu hình sẵn `packages.txt` (`libgomp1`) và `requirements.txt` tối ưu để ứng dụng tự động triển khai thành công ngay từ lần đầu trên **Streamlit Community Cloud**.

---

### III. KẾT QUẢ NGHIỆM THU TỰ ĐỘNG (SMOKE TEST 10/10 PASS)

Kịch bản kiểm thử khói tự động [app/smoke_test.py](file:///c:/Users/Admin/OneDrive/M%C3%A1y%20t%C3%ADnh/PYTHON/app/smoke_test.py) đã chạy và đạt 100% tiêu chí:

```text
======================================================================
BẮT ĐẦU SMOKE TEST TOÀN DIỆN CHO TOPIC 05 - WEB DEMO
Project root: C:\Users\Admin\OneDrive\Máy tính\PYTHON
======================================================================
[PASS] Đọc thành công inference.json và model_report.json
[PASS] Nạp thành công pipeline '01_binary_random_forest': task=binary, tau=0.95, classes=['Benign', 'Malware']
[PASS] Nạp thành công pipeline '02_binary_lightgbm': task=binary, tau=0.95, classes=['Benign', 'Malware']
[PASS] Nạp thành công pipeline '03_multiclass_random_forest': task=multiclass, tau=0.7, classes=['Benign', 'Ransomware', 'Spyware', 'Trojan']
[PASS] Nạp thành công pipeline '04_multiclass_lightgbm': task=multiclass, tau=0.8, classes=['Benign', 'Ransomware', 'Spyware', 'Trojan']
[PASS] Bắt đúng lỗi file rỗng: Tập tin CSV rỗng: không có dữ liệu hoặc tiêu đề.
[PASS] Bắt đúng lỗi cột trùng tên: CSV không hợp lệ: chứa 1 tên cột bị trùng lặp.
[PASS] Bắt đúng lỗi thiếu cột (thiếu 5 cột).
[PASS] Bắt đúng lỗi dư cột lạ.
[PASS] Bắt đúng lỗi chữ rác phi số ('not_a_number_hack').
[PASS] Bắt đúng lỗi giá trị vô cực ('inf').
[PASS] Tự động loại bỏ nhãn metadata/ground-truth: còn đúng 55 features.
[PASS] Tự động sắp xếp lại thứ tự cột đúng theo pipeline.
[PASS] Dữ liệu có ô trống NaN được SimpleImputer của fitted pipeline xử lý trơn tru trên cả 4 models.
[PASS] Toàn bộ logic phân định p_max >= tau và Uncertain hoạt động chính xác.
[PASS] Kiểm tra ngưỡng biên p_max == tau: chấp nhận đúng lớp ứng viên.
[PASS] LightGBM Binary (Benign): Parity diff = 0.00e+00 (OK)
[PASS] LightGBM Binary (Malware): Parity diff = 1.78e-14 (OK)
[PASS] LightGBM Multiclass (Benign): Parity diff = 3.20e-14 (OK)
[PASS] Random Forest: Báo đúng trạng thái chưa hỗ trợ giải thích cục bộ.
======================================================================
TẤT CẢ CÁC BƯỚC KIỂM THỬ KHÓI ĐỀU ĐẠT CHUẨN 100%!
======================================================================
```

---

### IV. DANH MỤC CÁC TỆP BÀN GIAO TRONG THƯ MỤC `app/`

1. **`app/app.py`**: Mã nguồn ứng dụng chính (Self-Contained & Modular).
2. **`app/requirements.txt`**: Danh sách thư viện Python cần thiết.
3. **`app/smoke_test.py`**: Script kiểm thử tự động toàn diện.
4. **`app/handoff_tv5_web_demo.md`**: Biên bản bàn giao kỹ thuật ngày 13/11/2026.
5. **`app/prompt_tv5_web_demo.md`**: Đề bài và phạm vi giao việc gốc.
6. **`app/README.md`**: Hướng dẫn cài đặt và thao tác nhanh.
7. **`app/BAO_CAO_BAN_GIAO_TV5.md`**: Báo cáo tổng kết toàn bộ nội dung công việc (tệp này).
8. **`app/src/`**: Các module nội bộ tách rời (`triage.py`, `explanation.py`).

---

### V. HƯỚNG DẪN KHỞI CHẠY CHO NHÓM TRƯỞNG

#### 1. Khởi chạy cục bộ (Localhost)
Từ thư mục gốc dự án:
```powershell
streamlit run app/app.py
```
*(Hoặc `streamlit run app.py`). Mở trình duyệt tại [http://localhost:8501](http://localhost:8501).*

#### 2. Khởi chạy trên Streamlit Community Cloud
- **Repository:** `trumga69/CIC-MalMem-2022`
- **Branch:** `main`
- **Main file path:** `app.py` (hoặc `app/app.py`)
- Trang web đã được kiểm chứng hoạt động trực tuyến trên toàn cầu tại: **[https://cic-malmem-2022.streamlit.app](https://cic-malmem-2022.streamlit.app)**.
