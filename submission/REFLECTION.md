# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Khai báo sử dụng công cụ AI

- Công cụ đã dùng (ghi `Không sử dụng` nếu tự làm hoàn toàn): Claude Code (Anthropic, model Claude Opus 5.5) chạy trong VS Code.
- Mục đích sử dụng (giải thích khái niệm, gợi ý cú pháp NumPy, rà lỗi test...): Claude Code đọc README, docstring và bộ test, rồi viết mã cho cả 5 tệp trong `starter/`: sửa 4 lỗi `B1`–`B4`, cài các hàm CP1–CP5 và thiết kế `build_v2_recipe`. Nó cũng chạy `pytest`, `run.py all`, `evaluate.py` và soạn nháp `REPORT.md` từ số liệu trong `results/`. Phần dự đoán ở mục 1 của REPORT cũng do AI soạn dựa trên lập luận lý thuyết; em đã đọc lại và tự đối chiếu với kết quả ở mục 6. Em chịu trách nhiệm giải thích mọi dòng mã và số liệu khi vấn đáp.

## 2. Kiểm chứng độc lập

- Nêu ít nhất một kết quả hoặc đoạn mã bạn đã tự kiểm chứng bằng số đo / test (và nếu công cụ AI từng gợi ý sai, nêu rõ chỗ sai và cách phát hiện):
  - **Test và máy chấm công khai:** 25/25 test `pytest` đạt (`python -m pytest tests`); `evaluate.py` cho 70/70 trên P1, P2. Các ví dụ tính tay khớp với kết quả hàm: ESS cho 980 mẫu ×1 + 20 mẫu ×10 = 1180² / 2980 ≈ 467,25; ECE của test B4 = 0,9·0,15 + 0,1·0,95 = 0,23 (bản lỗi cho 0,55); IoU `[0,0,10,10]` với `[5,0,15,10]` = 50/150 = 1/3.
  - **Kiểm chứng `build_v2_recipe` không chỉ "học thuộc" preview:** `evaluate.py` preview chấm trên chính tập val, mà công thức đã gộp val vào huấn luyện, nên con số 100 % ở đó **bị thổi phồng**. Vì vậy em dựng bộ mô phỏng riêng: dùng `data/generate.py` (chỉ đọc, không sửa) sinh 10 gói, trong đó 8 gói khắc nghiệt hơn (ảo giác 35–55 %, rớt tín hiệu 20–40 %, sim lệch mạnh hơn), và chấm trên tập test sinh từ **seed khác** theo đúng công thức chấm phân bậc của `evaluate.py`. Kết quả so sánh:
    - Phiên bản đầu (chỉ train thật + dữ liệu tổng hợp): trung bình 0,83, có gói chỉ 0,31.
    - Siết biên bảo vệ ban ngày còn 0,005: điểm *giảm* còn 0,64, vì ngưỡng bị ép cao làm mất F1 đêm mưa.
    - Gộp val thật vào lần huấn luyện cuối, biên 0,01: trung bình 0,94, thấp nhất 0,86.
    - Bài học: một trực giác "an toàn hơn" (biên chặt hơn) lại cho kết quả tệ hơn, chỉ phát hiện được nhờ đo trên dữ liệu chưa thấy.
  - **Một điểm phải tự sửa:** lần chạy đầu `run.py` lỗi `UnicodeEncodeError` trên Windows (console cp1252 không in được tiếng Việt), và một số test lỗi `PermissionError` ở thư mục tạm của pytest. Cả hai là lỗi môi trường, không phải lỗi mã: em xử lý bằng `PYTHONIOENCODING=utf-8` và `--basetemp`, không sửa tệp FROZEN nào.
