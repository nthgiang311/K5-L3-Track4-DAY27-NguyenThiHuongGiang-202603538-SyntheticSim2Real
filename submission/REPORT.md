# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 202603538
- **Họ và tên:** Nguyễn Thị Hương Giang
- **Lớp (L3/L4):** L3

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao? | Recall đêm mưa sẽ **tăng ảo** (khoảng +20–30 điểm %): các khung cùng một cảnh gần như giống hệt nhau (cùng bối cảnh tĩnh, cùng nhãn), nên model chỉ cần "nhớ cảnh" đã thấy ở train là đoán đúng ở val, không phản ánh khả năng tổng quát sang cảnh mới. |
| 2 | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày? | Recall đêm mưa tăng rất ít (có thể gần như không đổi) vì khoảng 1/3 mẫu mang nhãn sai (vật ma nhãn 0 nhưng đặc trưng dương, thiếu vật nhãn 1 nhưng đặc trưng âm) triệt tiêu tín hiệu; ban ngày sẽ tụt nhẹ vì head bị kéo lệch bởi nhiễu nhãn. |
| 3 | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không? | Không. Lặp lại không thêm thông tin mới, chỉ phóng to trọng số của vài cảnh; cỡ mẫu hiệu dụng `ESS` sẽ thấp hơn nhiều so với số lượt danh nghĩa và model dễ học thuộc bối cảnh của vài cảnh đó. |
| 4 | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | Nhiễu khớp thống kê log thật (Targeted DR) tốt hơn: nhiễu quá rộng xoá gần hết tín hiệu hữu ích (78 % phần tử bị rớt) nên sim gần như thành nhiễu thuần; còn Targeted DR đưa sim về đúng thang đo và đúng tỷ lệ rớt tín hiệu của cảm biến thật. |
| 5 | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật? | F1 (và precision/recall) của lát cắt `day_clear` trên tập kiểm định thật sẽ tụt rõ, kèm `day_occluded_recall` tụt; recall đêm mưa vẫn cao nên chỉ nhìn chỉ số đó sẽ không thấy vấn đề. |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

- Recall `v1` khi chia đúng theo cảnh (`honest_split`): ban ngày `day_clear` = 0,961, đêm mưa `night_rain` = 0,483, `macro_recall` = 0,839.
- Recall `v1` khi chia sai theo khung (`leaky_split`): đêm mưa `night_rain` = 0,864, độ thổi phồng `optimism_gap` = +0,380.
- Giải thích ngắn gọn vì sao điểm tổng (`overall`) và bản chia sai theo khung che khuất sự cố đêm mưa (đối chiếu `results/fig_cp1_slices.png`):
  - **Điểm tổng bị lát cắt lớn chi phối.** Recall tổng của bản chia đúng là 0,866, trông ổn, vì `day_clear` chiếm 360/612 mẫu val với recall 0,96. Đêm mưa chỉ có 120 mẫu nên recall 0,48 bị "pha loãng"; `macro_recall` (0,839) và bảng theo lát cắt mới lộ ra sự cố.
  - **Bản chia theo khung rò rỉ 100 %.** `check_scene_leakage` cho thấy cả 216 cảnh val đều xuất hiện ở train (`leaked_val_ratio = 1,0`). Mỗi cảnh có 10 kênh bối cảnh tĩnh (kênh 22–31) gần như giống hệt giữa các khung, cùng nhãn cả cảnh, nên model học "cảnh này là dương" thay vì học tín hiệu mưa. Đêm mưa chỉ có 2 cảnh train khi chia đúng, nên khi chia sai thì val gặp lại đúng các cảnh đã học, và recall đêm mưa nhảy từ 0,48 lên 0,86 (+38 điểm %). Lát cắt hiếm bị thổi phồng mạnh nhất vì ở đó model dựa vào trí nhớ cảnh nhiều nhất.
  - `group_scene_split` (seed 42) cho `shared_scene_count = 0`, xác nhận cách chia theo cảnh không rò rỉ.

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Số mẫu còn lại / bị loại | Nhận xét từ `results/cp2_label_trust.json` & `cp3_curation.json` |
|---|---|---|
| Tổng mẫu `gen_pool` ban đầu | 640 | Gần 1/3 mẫu lỗi nhãn ảo giác; cộng thêm mẫu trùng lặp và rò rỉ từ val. |
| Bị loại do ảo giác thiếu vật / lệch hộp / vật ma | Loại 205 (68 thiếu vật, 68 lệch hộp, 69 vật ma), còn 435 (giữ 68 %) | Precision mẫu sạch trên tập kiểm tay = 1,00 (43/43 mẫu giữ lại đều sạch); `dirty_rejection_recall` = 1,00, nghĩa là mọi mẫu bẩn trong tập kiểm tay đều bị loại. |
| Bị loại do rò rỉ tập kiểm định & trùng lặp | Loại 119 (26 rò rỉ val, 93 gần trùng), còn 316 | 26 mẫu gần như là bản sao của khung val đêm mưa (cos ≥ 0,95). Nếu giữ lại, điểm val sẽ bị thổi phồng giống lỗi ở CP1. 93 bản gần trùng chỉ nhân trọng số của cùng một mẫu, không thêm thông tin. Chọn theo độ bất định còn 140 mẫu giàu thông tin nhất. |
| Cỡ mẫu hiệu dụng `ESS` khi oversample ×15 | ESS ≈ 215,3 | So với số lượt danh nghĩa = 852 (840 mẫu thật, trong đó 12 khung đêm mưa ×15 = 180 lượt). ESS chỉ bằng ~25 % số lượt. |

**Vì sao oversample bị trần ESS.** Kish ESS = (Σw)² / Σw². Khi 12 khung có trọng số 15, Σw² tăng theo bình phương (12 × 225 = 2.700) trong khi Σw chỉ tăng tuyến tính, nên ESS chỉ còn 215 so với 852 nếu có 852 mẫu độc lập. Ngoài ra 12 khung đó chỉ đến từ **2 cảnh**, nên lượng thông tin thực chỉ ở mức "2 cảnh". Lặp lại bao nhiêu lần cũng không vượt được trần này mà chỉ khiến model học thuộc bối cảnh của 2 cảnh đó. Kết quả ở CP5 khớp với điều này: oversample ×15 cho recall đêm mưa 0,78, thua xa dữ liệu tổng hợp đã lọc (0,97).

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

- Tỷ lệ rớt tín hiệu cảm biến ước lượng từ log đêm mưa chưa gán nhãn `dropout_p` = 0,225, khoảng cách chuẩn L2 `mean_l2_gap` = 10,29. Trước đó `sanitize_sim_pool` đã loại 13/420 khung lỗi render (9 NaN/Inf, 4 gai |x| > 20).
- Đối chiếu Recall đêm mưa và ban ngày của 4 cấu hình trong `results/cp4_sim_adapt.json` (cùng ngân sách: 70 % thật, 30 % sim):

| Cấu hình | Recall đêm mưa | Recall ban ngày | F1 ban ngày |
|---|---|---|---|
| `real_only` | 0,483 | 0,961 | 0,964 |
| `raw_sim` | 0,600 | **0,550** | **0,613** |
| `wide_dr` | 0,650 | 0,956 | 0,958 |
| `targeted_dr` | **0,917** | 0,961 | 0,948 |

- **Vì sao `raw_sim` thất bại.** Sim gốc lệch thang đo nặng: các kênh mưa bị phóng đại ×3–4 và dịch tâm, còn các kênh ban ngày (0–9) bị dịch theo hướng `W_DAY` (khoảng cách tâm L2 ≈ 10, trong khi độ lệch chuẩn mỗi kênh chỉ ~0,5–1). Sim cũng không có hiện tượng rớt tín hiệu. Head học trên sim gán trọng số vào các vùng giá trị không bao giờ xuất hiện ở dữ liệu thật. Tệ hơn, độ dịch ở kênh ban ngày dạy model một quy luật sai cho `day_clear`, nên recall ban ngày sập từ 0,96 xuống 0,55. Đây là trường hợp dữ liệu tổng hợp gây hại cho nhóm được bảo vệ.
- **Vì sao `wide_dr` quá rộng.** Rớt tín hiệu 78 % và co giãn ±340 % phá huỷ cấu trúc tín hiệu: chỉ còn ~22 % phần tử mang thông tin, phần còn lại bị biến đổi ngẫu nhiên vượt xa biên độ tín hiệu thật. Sim lúc này gần như là nhiễu, không gây hại ban ngày nhưng cũng chỉ thêm được ~+17 điểm % recall đêm mưa. Randomization rộng giúp phủ miền, nhưng phủ quá rộng thì tín hiệu bị chìm.
- **Vì sao `targeted_dr` thắng.** Chuẩn hoá theo kênh rồi ánh xạ về mean/std của các phần tử *chưa rớt* trong log thật, sau đó áp dropout với đúng `p = 0,225`, cho ra phân phối khớp với cảm biến thật. Jitter nhỏ (±15 %) chỉ đủ để chống học thuộc. Recall đêm mưa tăng +43 điểm % (0,48 → 0,92) mà recall ban ngày giữ nguyên.

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao `det-v2` (CP5)

- Tỷ lệ trộn được chọn `α*` = **0,45**. Các tỷ lệ bị loại do vi phạm ngưỡng bảo vệ `day_clear_f1` (`max_day_drop = 4,0 %`, F1 tối thiểu 0,924): **0,65** (F1 ban ngày 0,912) và **0,85** (F1 ban ngày 0,841).
- Ngưỡng quyết định tối ưu sau hiệu chuẩn `calibrated_threshold` = **0,60** (FPR ban ngày = 0,05), sai số hiệu chuẩn `ECE` = 0,038. Ở ngưỡng 0,60, F1 đêm mưa = 0,947 (recall 0,90). Đổi lại, recall ban ngày giảm còn 0,883 (F1 0,914 trong `candidate_v2.json`) vì ràng buộc FPR ≤ 5 % đẩy ngưỡng lên. Đây là đánh đổi cần báo cho đội kiểm định ở Buổi 13.
- So sánh ở cùng ngân sách huấn luyện trên tập kiểm định thật (`results/cp5_mixing.json`):
  - `v1` (`α = 0`): đêm mưa = 0,483, F1 ban ngày = 0,964.
  - Trộn bừa chưa lọc (`α = 0,30`): đêm mưa = 0,533, F1 ban ngày = 0,772.
  - `det-v2` đã lọc + Targeted DR tại `α*`: đêm mưa = 0,967, F1 ban ngày = 0,934 (ngưỡng 0,5).
  - Đối chứng thêm, oversample đêm mưa thật ×15: đêm mưa = 0,783, F1 ban ngày = 0,956.
- **Vì sao đường chấm trên tập test lẫn ảnh sinh dẫn tới quyết định sai nếu dùng làm thước đo phát hành.** `corrupted_synth_test_recall` (80 % mẫu sinh + 20 % mẫu thật) tăng gần như đơn điệu theo α: 0,65 → 0,85 → 0,89 → 0,92 → 0,94 → 0,93 → **0,95 ở α = 0,85**. Thước đo này sẽ chọn α cao nhất, đúng ở chỗ F1 ban ngày thật đã sập còn 0,84 và `day_occluded_recall` tụt từ 0,94 xuống 0,81. Lý do: model càng học nhiều dữ liệu sinh thì càng giỏi trên chính phân phối sinh. Tập test lẫn dữ liệu sinh đo mức "khớp với generator" chứ không đo hiệu năng ngoài thực tế, và không có lát cắt ban ngày thật để phát hiện việc quên nhóm cũ. Thước đo phát hành phải là tập kiểm định **thật**, chia theo cảnh, báo theo từng lát cắt, kèm ràng buộc nhóm bảo vệ.
- **Vai trò của ràng buộc nhóm bảo vệ.** Nếu chỉ tối đa hoá recall đêm mưa, `select_mix_ratio` sẽ chọn α = 0,65 (recall 1,0). Ràng buộc F1 `day_clear` chặn đúng chỗ đó. Ràng buộc dùng **F1** thay vì chỉ recall vì khi trộn nhiều dữ liệu sinh, ngưỡng bị kéo lệch, sinh thêm báo động giả. Recall ban ngày có thể vẫn đẹp trong khi precision sập, như ví dụ α = 0,85 trong test: recall 0,965 nhưng F1 0,80.
- **Bốn lỗi cài sẵn `B1`–`B4`: vị trí và hậu quả nếu không sửa.**
  - **B1** (`audit.optimism_gap`): trả `honest − leaky` (sai dấu). Độ thổi phồng do rò rỉ cảnh hiện thành số âm (−0,38), người đọc sẽ kết luận "chia theo khung còn khắt khe hơn", che mất lỗi rò rỉ. Đã sửa thành `leaky − honest`.
  - **B2** (`label_trust.box_area`): không chặn `max(0, ·)`. Hộp đảo ngược (x2 < x1 và y2 < y1) cho diện tích dương (+600), và hộp rỗng `[-1,-1,-1,-1]` được coi như hợp lệ. Hậu quả: cổng "thiếu vật" (`area ≤ 0`) bỏ lọt mẫu verifier không thấy vật, IoU cũng sai. Đã sửa bằng cách clip chiều rộng/cao về ≥ 0.
  - **B3** (`sim_adapt.channel_mean_std`): tính mean/std trên **toàn ma trận** rồi lặp cho mọi kênh. Kênh mưa bị phóng đại ×4 và kênh ban ngày bị co ×0,35 bị chuẩn hoá chung một thang, nên Targeted DR không khử được lệch theo kênh. Đã sửa thành `axis=0`, std chặn dưới 1e-6.
  - **B4** (`mixing.expected_calibration_error`): lấy trung bình đều qua các bin thay vì trọng số `n_b/N`. Một bin chỉ có 1 mẫu lệch nặng kéo ECE lên 0,55 thay vì 0,23, làm sai mọi quyết định hiệu chuẩn. Đã sửa bằng cách cộng `(n_b/N)·|acc − conf|`.
- **Thử thách mở `build_v2_recipe`.** Công thức: lọc Label Trust → khử rò rỉ val + khử trùng → làm sạch sim + Targeted DR → quét α ∈ {0; 0,1; …; 0,7} × ngưỡng ∈ [0,20; 0,80] trên val, chọn F1 đêm mưa cao nhất với ràng buộc F1 `day_clear` không tụt quá 0,01 so với `v1` → huấn luyện lại với α đã chọn trên **train + val thật**, vì val có 120 khung đêm mưa thật trong khi train chỉ có 12. Có phương án dự phòng (head chỉ dữ liệu thật, ngưỡng 0,5) nếu gói dữ liệu bất thường. Trên 10 gói mô phỏng do em tự sinh bằng `data/generate.py` (8 gói khắc nghiệt hơn: ảo giác 35–55 %, rớt tín hiệu 20–40 %, sim lệch mạnh hơn), chấm trên tập test sinh từ seed khác, điểm phân bậc trung bình đạt ~0,94 (thấp nhất 0,86). Điểm preview 100 % trên P1/P2 của `evaluate.py` là lạc quan, vì preview chấm trên chính tập val đã được gộp vào huấn luyện.

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

- **Đối chiếu 5 dự đoán ở mục 1** với kết quả trên dữ liệu MSHV 202603538:
  1. **Đúng chiều, lệch độ lớn.** Recall đêm mưa tăng ảo, nhưng mạnh hơn dự đoán: +38 điểm % (0,48 → 0,86) thay vì 20–30. Lý do: đêm mưa chỉ có 2 cảnh train, nên khi chia sai, toàn bộ cảnh val đều đã được "nhớ" (`leaked_val_ratio = 1,0`).
  2. **Đúng một phần.** Recall đêm mưa gần như không tăng (0,48 → 0,53), đúng như dự đoán. Nhưng em đánh giá thấp mức hại ban ngày: F1 `day_clear` sập từ 0,964 xuống 0,772 chứ không phải "tụt nhẹ". Mẫu vật ma mang đặc trưng dương mạnh nhưng nhãn 0, cộng sim chưa hiệu chỉnh lệch kênh ban ngày, đã kéo lệch cả bias của head.
  3. **Đúng.** ESS chỉ 215 trên 852 lượt danh nghĩa. Thực tế train chỉ có 12 khung đêm mưa (không phải 24), từ 2 cảnh. Ở cùng ngân sách, oversample cho recall đêm mưa 0,78, thấp hơn rõ so với dữ liệu tổng hợp đã lọc (0,97).
  4. **Đúng.** Targeted DR đạt recall đêm mưa 0,917 so với 0,650 của `wide_dr`, ban ngày giữ 0,961. `wide_dr` không phá ban ngày nhưng gần như vô dụng cho đêm mưa.
  5. **Đúng.** Ở α = 0,85, F1 `day_clear` giảm còn 0,841 (−12 điểm %) và `day_occluded_recall` còn 0,806, trong khi recall đêm mưa = 1,0 và `corrupted_synth_test_recall` đạt mức cao nhất (0,955). Chỉ số "tốt lên" duy nhất lại là chỉ số dễ đánh lừa nhất.
- **Đề xuất bước kiểm định tiếp theo ở Buổi 13 (Day 28)** trước khi phát hành `det-v2`:
  1. **Phát lại log theo cảnh.** Chạy `det-v2` trên log thật đêm mưa *mới* (cảnh chưa từng xuất hiện trong train/val, kể cả val đã dùng chọn α và ngưỡng), báo cáo theo lát cắt kèm khoảng tin cậy bootstrap theo cảnh. 120 khung val chỉ là 20 cảnh nên sai số còn lớn.
  2. **Cổng phát hành cứng:** F1 `day_clear` không tụt quá 2–4 % và FPR ban ngày ≤ 5 % so với `v1`; ECE ≤ 0,06; không lát cắt nào giảm recall quá 5 %, đặc biệt `day_occluded`, vốn tụt từ 0,94 xuống 0,83 ở α*.
  3. **Kiểm thử vòng kín:** đo hành vi robot (số lần phanh gấp do báo động giả ban ngày, số lần bỏ sót người đi bộ đêm mưa) thay vì chỉ đo metric khung hình. Đặt ngưỡng ở 0,60 hay 0,50 phải được quyết định theo chi phí thực của hai loại lỗi.
  4. **Shadow mode / canary:** chạy `det-v2` song song `v1` một thời gian và log các khung bất đồng để gán nhãn, rồi đưa vào vòng dữ liệu kế tiếp.
  5. **Giám sát trôi miền:** theo dõi `dropout_p` và mean theo kênh của log đêm mưa. Nếu cảm biến hoặc thời tiết đổi, phải ước lượng lại thống kê Targeted DR.
