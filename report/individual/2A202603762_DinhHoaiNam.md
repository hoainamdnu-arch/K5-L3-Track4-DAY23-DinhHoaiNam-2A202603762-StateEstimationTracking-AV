# Day 23 · Báo cáo cá nhân · nhánh AV

- Họ tên: Đinh Hoài Nam
- MSSV: `2A202603762`
- Lớp: K5 L3 · Track 4 · Nhánh chính: AV
- Ngày thực hiện: 13/12/2026 (UTC+7).
- Dùng AI: Codex hỗ trợ đọc yêu cầu, triển khai các TODO và bonus, chạy thí nghiệm, phân tích số và soạn báo cáo. Đây là bài làm có AI hỗ trợ toàn bộ quy trình; không mô tả các thao tác đó như trải nghiệm tự làm của học viên.

Nguồn số chính là [`results.json`](../../src/av/results.json) và [các CSV do runner sinh](../../src/av/results/). Mọi số trong các bảng A–D là **trung bình số học trên 4 seed của split và mật độ ghi kèm**, kể cả các cột đếm FP, FN, IDSW. Chênh lệch là phép trừ các trung bình đã lưu, không phải kết luận có ý nghĩa thống kê. Tuning: `574228, 348569, 896265, 597547`. Eval: `289765, 204451, 189626, 626102`. Không chọn cấu hình dựa trên eval.

## 1. TODO và kiểm tra mã

Kết quả `python -m pytest -q tests` trong `src/av`:

```text
24 passed in 13.34s
```

Cả 7 TODO và 2 test bonus ORU đều qua. Chỉ thay nội dung giữa các mốc TODO/BONUS trong `av_lab/solution.py`; không sửa runner, tracker, simulator, metric, test hay verifier.

| Thành phần | Cách thực hiện |
|---|---|
| Predict | Mô hình CV cho `[p(n), v(n)]`, `F=[[I,dt I],[0,I]]`, `G=[dt²/2 I; dt I]`, `Q=G diag(sigma_a²) Gᵀ`; hỗ trợ nhiễu vô hướng hoặc từng trục. |
| Update | Innovation `y=z-Hx`, `S=HPHᵀ+R`; giải hệ tuyến tính để tính K và NIS; cập nhật covariance dạng Joseph, đối xứng hóa sai số làm tròn. |
| Cost | Mahalanobis bình phương với đầy đủ covariance và R riêng từng detection, gate 9.21; xử lý ma trận rỗng. |
| Gán | Gate trước Hungarian; greedy lấy cặp nhỏ nhất rồi loại hàng/cột; trả chỉ số gốc có thứ tự. |
| Vòng đời | Tentative đủ hits mới confirmed, tentative trượt một khung bị xóa; confirmed bị xóa khi tuổi thiếu update **lớn hơn** max_age. |
| ByteTrack | Ưu tiên detection điểm cao; chỉ dùng điểm thấp cho track chưa ghép với gate tầng hai 5.99; không mở track từ điểm thấp. |
| NIS | Trung bình, tỷ lệ trong khoảng χ² 95%, kết luận theo biên ±20% quanh số chiều; mảng rỗng trả NaN và `no data`. |
| ORU | Khôi phục snapshot lần update thật cuối, chạy lại predict/update qua các phép đo ảo nội suy, bước cuối là phép đo mới. |

TODO 4 cần chú ý nhất: nếu giải assignment trước rồi mới gate, ma trận `[[0.49,0.51],[0,0.49]]` với ngưỡng 0.5 có thể mất một cặp hợp lệ. Bộ test kiểm tra trực tiếp tình huống này. Lần chạy test đầu bị lỗi môi trường vì plugin `langsmith` ngoài lab thiếu `requests_toolbelt`; đặt `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` giải quyết lỗi đó. Không có lần test thuật toán nào thất bại sau khi tắt plugin.

## 2. Bộ lọc · thí nghiệm A

**Dự đoán ban đầu**, chép nguyên văn `predictions.A.text`:

> Trên normal, tôi dự đoán sigma_a=4 và r_scale=2 cho HOTA tuning cao hơn mặc định: tăng Q bám xe máy đổi hướng, tăng R giảm tự tin với LiDAR nhiễu; NIS sẽ gần 2 hơn. Tăng R tới 3 có thể làm gate nhận nhầm và giảm HOTA.

Nguồn: [`A.csv`](../../src/av/results/A.csv), `results.json → A`. Điều kiện: Mahalanobis, Hungarian, ByteTrack, `n_init=3`, `max_age=10`, normal.

| Cấu hình | sigma_a (m/s²) | r_scale | HOTA tuning | HOTA eval | NIS_mean eval |
|---|---:|---:|---:|---:|---:|
| Mặc định | 1 | 1 | 0.4660 | 0.4027 | 2.6472 |
| Chọn trên tuning | 8 | 3 | 0.6179 | 0.6066 | 0.4915 |

Runner chọn `sigma_a=8, r_scale=3` theo HOTA tuning. `r_scale` nhân **độ lệch chuẩn**, do đó R tăng 9 lần về phương sai; Q tăng 64 lần so với sigma_a=1. Q lớn giúp theo kịp gia tốc và chuyển hướng ngoài giả định CV, trong khi R lớn giảm ảnh hưởng từng phép đo và nới gate theo đơn vị mét. HOTA eval tăng 0.2039, nhưng RMSE vị trí tăng từ 0.2772 m lên 0.3190 m: độ liên tục ID và độ chính xác tức thời là hai mục tiêu khác nhau.

NIS eval 0.4915 thấp hơn 2 một lượng 1.5085, dưới biên 1.6, nên là **underconfident** theo TODO 7. Tỷ lệ NIS trong khoảng 95% là 0.8735. Mặc định có NIS 2.6472, vượt 2.4, là overconfident. Tăng nhiễu đã đi quá mốc hiệu chuẩn NIS, dù cải thiện HOTA. Trên tuning, ô `sigma_a=8,r_scale=1` có NIS 2.1932 gần 2 hơn nhưng HOTA chỉ 0.5297, so với 0.6179 của ô chọn. Vì vậy không thay tiêu chí chọn bằng việc ép NIS về 2.

NIS ở đây chỉ gồm các update đã qua gate và đã được ghép. Gate 9.21 cắt đuôi trên của χ²₂, còn tầng hai dùng 5.99; phép gán cũng ưu tiên residual nhỏ. NIS có thiên lệch thấp và các mẫu trong thời gian không hoàn toàn độc lập. Ghép nhầm có thể kéo NIS lên hoặc vẫn cho NIS nhỏ nếu hai xe gần nhau. NIS thấp là chẩn đoán độ bất định trên các cặp đã chọn, không chứng minh mọi association đều đúng.

Hai ô có cùng tỷ lệ `sigma_a/r_scale=1` (do đó cùng tỷ lệ hệ số phương sai Q/R), **tuning, normal**:

| sigma_a, r_scale | HOTA | NIS_mean |
|---|---:|---:|
| 1, 1 | 0.4660 | 2.5950 |
| 2, 2 | 0.6006 | 1.0470 |

Cùng tỷ lệ không cho cùng tracking: độ lớn tuyệt đối của S đổi cost Mahalanobis và các cặp được gate chấp nhận. Trong trường hợp lý tưởng cùng phép đo và cùng scale P, Q, R, gain K có thể giữ nguyên nhưng NIS vẫn đổi theo scale. Ở tracker này covariance vận tốc khởi tạo là 100 I cố định, các cặp ghép và lịch update còn thay đổi, nên ngay cả quỹ đạo ước lượng cũng không bất biến.

Dự đoán đúng về hướng tăng HOTA so với mặc định: ô dự đoán `(4,2)` đạt 0.6151 trên tuning. Dự đoán sai về ô tốt nhất và việc NIS gần 2: ô chọn `(8,3)` đạt 0.6179, NIS tuning chỉ 0.4908. Khoảng hơn 0.0028 HOTA giữa hai ô nhỏ, chưa đủ cơ sở khẳng định ô chọn luôn hơn trên seed khác.

## 3. Liên kết · thí nghiệm B

**Dự đoán ban đầu**, chép nguyên văn `predictions.B.text`:

> Giữ sigma_a=8, r_scale=3 đã chọn ở A: trên normal và dense tôi dự đoán ByteTrack tăng HOTA nhiều nhất nhờ tận dụng detection điểm thấp sau che khuất. Hungarian chỉ nhỉnh hơn greedy khi nhiều ứng viên qua gate; Mahalanobis chưa chắc hơn Euclid vì R lớn mở rộng gate, nhất là dense.

Nguồn: [`B.csv`](../../src/av/results/B.csv), `results.json → B.eval_means`. Tất cả dùng nhiễu chọn từ A và vòng đời mặc định; số dưới đây đều là **eval, trung bình 4 seed mỗi mật độ**.

| Bậc | HOTA normal | IDF1 normal | IDSW normal | HOTA dense | IDF1 dense | IDSW dense |
|---|---:|---:|---:|---:|---:|---:|
| Euclid 2 m · greedy · 1 tầng | 0.5432 | 0.6090 | 11.50 | 0.5062 | 0.5683 | 12.00 |
| Mahalanobis · greedy · 1 tầng | 0.5484 | 0.6171 | 13.00 | 0.5098 | 0.5795 | 23.25 |
| Mahalanobis · Hungarian · 1 tầng | 0.5514 | 0.6147 | 11.00 | 0.5131 | 0.5717 | 24.00 |
| + ByteTrack 2 tầng | 0.6066 | 0.7084 | 17.50 | 0.5516 | 0.6338 | 13.25 |
| Euclid 2 m · Hungarian · 2 tầng | 0.5951 | 0.6890 | 7.75 | 0.5386 | 0.6128 | 11.00 |

Các so sánh chỉ khác một thành phần, giữ cùng nhiễu và vòng đời (**eval, trung bình 4 seed**):

| Thay đổi | ΔHOTA normal | ΔHOTA dense |
|---|---:|---:|
| Euclid → Mahalanobis, greedy 1 tầng | +0.0052 | +0.0036 |
| Greedy → Hungarian, Mahalanobis 1 tầng | +0.0030 | +0.0033 |
| 1 tầng → ByteTrack, Mahalanobis + Hungarian | **+0.0552** | **+0.0385** |
| Euclid → Mahalanobis, Hungarian 2 tầng | +0.0115 | +0.0130 |

ByteTrack tăng HOTA nhiều nhất trong các cặp hợp lệ trên cả hai mật độ, khớp dự đoán. Trên normal, thêm tầng điểm thấp giảm FN từ 1461.75 xuống 1181.50 nhưng FP tăng từ 4.25 lên 16.50; IDF1 tăng 0.0937. LiDAR vẫn trả được một phần detection khi vật bị che hoặc xa, do đó khai thác score thấp giúp nối track; chúng vẫn phải qua gate và không được mở track mới.

Hungarian tối ưu tổng cost của assignment chứ không tối ưu IDF1. Trên normal, HOTA chỉ tăng 0.0030, IDSW giảm 13.00 → 11.00 nhưng IDF1 giảm 0.6171 → 0.6147. Trên dense, HOTA tăng 0.0033 nhưng IDSW tăng 23.25 → 24.00. Khi sau gate chỉ còn một ứng viên cho mỗi hàng/cột, hai cách gán thường giống nhau; lợi ích nằm ở các cụm có cạnh cạnh tranh. Tổng hợp B không đếm ứng viên, nên đây là giải thích cơ chế, không phải số đo về tần suất cụm mơ hồ. Cả hai phương pháp đều thiếu thông tin nhận dạng khi các xe máy sát nhau.

Dense không đổi kết luận về mức tăng HOTA lớn nhất của ByteTrack, nhưng mức tăng giảm từ 0.0552 xuống 0.0385. HOTA của bậc ByteTrack giảm từ 0.6066 (normal) xuống 0.5516 (dense). Trên tuning dense, Euclid hai tầng đạt 0.5964 còn Mahalanobis hai tầng đạt 0.5873; trên eval dense thứ tự đảo lại. Runner chỉ chọn theo tuning normal, vì vậy vẫn giữ Mahalanobis + Hungarian + ByteTrack. Không dùng đảo thứ tự trên eval để đổi lựa chọn.

## 4. Vòng đời · thí nghiệm C

**Dự đoán ban đầu**, chép nguyên văn `predictions.C.text`:

> Với cấu hình ByteTrack được chọn ở B, tôi dự đoán n_init=3, max_age=40 cho HOTA tuning normal cao nhất: giữ ID qua che khuất tốt hơn max_age=3 hoặc 10; n_init=1 dễ mở track giả làm FP tăng, còn n_init=5 trễ xác nhận gây FN. Giữ lâu cũng có thể ghép nhầm xe máy gần nhau.

Nguồn: [`C.csv`](../../src/av/results/C.csv), `results.json → C`. C giữ toàn bộ lựa chọn A/B, chỉ đổi n_init và max_age.

| Cấu hình | HOTA tuning normal | HOTA eval normal | FP eval normal | FN eval normal | IDSW eval normal |
|---|---:|---:|---:|---:|---:|
| Mặc định C: n_init=3, max_age=10 | 0.6179 | 0.6066 | 16.50 | 1181.50 | 17.50 |
| Chọn: n_init=1, max_age=10 | 0.6316 | 0.6169 | 33.00 | 1080.75 | 24.50 |

Xác nhận ngay giúp tăng HOTA eval 0.0103 và giảm FN 100.75, đồng thời FP tăng 16.50 và IDSW tăng 7.00. `n_init=1` cho phép cả các đoạn detection ngắn xuất track; nó bắt được nhiều vật hơn nhưng dễ xuất cả track giả và các đoạn ID ngắn. FP và IDSW không giảm cùng HOTA.

Ở tuning normal, với n_init=1, kéo max_age từ 10 lên 40 làm HOTA giảm 0.6316 → 0.6311, FP tăng 23.75 → 47.50, IDSW tăng 11.75 → 21.50. Với n_init=3, max_age=40 đạt HOTA 0.6192, không tốt nhất. max_age=3 làm track dễ bị xóa qua quãng thiếu đo; giữ 40 bước cho thêm cơ hội nối ID nhưng covariance phình lên, dễ nhận detection sai. Vì `output_coast=0`, kéo max_age không tự xuất dự đoán ở khung thiếu đo; FP tăng có thể do track được giữ lâu rồi ghép lại, không phải mọi khung coast đều được xuất.

Dự đoán sai về cấu hình tối ưu `(3,40)`, đúng về đánh đổi FP khi xác nhận sớm và khi giữ lâu. max_age=40 chỉ khoảng 4 giây ở 10 Hz, vẫn ngắn hơn thời gian xe buýt dừng 7 giây. Thời gian buýt dừng cũng không bằng thời gian mỗi vật mất toàn bộ detection: hình học che khuất và detection điểm thấp quyết định quãng mất đo thực.

## 5. Lỗi còn lại · diagnose và trình xem

Nguồn: [`diagnose_tuning.csv`](../../src/av/results/diagnose_tuning.csv) và [`diagnose_tuning_events.csv`](../../src/av/results/diagnose_tuning_events.csv). Cấu hình **D oru, tuning, normal**; các dòng sau là số đếm từng seed và tổng, không phải trung bình.

| Seed | id_changes | swap_0gap | gap_2_10 | gap_11plus | bike | car_bus | pair_bikes | after_occlusion |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 574228 | 19 | 5 | 7 | 7 | 16 | 3 | 0 | 5 |
| 348569 | 6 | 2 | 3 | 1 | 4 | 2 | 2 | 1 |
| 896265 | 15 | 10 | 1 | 4 | 13 | 2 | 4 | 0 |
| 597547 | 13 | 2 | 6 | 5 | 8 | 5 | 6 | 8 |
| **Tổng 4 seed** | **53** | **19** | **17** | **17** | **41** | **12** | **12** | **14** |

Nhóm lớn nhất là `swap_0gap` với 19/53 lần, nhưng hai nhóm mất dấu đều có 17 lần, nên không có một nguyên nhân áp đảo. `swap_0gap` trong given code gộp khoảng cách giữa hai khung ghép ≤1, không phải khẳng định vật chưa từng thiếu detection. Xe máy chiếm 41/53 lần. Cờ sau che khuất xuất hiện 14 lần, cặp xe máy 12 lần; hai cờ có thể trùng nhau và không bao phủ mọi sự kiện. Tổng `lost_tracks=1747` là số lần đang được theo dõi rồi mất khớp đầu ra, không phải 1747 ID khác nhau bị xóa. `output_coast=0` khiến nhiều quãng thiếu detection ngắn cũng bị tính là mất đầu ra.

`diagnose` ghép riêng từng khung, còn CLEAR-MOT ưu tiên giữ cặp từ khung trước; vì vậy 53/4 = 13.25 lần đổi ID trung bình trong bảng chẩn đoán không đồng nhất với IDSW 10.75 của D tuning normal trong CSV metric.

Ví dụ trong CSV: **seed 574228, t=1.4 s, actor 13 (bike), ID 3 → 9, gap_steps=11, after_occlusion=True**. Mở bằng:

```powershell
python run_lab.py view --mssv 2A202603762 --index 0
```

Trình xem offline được tạo tại `src/av/results/view_tuning0_normal.html`. Hai ảnh bên dưới được chụp từ chính trình xem ở 0.3 s và 1.4 s, camera hướng về actor 13; mỗi ảnh dưới 500 KB. Các metric nội bộ AV-SIM khi bật bảng Layers/Metrics mô tả **một seed**, không thay cho HOTA/IDF1/CLEAR trong CSV chính của lab.

![Trình xem seed 574228 tại 0.3 giây](img/seed574228_t0_3.jpg)

![Trình xem seed 574228 tại 1.4 giây](img/seed574228_t1_4.jpg)

Để phân tích chính xác ID thay vì chỉ nhìn màu, script [`analyze_av.py`](analyze_av.py) chạy lại cấu hình cuối trên tuning và ghi [`2A202603762_tuning_evidence.json`](2A202603762_tuning_evidence.json), không sửa kết quả runner. Script chỉ dùng ground truth **sau** từng bước tracker để giải nghĩa detection; tracker vẫn chỉ nhận phép đo. Với sự kiện trên:

| Thời điểm | Che khuất actor 13 | Score detection của actor | Track gần actor trong đầu ra | Trạng thái ID 3 |
|---|---:|---:|---|---|
| 0.3 s | 0.5500 | 0.1918 | ID 3, cách 0.8740 m | Confirmed, vừa update |
| 0.5 s | 0.3667 | 0.4080 | Không có trong bán kính 4 m | Confirmed, thiếu update 2 bước |
| 0.9 s | 0.3667 | 0.2426 | Không có trong bán kính 4 m | Confirmed, vừa update |
| 1.3 s | 0.1833 | 0.5676 | ID 9, cách 2.1011 m | Confirmed, thiếu update 1 bước |
| 1.4 s | 0.1833 | 0.5683 | ID 9, cách 0.7150 m | Confirmed, thiếu update 2 bước |

Điểm đáng chú ý: `gap_steps=11` là quãng actor không được chẩn đoán ghép với track, **khác** số bước ID 3 không được tracker update. ID 3 vẫn còn tồn tại và đã nhận update ở 0.9 s, 1.2 s, nhưng vị trí trôi xa actor 13. Vì thế không thể kết luận đơn giản rằng ID cũ bị xóa do max_age. Detection score thấp vẫn có ở 0.5 và 0.9 s, song ByteTrack không bảo đảm ghép đúng nếu dự đoán đã sai hoặc gate/assignment loại cặp đúng. Khi score lên tầng cao, actor được gắn với ID 9.

Ví dụ bổ sung trong JSON: **seed 348569, t=0.2 s, actor 18 thuộc cặp xe máy, ID 2 → 6, gap_steps=1, không có cờ che khuất**. Detection score 0.6138, ID 6 cách actor 0.0819 m còn ID 2 cách 1.4355 m; cả hai track vẫn vừa được update. Đây là lỗi mơ hồ vị trí khi các xe gần nhau, khác lỗi vật biến mất hoàn toàn.

Tracker cần thêm tín hiệu phân biệt danh tính, chẳng hạn hình dạng/kích thước cụm điểm LiDAR hoặc embedding ngoại hình từ camera, và cơ chế vận tốc/hướng chuyển động ổn định hơn khi residual bất thường. Re-association dài hạn có thể giúp track thực sự đã mất. Chỉ tăng max_age hoặc replay phép đo ảo không cung cấp thông tin nhận dạng còn thiếu; ORU còn cần ghép đúng detection mới trước khi được gọi.

## 6. Thí nghiệm D (mở)

**Giả thuyết ghi trước**, chép nguyên văn `predictions.D.text`:

> So với C-chosen trên normal và dense, tôi dự đoán chỉ bật oru=true sẽ tăng nhẹ HOTA (dưới 0.02) và giảm IDSW: nội suy phép đo qua quãng mất dấu giúp sửa vận tốc khi xe đổi hướng. Hiệu quả bị giới hạn vì max_age=10 chỉ giữ khoảng 1 giây; ORU không cứu track đã bị xóa và phép đo ảo có thể làm P quá nhỏ.

Chỉ một lượt tuning, nhãn `oru`; thay đổi chính và duy nhất trong [`configs/D-oru.json`](../../src/av/configs/D-oru.json):

```json
{
  "oru": true
}
```

Mọi khóa khác kế thừa C: `sigma_a=8`, `r_scale=3`, `n_init=1`, `max_age=10`; các trường không ghi dùng mặc định Config, gồm Mahalanobis, Hungarian, ByteTrack và `output_coast=0`. Mã solution giữ nguyên từ trước A đến sau D. Nguồn: [`D_tuning.csv`](../../src/av/results/D_tuning.csv), [`D.csv`](../../src/av/results/D.csv), `results.json → D.final.means`.

| Cấu hình | HOTA tuning normal | HOTA tuning dense | HOTA eval normal | HOTA eval dense | IDSW eval normal | IDSW eval dense |
|---|---:|---:|---:|---:|---:|---:|
| C-chosen | 0.6316 | 0.6219 | 0.6169 | 0.5791 | 24.50 | 22.75 |
| D: oru | 0.6253 | 0.6216 | 0.6112 | 0.5697 | 29.00 | 24.00 |

Trên tuning, ΔHOTA là -0.0063 normal và -0.0003 dense. IDSW tuning normal giảm 11.75 → 10.75, nhưng dense tăng 19.25 → 20.50. Chốt nhãn duy nhất `oru` để kiểm định bonus; không coi ORU là một cấu hình đã chứng minh tốt hơn C. Không thử thêm cấu hình rồi chọn bằng eval. `D --final` chạy đúng một lần, giữ nguyên cả kết quả không cải thiện.

Trên eval, HOTA giảm 0.0057 normal và 0.0094 dense; IDF1 cũng giảm 0.7283 → 0.7113 normal và 0.6683 → 0.6502 dense. IDSW tăng ở cả hai mật độ. Giả thuyết cải thiện HOTA và giảm IDSW không được dữ liệu này ủng hộ.

MOTA lại tăng 0.6204 → 0.6243 normal và 0.5478 → 0.5535 dense. Với normal, FN giảm 1080.75 → 1068.50 trong khi IDSW tăng 24.50 → 29.00: phát hiện thêm một số khung không đồng nghĩa giữ danh tính tốt hơn. RMSE vị trí cũng tăng 0.3197 → 0.3235 m normal và 0.2972 → 0.3025 m dense. Nếu mục tiêu là HOTA, kết quả thực nghiệm ủng hộ giữ C thay vì bật ORU trong cảnh này; vẫn nộp D để trình bày phép kiểm định trung thực.

Cơ chế có thể giải thích suy giảm: phép đo ảo nội suy thẳng bỏ qua chuyển động lượn, đồng thời các phép đo cùng phụ thuộc hai đầu mút nhưng được update như các quan sát độc lập. Covariance có thể co quá mức so với thông tin thật, vận tốc bị kéo theo một đoạn nội suy sai. Đây là giải thích phù hợp cơ chế cài đặt và dữ liệu, chưa phải phép tách riêng từng nguyên nhân. Sự kiện actor 13 cho thấy association đã có thể trôi sai trước ORU; replay không biết danh tính vật thật để sửa việc đó.

## 7. Metric

Ví dụ rõ ở C, **tuning normal, trung bình 4 seed**, giữ n_init=1 và tăng max_age từ 10 lên 40:

| max_age | MOTA | IDF1 | HOTA | FN | FP | IDSW |
|---|---:|---:|---:|---:|---:|---:|
| 10 | 0.6594 | 0.7290 | 0.6316 | 981.00 | 23.75 | 11.75 |
| 40 | 0.6558 | 0.7405 | 0.6311 | 959.75 | 47.50 | 21.50 |

IDF1 tăng 0.0115 trong khi MOTA giảm 0.0036. Giữ lâu giúp ghép đúng ID được thêm nhiều khung cho một số quỹ đạo, nhưng cũng tăng FP/IDSW. MOTA = `1 - (FN + FP + IDSW)/GT` nhạy với tổng lỗi phát hiện và số lần chuyển ID; IDF1 xét assignment danh tính trên toàn chuỗi, nên một ID đúng được kéo dài có thể tăng IDF1 dù tổng số lần đổi ID tăng ở các vật khác. HOTA cân bằng phát hiện và association trên nhiều ngưỡng, ở đây gần như không đổi và giảm 0.0005.

Không tính lại MOTA bằng tỷ số của các số trung bình trong bảng: runner tính metric từng seed rồi mới lấy trung bình. HOTA/IDF1 không phải phép biến đổi tuyến tính của IDSW, nên số lần đổi ID thấp nhất chưa chắc cho metric cao nhất.

## 8. Bonus · Observation-centric re-update

`oru_reupdate` qua cả hai test bonus, gồm đối chiếu toàn bộ trạng thái và covariance với giá trị cố định. ORU đã được bật ở cả D tuning lẫn lượt eval duy nhất. Snapshot đầu vào được sao chép, không sửa tại chỗ; mỗi bước nội suy đều gọi lại predict và Joseph update đã kiểm tra.

Thống kê bổ sung từ `analyze_av.py`, cấu hình **D oru, tuning normal, gộp 4 seed**:

| Gap từ lần update thật cuối (bước) | Số lần gọi ORU |
|---|---:|
| 2 | 1396 |
| 3 | 360 |
| 4 | 120 |
| 5 | 49 |
| 6 | 30 |
| 7 | 13 |
| 8 | 5 |
| 9 | 3 |
| 10 | 4 |
| 11 | 5 |
| **Tổng** | **1985** |

Gap trung bình là **2.5340 bước**, tương đương **0.2534 giây**; lớn nhất 11 bước, tương đương 1.1 giây giữa hai update. Có 1396/1985 lượt (70.3275%, tự tính từ histogram) chỉ gap=2, tức thiếu đúng **một** lần đo ở giữa hai update. Phần lớn ORU đang replay quãng rất ngắn, không phải hồi phục cả 7 giây xe buýt dừng. Gap=11 vẫn có thể được ghép vì ở khung hiện tại association chạy trước bước lifecycle xóa track khi thiếu update vượt max_age=10.

Không đồng nhất histogram này với `gap_steps` của diagnose: histogram đo quãng thiếu update của **track**, còn diagnose đo khoảng actor thật không được ghép đúng với đầu ra. Hai ví dụ ở mục 5 chỉ ra vì sao sự phân biệt này cần thiết. ORU không cung cấp lợi ích HOTA trong bộ seed này; kết quả không chứng minh ORU vô ích cho mọi kịch bản khác.

## 9. Tái lập và tệp nộp

Môi trường thực chạy: Python 3.13.13, NumPy 2.5.4, SciPy 1.18.1, pytest 9.2.0, Windows AMD64. `.venv` dùng `--system-site-packages` để tái sử dụng NumPy/pytest trên máy và cài SciPy còn thiếu. Playwright chỉ dùng chụp trình xem bằng Chrome cài sẵn, không tham gia tracker hoặc tính metric.

Các lệnh kiểm từ gốc repo (PowerShell):

```powershell
python -m venv --system-site-packages .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PYTHONUTF8 = "1"
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"
$env:OPENBLAS_NUM_THREADS = "1"
Set-Location src/av
..\..\.venv\Scripts\python.exe -m pytest -q tests
..\..\.venv\Scripts\python.exe verify.py --mssv 2A202603762 --rerun
```

`PYTEST_DISABLE_PLUGIN_AUTOLOAD` tránh plugin pytest bên ngoài lab đang thiếu dependency trên máy; các test given của repo vẫn chạy đầy đủ. Nhật ký [`results/runs.csv`](../../src/av/results/runs.csv) ghi dự đoán trước từng A/B/C/D, một lượt mỗi A/B/C, một D tuning và một `D --final`; mọi lượt dùng cùng solution SHA `a53023ac3c0f`. Verifier `--rerun` đối chiếu lại A–C, toàn bộ D tuning và D eval.

Chạy lại bằng chứng phụ từ gốc repo:

```powershell
.\.venv\Scripts\python.exe report/individual/analyze_av.py
```

Các tệp nộp gồm `solution.py`, `configs/D-oru.json`, `results.json`, các CSV A/B/C/D/D_tuning/runs/diagnose, báo cáo này và ảnh/bằng chứng kèm theo. HTML trình xem đã có trên máy nhưng được gitignore theo hướng dẫn. Không sửa tay kết quả để tăng metric hoặc bỏ các dấu vết chạy.

Kết quả kiểm cuối `verify.py --mssv 2A202603762 --rerun`:

```text
OK    pytest: 24 passed in 1.87s
OK    A tái lập khớp (12 cấu hình)
OK    B tái lập khớp (10 cấu hình)
OK    C tái lập khớp (9 cấu hình)
OK    D tái lập khớp: 1 lượt tuning và eval cấu hình chốt, normal/dense
Kết quả: 0 FAIL · 0 WARN · 18 OK
```

Đầu ra đầy đủ được lưu tại [`2A202603762_verify.txt`](2A202603762_verify.txt). Verifier xác nhận tệp given khớp bản gốc, MSSV/seed đúng, thứ tự dự đoán hợp lệ và cấu hình D khớp tuning với final.
