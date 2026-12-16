# Phân tích nguyên nhân mất Reward của v01

## Phạm vi và cách đo

Chạy trực tiếp `versions.v01.Controller` trên bốn kịch bản công khai, mỗi kịch bản 8.640 bước (30 ngày), với cấu hình gốc của repo này. Mỗi bước lấy `RewardInfo` và `RewardResponse` từ simulator, tính lại từng khoản phạt theo công thức `SetpointEnergyCarbonRegretFunction`, và đối chiếu tổng với reward trả về. Năng lượng lấy từ công suất thực tế nhân thời gian bước. Không dùng mã, tham số hay số liệu INT3405Ec để tạo số liệu v01.

Quy ước `loss = -reward` (càng nhỏ càng tốt). Các khoản cost/carbon điện được chia cho quạt, chiller, bơm theo tỉ lệ công suất điện ở từng bước. Đây là phân bổ kế toán, không phải tác động nhân quả của việc tắt riêng thiết bị. Các chỉ dấu vận hành ở dưới chỉ là tương quan; muốn lượng hóa mức tiết kiệm cần chạy phản thực nghiệm.

## 1. Reward loss theo thành phần

| Kịch bản | Tổng loss | Tiện nghi | Chi phí điện | Chi phí gas | Carbon | Sai số tái dựng lớn nhất/bước |
|---|---:|---:|---:|---:|---:|---:|
| `building_train_1/atlanta_2` | 90.493 | 37.979 (42.0%) | 18.275 (20.2%) | 7.419 (8.2%) | 26.819 (29.6%) | 2e-08 |
| `building_train_2/denver_8` | 156.482 | 54.800 (35.0%) | 16.379 (10.5%) | 21.350 (13.6%) | 63.953 (40.9%) | 2e-08 |
| `building_train_8/fairbanks_8` | 864.677 | 256.998 (29.7%) | 55.731 (6.4%) | 136.209 (15.8%) | 415.739 (48.1%) | 3.9e-08 |
| `building_train_4/phoenix_8` | 40.525 | 15.685 (38.7%) | 12.200 (30.1%) | 2.597 (6.4%) | 10.043 (24.8%) | 7.8e-09 |

## 2. Thiết bị (loss phân bổ / kWh)

| Kịch bản | Quạt | Chiller | Bơm | Gas |
|---|---:|---:|---:|---:|
| `building_train_1/atlanta_2` | 13.721 / 2013.5 | 8.637 / 1252.1 | 0.296 / 43.9 | 29.859 / 9251.3 |
| `building_train_2/denver_8` | 18.498 / 6307.7 | 1.081 / 355.5 | 0.739 / 253.9 | 81.364 / 55437.2 |
| `building_train_8/fairbanks_8` | 64.343 / 7226.8 | 0.000 / 0.0 | 4.608 / 517.4 | 538.728 / 124325.0 |
| `building_train_4/phoenix_8` | 10.254 / 2304.5 | 4.862 / 1073.7 | 0.088 / 20.4 | 9.637 / 4330.3 |

## 3. Loss theo thời điểm

`Trước comfort` là khi tín hiệu `comfort_mode_soon` bật nhưng `comfort_mode_now` chưa bật. `Giờ làm có người` và `giờ làm vắng` dùng occupancy thực từ `RewardResponse`. `Ngoài giờ` là phần còn lại. Bốn nhóm không chồng lấn.

| Kịch bản | Trước comfort | Giờ làm có người | Giờ làm vắng | Ngoài giờ |
|---|---:|---:|---:|---:|
| `building_train_1/atlanta_2` | 8.230 (9.1%; 264 bước) | 81.397 (89.9%; 3255 bước) | 0.109 (0.1%; 21 bước) | 0.757 (0.8%; 5100 bước) |
| `building_train_2/denver_8` | 20.340 (13.0%; 264 bước) | 103.259 (66.0%; 2945 bước) | 4.137 (2.6%; 331 bước) | 28.745 (18.4%; 5100 bước) |
| `building_train_8/fairbanks_8` | 52.017 (6.0%; 264 bước) | 540.882 (62.6%; 3099 bước) | 20.691 (2.4%; 177 bước) | 251.087 (29.0%; 5100 bước) |
| `building_train_4/phoenix_8` | 4.592 (11.3%; 264 bước) | 34.822 (85.9%; 3100 bước) | 0.844 (2.1%; 176 bước) | 0.267 (0.7%; 5100 bước) |

## 4. Dấu hiệu vận hành và mức độ tiện nghi

| Kịch bản | Chiller + gas cùng bước | Chiller + van reheat | AHU chạy ngoài giờ | AHU chạy khi giờ làm vắng | Người-bước ngoài dải nhiệt |
|---|---:|---:|---:|---:|---:|
| `building_train_1/atlanta_2` | 68 | 428 | 233 | 16 | 20.3% |
| `building_train_2/denver_8` | 155 | 493 | 3327 | 329 | 21.5% |
| `building_train_8/fairbanks_8` | 0 | 0 | 4630 | 176 | 72.5% |
| `building_train_4/phoenix_8` | 163 | 905 | 335 | 175 | 13.3% |

Chiller + gas cùng bước là dấu hiệu tiêu thụ hai nguồn năng lượng đồng thời. Chiller + van reheat cho biết có lệnh reheat khi chiller tiêu thụ điện. Hai số này không chứng minh chiller và reheat tác động cùng một AHU. `AHU chạy ngoài giờ`/`giờ làm vắng` là số bước, không phải số thiết bị. Tỉ lệ ngoài dải nhiệt được trọng số theo số người ở từng zone và bước.

## 5. Đối chiếu với INT3405Ec

Báo cáo tham chiếu là `loss_diagnosis_report.json` của INT3405Ec, chạy policy `SupervisoryHybridPolicy` trên chính bốn kịch bản và 8.640 bước. Đã kiểm tra `config.gin` của cả bốn kịch bản và toàn bộ cây `smart_buildings/smart_control` giữa hai repo giống nhau. Cột INT dưới đây chỉ dùng để so sánh sau khi đã tính độc lập v01.

| Kịch bản | v01 loss | INT loss | Chênh v01 − INT | Tiện nghi v01 / INT | Điện v01 / INT | Gas v01 / INT | Carbon v01 / INT |
|---|---:|---:|---:|---:|---:|---:|---:|
| `building_train_1/atlanta_2` | 90.493 | 22.584 | 67.909 | 37.979 / 0.117 | 18.275 / 7.360 | 7.419 / 3.311 | 26.819 / 11.795 |
| `building_train_2/denver_8` | 156.482 | 30.706 | 125.776 | 54.800 / 0.173 | 16.379 / 2.731 | 21.350 / 7.019 | 63.953 / 20.782 |
| `building_train_8/fairbanks_8` | 864.677 | 176.924 | 687.753 | 256.998 / 1.315 | 55.731 / 5.395 | 136.209 / 42.070 | 415.739 / 128.145 |
| `building_train_4/phoenix_8` | 40.525 | 9.763 | 30.762 | 15.685 / 0.039 | 12.200 / 4.542 | 2.597 / 1.091 | 10.043 / 4.091 |

Các bảng thời điểm không đối chiếu trực tiếp từng ô: INT dùng cửa sổ pre-conditioning và trạng thái `leaving` riêng của policy đó, còn v01 dùng `comfort_mode_soon` và occupancy thực. Các chỉ số `_sense()`, `HOT_WATER_BOOST` và night flush của báo cáo INT là cơ chế riêng của policy kia; v01 không có các biến và chức năng ấy. Vì vậy không gán các khoản loss đó cho v01.

## Nguyên nhân nổi bật và thứ tự ưu tiên

1. **Giữ nhiệt zone chưa tốt trong giờ có người.** Phạt tiện nghi của v01 chiếm 29,7–42,0% tổng loss và cao hơn INT trên cả bốn kịch bản. Tỉ lệ người-bước ở ngoài dải nhiệt là 20,3% (Atlanta), 21,5% (Denver), 72,5% (Fairbanks) và 13,3% (Phoenix). Đây là khoản phạt đo trực tiếp, không phải suy đoán từ mức tiêu thụ. Với Fairbanks, v01 dùng 124.325 kWh gas nhưng vẫn mất 256,998 điểm tiện nghi; thêm năng lượng một mình chưa giải quyết đúng điều khiển vùng.

2. **Sưởi quá nhiều ngoài giờ ở khí hậu lạnh.** Denver mất 28,745 điểm ngoài giờ, Fairbanks mất 251,087 điểm, lần lượt 18,4% và 29,0% tổng loss. AHU chạy trong 3.327/5.100 và 4.630/5.100 bước ngoài giờ. Trong mã v01, nhu cầu nhiệt vẫn được tính theo dải eco khi `comfort_mode_now` tắt; khi vượt ngưỡng, AHU và bơm vẫn bật. Đây là cơ chế hợp lý giải thích hoạt động dài ngoài giờ. Cần thử lại với điều kiện tắt/bật hoặc dải eco khác để xác định lượng loss có thể giảm mà không làm xấu tiện nghi sáng hôm sau.

3. **Điện của quạt và chiller là khoản lớn ở Atlanta/Phoenix.** Phân bổ loss điện + carbon cho quạt/chiller là 22,358 điểm ở Atlanta và 15,116 điểm ở Phoenix. v01 đặt áp suất dương khi AHU chạy và mở damper tối thiểu theo nhu cầu; điều này giúp giải thích tiêu thụ quạt, nhưng bảng trên chưa chứng minh thay một ngưỡng áp suất sẽ tiết kiệm đúng các số điểm ấy. Chiller và van reheat cùng hoạt động ở 428, 493 và 905 bước tại Atlanta, Denver và Phoenix; nên kiểm tra xung đột theo từng AHU trước khi sửa chính sách.

4. **Chuẩn bị trước giờ làm còn ngắn.** `comfort_mode_soon` của môi trường chỉ nhìn trước 60 phút, nên v01 có 264 bước “trước comfort” trong 30 ngày, trong khi báo cáo INT ghi 792 bước pre-conditioning theo cửa sổ riêng. Điều này có thể góp phần vào phạt tiện nghi đầu ngày, nhưng chưa có phân rã theo giờ đủ để quy lượng ảnh hưởng. Đây là giả thuyết cần kiểm tra sau hai mục trên.

## Tái lập

Trong thư mục gốc repo, chạy với môi trường Python có dependencies của `pyproject.toml`:

```bash
python research/diagnose_v01.py building_train_1/atlanta_2 --repo . --output research/atlanta.json
```

Đổi tên kịch bản và đầu ra cho ba trường hợp còn lại. Kết quả tổng hợp đã lưu trong `v01_loss_diagnosis.json`. Chương trình khẳng định mỗi bước có sai số tái dựng reward không quá `1e-6`.
