# Kết quả giao thức đánh giá chung trên Atlanta

Đã hoàn thành 12/12 lượt mô phỏng trên `building_train_1/atlanta_2`, mỗi lượt đủ 8.641 bước cách nhau 5 phút. Môi trường và bộ điều khiển được khởi tạo lại trước mỗi lượt. Sai lệch lớn nhất giữa tổng ba khoản phạt và phần thưởng đổi dấu là 5.960e-08 điểm mỗi bước.

Từng cột là trung bình trên toàn bộ lượt chạy, kể cả giai đoạn thích nghi ban đầu, rồi nhân 1.000. Mốc `pid_water` cũng là phiên bản `v00`. Các phép so sánh chỉ áp dụng cho kịch bản Atlanta này.

## Các phiên bản

| Phương pháp | Phiên bản | Tiện nghi ↓ | Chi phí năng lượng ↓ | Carbon ↓ | Phần thưởng TB ↑ |
|---|---|---:|---:|---:|---:|
| Mốc starter kit | pid_water (v00) | 19,4954 | 2,1622 | 1,7655 | −23,4231 |
| Cân bằng nhiệt | v01 | 4,0548 | 2,9764 | 3,1028 | −10,1340 |
| Cân bằng nhiệt | v02 | 0,0455 | 1,2019 | 1,3392 | −2,5865 |
| Cân bằng nhiệt | v03 | 0,0419 | 1,2250 | 1,3456 | −2,6126 |
| Cân bằng nhiệt | v04 | 0,0461 | 1,2017 | 1,3441 | −2,5919 |
| Cân bằng nhiệt | v05 | 0,0421 | 1,2193 | 1,3466 | −2,6080 |
| Thích nghi theo lịch | Wu | 0,1979 | 1,3092 | 1,4378 | −2,9450 |
| Thích nghi theo lịch | CtrlW | 25,5271 | 0,8031 | 1,0907 | −27,4209 |
| Thích nghi theo lịch | CtrlW5-278 | 24,6517 | 0,8036 | 1,1244 | −26,5796 |
| Thích nghi theo lịch | CtrlX | 91,6276 | 0,2427 | 0,3994 | −92,2697 |
| Nhận dạng nhiệt theo vùng | Zonal v15 | 0,0030 | 1,4470 | 1,6989 | −3,1489 |
| Nhận dạng nhiệt theo vùng | Zonal v16 | 0,0051 | 1,4307 | 1,6623 | −3,0981 |

## Bản chốt của mỗi phương pháp và mốc chung

| Phương pháp | Phiên bản | Tiện nghi ↓ | Chi phí năng lượng ↓ | Carbon ↓ | Phần thưởng TB ↑ |
|---|---|---:|---:|---:|---:|
| Mốc starter kit | pid_water (v00) | 19,4954 | 2,1622 | 1,7655 | −23,4231 |
| Cân bằng nhiệt | v05 | 0,0421 | 1,2193 | 1,3466 | −2,6080 |
| Thích nghi theo lịch | CtrlX | 91,6276 | 0,2427 | 0,3994 | −92,2697 |
| Nhận dạng nhiệt theo vùng | Zonal v16 | 0,0051 | 1,4307 | 1,6623 | −3,0981 |

Trong ba bản chốt, **v05** có phần thưởng trung bình cao nhất và giảm **88,87%** tổng phạt so với `pid_water`.

## Thay đổi giữa các phiên bản

- v01 → v05 có tổng phạt giảm 74,27%. Mức giảm của phạt tiện nghi, chi phí năng lượng và carbon lần lượt là 4,0127, 1,7571, 1,7562 theo đơn vị trong bảng. Giá trị âm cho biết phạt tăng.
- Wu → CtrlX có tổng phạt tăng 3033,09%. Mức giảm của phạt tiện nghi, chi phí năng lượng và carbon lần lượt là −91,4296, 1,0665, 1,0384 theo đơn vị trong bảng. Giá trị âm cho biết phạt tăng.
- Zonal v15 → Zonal v16 có tổng phạt giảm 1,61%. Mức giảm của phạt tiện nghi, chi phí năng lượng và carbon lần lượt là −0,0021, 0,0163, 0,0366 theo đơn vị trong bảng. Giá trị âm cho biết phạt tăng.
- Phiên bản đạt điểm cao nhất trong v01–v05 là **v02**.

## Tín hiệu số người của phương pháp thích nghi theo lịch

CtrlW, CtrlW5-278 và CtrlX dùng chung phép thử có người, so sánh `num_occupants` với 0,5 trên thang số người thô. Atlanta có 39 vùng, mỗi vùng tối đa 2 người. Với hệ số 125, tín hiệu mô phỏng `(n − 125)/126` tối đa khoảng −0,373, nên phép thử luôn báo trống. Phạt tiện nghi chiếm **99,3%** tổng phạt CtrlX ở cấu hình đã đặc tả. Điểm này phản ánh cả độ nhạy của mã công bố với cách mã hóa quan sát trong giao thức chung. [Phép thử trong CtrlW](https://github.com/MorS1337/sb26-stop-heating/blob/197f2493f8dd8a78712036af203cf570d9fbb5c0/policies/ctrl_w.py#L279-L296) · [Nhánh sử dụng trong CtrlX](https://github.com/MorS1337/sb26-stop-heating/blob/197f2493f8dd8a78712036af203cf570d9fbb5c0/policies/ctrl_x.py#L351-L367)


## Đối chiếu nhật ký Kaggle gateway

| Phiên bản | Tiện nghi ↓ | Chi phí năng lượng ↓ | Carbon ↓ | Phần thưởng TB Kaggle ↑ | Phần thưởng TB offline ↑ | Chênh lệch offline − Kaggle |
|---|---:|---:|---:|---:|---:|---:|
| v01 | — | — | — | −2,7414 | −10,1340 | −7,3926 |
| v03 | — | — | — | −2,6768 | −2,6126 | 0,0642 |
| v05 | — | — | — | −2,5888 | −2,6080 | −0,0191 |

Các cột điểm đều dùng đơn vị ×1.000. Phần thưởng Kaggle được tính lại từ tổng đầy đủ chữ số do người dùng cung cấp. Dấu gạch biểu thị cột chưa có dữ liệu. Bảng xếp hạng ba bản chốt dùng các lượt offline cùng cấu hình. [Chat thiết kế giao thức](codex://threads/01a26a00-0802-7880-8401-15d086be3c9f)

## Cấu hình và dữ liệu

- Simulator dùng cùng mã nguồn, cấu hình Atlanta và mốc bắt đầu 06:00 ngày 05/03/2023 theo đồng hồ mô phỏng. Seed đối lưu là 3187, seed lịch hiện diện là 3188 và hệ số chuẩn hóa số người là 125.
- Phạt tiện nghi là −0,6 lần `normalized_productivity_regret`. Phạt chi phí năng lượng và carbon đều lấy 0,2 lần giá trị chuẩn hóa tương ứng.
- `results.csv` chứa các số đo offline đầy đủ chữ số. `kaggle_reference.csv` chứa số đọc lại từ nhật ký.
- v04 dùng lớp `PulseController` được cập nhật trong kho nhóm trước khi chạy v04.
- `runs/` chứa dữ liệu từng bước dạng CSV nén và thông số, checksum, sai số kiểm tra từng lượt. `protocol.json` ghi nguồn và mã SHA-256 của các tệp bộ điều khiển.
- CtrlW và CtrlW5-278 dùng thiết lập từ lượt công bố trên simulator shipped. CtrlX dùng tham số mặc định trong kho tác giả. [Kho Morev](https://github.com/MorS1337/sb26-stop-heating/tree/197f2493f8dd8a78712036af203cf570d9fbb5c0)
- Zonal v15 dùng mã cố định `zonal_v14f.py` với tham số `V15_PARAMS.json`. Zonal v16 dùng `zonal_v16f.py` với tham số `V16_PARAMS.json`. [Kho Cengil](https://github.com/abdullahcengil/training-free-hvac-sb26/tree/8b0199b7d740f0bf8d9f96523c62676c12d8eef7)
- Wu dùng phiên bản CPU A alpha 0,75 và hai bộ trọng số đã được đối chiếu SHA-256 với notebook gốc. [Notebook Wu](https://www.kaggle.com/code/danielwuu/cpu-a-alpha075-control-20261022)
