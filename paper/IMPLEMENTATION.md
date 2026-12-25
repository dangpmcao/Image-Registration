# Đối chiếu implementation với hai paper

- **Rueckert**: Rueckert et al., "Nonrigid Registration Using Free-Form Deformations", IEEE TMI 1999 ([doi:10.1109/42.796284](https://doi.org/10.1109/42.796284)). Code: [b-spline/rueckert.py](../b-spline/rueckert.py).
- **DLIR**: de Vos et al., "A deep learning framework for unsupervised affine and deformable image registration", MedIA 2019 ([arXiv:1809.06130](https://arxiv.org/abs/1809.06130)). Code: [cnn/devos.py](../cnn/devos.py), [cnn/dlir_training.py](../cnn/dlir_training.py), [cnn/dlir_data.py](../cnn/dlir_data.py).

Tham số benchmark của từng dataset nằm ở [experiments/protocol.py](../experiments/protocol.py).

## Quy ước chung

- Mảng và trường dịch chuyển theo thứ tự `(z, y, x)`. Hai paper viết `x × y × z`.
- Trường là *pull field* trên lưới ảnh fixed, đơn vị voxel: `warped(p) = moving(p + u(p))`.
- Bending energy tính bằng mm, không tính bằng voxel.
- Ảnh warp bằng nội suy tuyến tính, nhãn bằng nearest neighbor (giống DLIR mục 5.1).

## Rueckert 1999

| Thành phần | Paper | Code |
|---|---|---|
| Biến đổi | Affine 12 tham số + FFD B-spline bậc ba | Giống |
| Độ tương đồng | NMI `(H(A)+H(B))/H(A,B)` từ joint histogram | Giống; histogram 32 bin, cửa sổ Parzen tam giác để có gradient |
| Điều chuẩn | Bending energy, λ = 0.01 chọn bằng thực nghiệm | Giống, `bending_weight=0.01`; chỉ phạt phần FFD |
| Đa phân giải | Một lưới điều khiển, khoảng cách giảm một nửa mỗi mức, cùng với độ phân giải ảnh | Giống, chia lưới B-spline chính xác (`subdivide_lattice`) |
| Thứ tự tối ưu | Affine trước, FFD sau | Giống |
| Tối ưu | Gradient descent, bước cố định theo hướng gradient, dừng khi gradient đủ nhỏ | Gradient descent chuẩn hóa có backtracking; dừng khi cost không giảm thêm |
| Khoảng cách điều khiển | 20, 15, 10 mm (dùng 10 mm cho bệnh nhân) | 10 mm với đa số ảnh 3D; 4–8 mm cho MNIST, OASIS và Sunnybrook 2D |
| Vùng tính | ROI chữ nhật vẽ tay quanh từng bên vú | Mask foreground hoặc mask phổi; `run_demo.py` có `--roi` |

**Khác biệt đáng chú ý**

- **Chuẩn hóa bước FFD.** Benchmark dùng `ffd_norm="max"`: control point dịch nhiều nhất đi đúng `ffd_step_mm`. Chuẩn L2 trên cả lưới làm bước quá nhỏ khi lưới dày, nên tối ưu dừng sớm.
- **Giới hạn độ phân giải.** `max_dim` (thường là 128) thu nhỏ ảnh khi tối ưu; trường cuối được tính lại trên lưới gốc.
- **Gradient** lấy bằng autograd của PyTorch.

## DLIR (de Vos 2019)

| Thành phần | Paper | Code |
|---|---|---|
| Mạng affine | Hai nhánh chung trọng số, global average pooling, ra 12 tham số | Giống; độ rộng lớp ẩn (128) do mình chọn |
| Giới hạn affine | Xoay và shear trong ±π, scale 0.5–1.5, tịnh tiến tự do | Giống |
| Mạng deformable | Fully convolutional, số lớp downsampling theo khoảng cách lưới, thêm hai conv 3×3×3 rồi hai conv 1×1×1 | Giống |
| Trường dày | B-spline bậc ba qua transposed convolution | Nội suy B-spline với kernel cố định ([cnn/bspline.py](../cnn/bspline.py)) |
| Nhiều tầng | Train tuần tự, đóng băng tầng trước | Giống; các trường được hợp thành, mỗi lần chỉ warp ảnh gốc một lần |
| Loss | `-NCC + 0.05 × bending`; affine không có bending | Giống; IXI là ngoại lệ (bên dưới) |
| Khởi tạo, optimizer | Glorot uniform, Adam | Giống; learning rate 1e-4 do mình chọn vì paper không ghi |
| Mini-batch | Theo tầng: 16/8 (tim), 16/8/4/2 (CT ngực) | Preset paper giống; benchmark dùng 8 hoặc nhỏ hơn. Batch được cộng dồn gradient từng cặp vì ảnh khác kích thước |
| Số vòng lặp | 10,000 mỗi tầng (tim) | Benchmark: 1,500–9,000 mỗi tầng tùy dataset |

**Preset theo paper**

- `sunnybrook-single`, `sunnybrook-multi`: Table 1, lưới 8 × 1.25 × 1.25 mm `(z, y, x)`, 3 fold (30 ca train, 15 ca test), xoay 90° và crop tối đa 16 voxel.
- `chest-ct`: Table 3, affine 8 mm rồi ba tầng deformable (lưới 64, 32, 16 mm), HU từ −1000 đến 3095, strided convolution, crop 32 mm.

**Thay đổi riêng cho benchmark**

- **Ảnh 2D** xếp thành ba lát giống nhau và khóa chuyển động theo z.
- **IXI (T1↔T2)** dùng loss NMI thay NCC vì khác phương thức. Bending là 5.0, vì 0.05 và 0.5 làm gập 8% và 6.5% voxel.
- **LungCT** (`chest-ct-lung`) chỉ cho mạng thấy vùng phổi, bỏ tầng affine và khởi tạo từ model NLST. Với cả ảnh, NCC bị đường viền cơ thể chi phối và TRE tăng từ 11 lên 24 mm (đo trên vài cặp).
- **AbdomenCTCT** train trên mọi cặp có thứ tự của ảnh train.

## Giới hạn tái lập

- Không tái lập số liệu của hai paper. Dataset, cách chia và số vòng lặp đều khác.
- Paper Rueckert dùng MRI vú của tình nguyện viên và bệnh nhân riêng; ở đây dùng TCIA Breast-MRI-NACT-Pilot.
- Learn2Reg NLST2023 là ảnh cùng bệnh nhân. Thí nghiệm NLST của de Vos là giữa các bệnh nhân, đánh giá bằng động mạch chủ và 10 landmark.
- DIR-Lab 4D-CT (de Vos mục 8) chưa có adapter.
- Sunnybrook 3D trong benchmark chỉ chạy fold 1, không đủ ba fold. Validation loss của preset này lấy từ ca train.
- Paper DLIR so với SimpleElastix. Ở đây so với bản cài đặt Rueckert của repo.
- Vài thiết lập DLIR (LungCT, IXI) được sửa sau khi xem kết quả trên chính tập đánh giá, nên số của hai dataset đó có thể lạc quan.
