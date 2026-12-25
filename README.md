# Image Registration: Rueckert 1999 và DLIR trên 11 bộ dữ liệu y tế

Đăng ký ảnh (image registration) là tìm phép biến dạng đưa ảnh *moving* khớp lên ảnh *fixed*. Repo này cài đặt và so sánh hai phương pháp:

- **Rueckert 1999**: B-spline free-form deformation, tối ưu lại từ đầu cho từng cặp ảnh.
- **DLIR (de Vos 2019)**: mạng CNN train một lần không cần nhãn, sau đó dự đoán biến dạng ngay cho cặp mới.

Cả hai chạy trên cùng các cặp ảnh của 11 bộ dữ liệu. Tham số được chỉnh cho từng bộ, nên đây **không phải bản tái lập số liệu gốc** của hai paper; xem [paper/IMPLEMENTATION.md](paper/IMPLEMENTATION.md).

**Mục lục:** [Kết quả](#kết-quả) · [Cài đặt](#1-cài-đặt) · [Tải dữ liệu](#2-tải-dữ-liệu) · [Dùng checkpoint](#3-dùng-checkpoint-dlir) · [Web demo](#4-chạy-web-demo) · [Train lại](#5-train-lại-từ-đầu) · [Lỗi thường gặp](#lỗi-thường-gặp)

## Kết quả

Trung bình trên các cặp đánh giá. In đậm là phương pháp có trung bình tốt hơn; R là Rueckert, D là DLIR.

| Dataset | Số cặp | Chỉ số | Trước | Rueckert | DLIR | DLIR thắng | Gập % (R / D) | Thời gian mỗi cặp (R / D) |
|---|---|---|---|---|---|---|---|---|
| MNIST (dịch chuyển tổng hợp) | 100 | Sai số trường, mm ↓ | 2.46 | 0.96 | **0.38** | 49/100 | 0.00 / 0.00 | 1.3 s / 9 ms |
| Sunnybrook 2D | 40 | Dice ↑ | 0.882 | 0.950 | **0.958** | 25/40 | 0.00 / 0.01 | 23.5 s / 14 ms |
| ACDC | 23 | Dice ↑ | 0.586 | 0.714 | **0.801** | 20/23 | 0.00 / 0.08 | 10.3 s / 25 ms |
| Sunnybrook 3D | 15 | Dice ↑ | 0.698 | 0.846 | **0.883** | 7/15 | 0.00 / 0.02 | 12.8 s / 28 ms |
| OASIS 2D | 31 | Dice ↑ | 0.548 | **0.725** | 0.658 | 0/31 | 2.02 / 0.55 | 11.6 s / 13 ms |
| OASIS 3D | 19 | Dice ↑ | 0.572 | **0.772** | 0.669 | 0/19 | 1.90 / 0.02 | 84.8 s / 32 ms |
| LungCT | 9 | TRE, mm ↓ | 11.18 | **4.59** | 10.78 | 0/9 | 0.14 / 0.07 | 143.8 s / 62 ms |
| NLST2023 | 30 | TRE, mm ↓ | 9.09 | **2.10** | 5.82 | 2/30 | 0.05 / 0.05 | 149.5 s / 54 ms |
| AbdomenCTCT | 45 | Dice ↑ | 0.252 | **0.367** | 0.238 | 1/45 | 2.19 / 5.57 | 66.4 s / 26 ms |
| IXI (T1↔T2) | 40 | NMI ↑ | 1.086 | **1.116** | 1.094 | 0/40 | 0.26 / 0.00 | 102.4 s / 40 ms |
| Breast DCE-MRI | 10 | NCC ↑ | 0.845 | **0.915** | 0.890 | 1/10 | 0.20 / 0.73 | 37.7 s / 52 ms |

- **DLIR có trung bình tốt hơn trên ảnh tim và MNIST**, rõ nhất là ACDC. Trên MNIST và Sunnybrook 3D nó chỉ thắng khoảng một nửa số cặp, nên hai kết quả này không cho thấy DLIR vượt trội.
- **Rueckert tốt hơn trên bảy bộ còn lại** (não, phổi, bụng, vú).
- **DLIR nhanh hơn nhiều khi áp dụng**: vài chục mili giây trên GPU, còn Rueckert mất 1–150 giây trên CPU. Thời gian DLIR chưa tính lúc train.
- **DLIR thất bại trên AbdomenCTCT** (Dice thấp hơn cả khi chưa đăng ký) và gần như không cải thiện LungCT, nơi chỉ có 17 cặp train.

Khi đọc bảng này cần lưu ý:

- IXI và Breast không có nhãn hay landmark nên chỉ đo độ tương đồng ảnh. Trên IXI, Rueckert còn tối ưu trực tiếp NMI.
- LungCT có 10 cặp, một cặp không có landmark nên không tính TRE.
- Vài thiết lập DLIR của LungCT và IXI được sửa sau khi xem kết quả trên chính tập đánh giá, nên số có thể lạc quan.
- Chưa kiểm định thống kê.

## 1. Cài đặt

Cần Python 3 (đã chạy với 3.12 và 3.14). Không bắt buộc có GPU để dùng checkpoint và demo; chỉ cần GPU khi train DLIR. Nên có 16 GB RAM cho các bộ CT.

```bash
git clone https://github.com/dangpmcao/Image-Registration.git
cd Image-Registration
python -m venv .venv
```

Kích hoạt môi trường rồi cài thư viện:

```bash
source .venv/bin/activate          # Linux, macOS
.venv\Scripts\activate             # Windows (PowerShell hoặc CMD)

python -m pip install -r requirements.txt
```

Nếu muốn dùng GPU, cài bản PyTorch CUDA theo [hướng dẫn trên pytorch.org](https://pytorch.org/get-started/locally/).

Kiểm tra cài đặt (chưa cần dữ liệu):

```bash
python -m unittest discover -s tests
```

**Mọi lệnh bên dưới đều chạy từ thư mục repo.**

## 2. Tải dữ liệu

Dữ liệu nằm trong thư mục `dataset/` **bên cạnh** thư mục repo:

```text
thư-mục-của-bạn/
├── Image-Registration/     # repo này
└── dataset/                # script tự tạo
    ├── mnist/
    ├── acdc/
    └── ...
```

Không cần tải hết. **Nên bắt đầu với `mnist` và `acdc`** (khoảng 180 MB), đủ để thử mọi bước bên dưới:

```bash
bash scripts/download_datasets.sh mnist acdc
```

Trên Windows, chạy lệnh này trong **Git Bash**. Script bỏ qua bộ đã tải xong và tải tiếp phần dang dở, nên chạy lại lúc nào cũng được. Tải tất cả bằng `bash scripts/download_datasets.sh all`.

| Tên để tải | Dùng cho dataset | Nội dung | Dung lượng |
|---|---|---|---|
| `mnist` | `mnist` | Chữ số | 12 MB |
| `oasis_2d` | `oasis_2d` | MRI não, lát 2D | 27 MB |
| `acdc` | `acdc` | MRI tim | 170 MB |
| `lungct` | `lungct` | CT phổi hít vào/thở ra | 0.5 GB |
| `sunnybrook` | `sunnybrook`, `sunnybrook_2d` | MRI tim | 0.9 GB |
| `abdomenctct` | `abdomenctct` | CT bụng | 1.1 GB |
| `oasis_3d` | `oasis_3d` | MRI não 3D | 1.4 GB |
| `tcia_breast_nact` | `tcia_breast_nact` | MRI vú | 2.6 GB |
| `ixi` | `ixi` | MRI não T1 và T2 | 8 GB |
| `nlst2023` | `nlst2023` | CT phổi | 11.7 GB |

Không bộ nào cần tài khoản để tải. Đây là dữ liệu y tế công khai nhưng mỗi bộ có điều khoản sử dụng riêng; hãy đọc trên trang nguồn và không đăng lại ảnh. Link nguồn và cách tải bằng tay nằm ở [data/download.md](data/download.md).

## 3. Dùng checkpoint DLIR

File `dlir_checkpoints.tar.gz` **được gửi riêng**, không nằm trong repo. Nó chứa 11 model đã train, mỗi dataset một model. Có nó thì không cần train lại.

**Bước 1.** Đặt file vào thư mục repo rồi giải nén vào `results/`:

```bash
mkdir results
tar -xzf dlir_checkpoints.tar.gz -C results
```

Lệnh này dùng được trên Linux, macOS, Git Bash và PowerShell. Nếu `results` đã có thì bỏ qua lệnh đầu. Kết quả phải có dạng:

```text
results/
├── acdc/dlir/final/best.pt
├── mnist/dlir/final/best.pt
└── ...                         # tổng cộng 11 dataset
```

Mỗi thư mục còn có `config.json` (cấu hình train) và `history.jsonl` (loss theo từng bước).

**Bước 2.** Chạy thử một cặp ảnh:

```bash
python run_demo.py --dataset acdc --method dlir --split test --checkpoint results/acdc/dlir/final/best.pt
```

Lệnh in ra các chỉ số và lưu vào `results/acdc/dlir/test_seed42/`: `preview.png` (ảnh trước và sau), `metrics.json`, `field.npz` (trường biến dạng). Đổi cặp bằng `--pair-index 1`. Lệnh tự dùng GPU nếu có.

**Bước 3.** Đánh giá trên cả tập, luôn thêm `--run-name final`:

```bash
python -m experiments.benchmark --method dlir --datasets acdc --run-name final --device cpu
python scripts/summarize.py
```

Dice của DLIR trên ACDC phải xấp xỉ 0.801 như trong bảng; cột Rueckert trống nếu bạn chưa chạy nó. Có GPU thì đổi thành `--device cuda`.

Checkpoint chỉ dùng cho đúng dataset đã train nó. Để dùng ảnh của bạn, cần viết thêm loader trong `data/` và nên train lại.

## 4. Chạy web demo

Web demo đặt hai phương pháp cạnh nhau: bảng điểm của các dataset, và từng cặp ảnh với lưới biến dạng. Repo không kèm ảnh vì điều khoản dữ liệu, nên bạn tạo kết quả trên máy mình trước. Cần làm xong mục 2 và 3.

**Bước 1.** Chạy hai phương pháp trên 6 cặp đầu của mỗi dataset đã tải:

```bash
python -m experiments.benchmark --method rueckert --datasets mnist acdc --max-pairs 6
python -m experiments.benchmark --method dlir --datasets mnist acdc --max-pairs 6 --run-name final --device cpu
```

**Bước 2.** Xuất dữ liệu và mở demo:

```bash
python -m demo.export
python -m demo.serve
```

Trình duyệt mở http://127.0.0.1:8000. Bấm `Ctrl+C` trong terminal để tắt. Nếu cổng 8000 đang bận, thêm `--port 8080`.

- **Thêm dataset:** tải thêm dữ liệu, thêm tên vào `--datasets` rồi chạy lại cả hai bước. Cặp đã chạy được bỏ qua. Dataset chưa chạy hiện là "Not scored yet".
- **Chỉ 6 cặp nên điểm khác bảng ở trên.** Bỏ `--max-pairs 6` để chạy cả tập.
- **Thời gian:** trên CPU laptop, Rueckert mất khoảng 7 giây mỗi cặp MNIST và 30–45 giây mỗi cặp ACDC; các bộ 3D lớn mất vài phút mỗi cặp. DLIR mất khoảng 1 giây với hai bộ này.

Trong mục **Inspect a pair** có bốn kiểu xem:

| Kiểu xem | Ý nghĩa |
|---|---|
| Images | Ảnh sau khi đăng ký |
| Difference to fixed | Chỗ còn lệch so với ảnh fixed, càng sáng càng lệch |
| Checkerboard | Ghép xen kẽ hai ảnh để xem đường biên có khớp không |
| Volume change | Vùng co, giãn; màu đỏ là chỗ bị gập (không hợp lý về giải phẫu) |

## 5. Train lại từ đầu

Cần GPU NVIDIA và bản PyTorch CUDA. Train một dataset rồi đánh giá:

```bash
python train.py --architecture dlir --dataset acdc --preset auto --run-name bench --device cuda --cache-dir results/cache
python -m experiments.benchmark --method dlir --datasets acdc --run-name bench --device cuda --overwrite
```

`--preset auto` lấy cấu hình của từng dataset trong [experiments/protocol.py](experiments/protocol.py). Nếu bị ngắt, chạy lại lệnh train với `--resume`. Riêng `lungct` khởi tạo từ model `nlst2023`, nên phải train `nlst2023` với `--run-name bench` trước.

Chạy cả hai phương pháp trên nhiều dataset (Linux hoặc Git Bash); các tùy chọn ghi ở đầu script:

```bash
DATASETS="mnist acdc" bash scripts/run_benchmark.sh
```

Preset theo đúng thiết lập trong paper DLIR (Sunnybrook, ba fold):

```bash
python train.py --architecture dlir --dataset sunnybrook --preset sunnybrook-multi --fold 1 --run-name multi_fold1 --steps-per-stage 10000 --device cuda
```

## Cấu trúc repo

```text
b-spline/       Rueckert (affine + NMI + FFD) và baseline FFD đơn giản
cnn/            DLIR nhiều tầng, loss, vòng lặp train; baseline CNN một tầng
data/           Loader từng dataset, chia tập, hình học, chỉ số đánh giá
experiments/    Cấu hình từng dataset và chương trình benchmark
demo/           Lệnh chạy một cặp, xuất dữ liệu, web demo
scripts/        Tải dữ liệu, chạy benchmark, in bảng tổng hợp
paper/          Đối chiếu code với hai paper
tests/          Test thuật toán, không cần dữ liệu
results/        Sinh ra khi chạy, không commit
```

Mọi lệnh đều có `--help`. `run_demo.py` còn chạy được Rueckert trên ảnh 3D (`--method rueckert`) và hai baseline (`--method b-spline`, `--method cnn`).

## Lỗi thường gặp

| Lỗi | Cách xử lý |
|---|---|
| `Dataset is absent: ...` | Chưa tải dataset đó, hoặc `dataset/` không nằm cạnh thư mục repo |
| `skipped: no checkpoint at ...` | Thiếu `--run-name final`, hoặc giải nén checkpoint sai chỗ |
| `No demo data yet` | Chạy `python -m demo.export` trước |
| Chạy lại mà kết quả không đổi | Cặp đã có kết quả được bỏ qua; thêm `--overwrite` |
| `CUDA requested but unavailable` | Dùng `--device cpu`, hoặc cài bản PyTorch CUDA |
| Windows: `An Application Control policy has blocked this file` | Smart App Control chặn PyTorch. Thử lại, hoặc dùng một bản cài Python hay máy khác |
| Windows: không chạy được lệnh `bash` | Cài [Git for Windows](https://git-scm.com/download/win) và chạy lệnh trong Git Bash |

## Tài liệu tham khảo

1. D. Rueckert et al., "Nonrigid registration using free-form deformations: application to breast MR images", *IEEE TMI*, 1999. [doi:10.1109/42.796284](https://doi.org/10.1109/42.796284)
2. B. D. de Vos et al., "A deep learning framework for unsupervised affine and deformable image registration", *Medical Image Analysis*, 2019. [arXiv:1809.06130](https://arxiv.org/abs/1809.06130)
