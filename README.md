# Image Registration

Đăng ký ảnh biến dạng bằng B-spline tối ưu cho từng cặp và CNN dự đoán phép biến đổi.
Hai phương pháp theo paper được gọi riêng: **Rueckert 1999** và **DLIR của de Vos**.
Baseline 2D/3D cũ vẫn giữ nguyên cách gọi để so sánh và ablation.

Đối chiếu thuật toán, các lựa chọn số học và giới hạn tái lập nằm trong
[paper/IMPLEMENTATION.md](paper/IMPLEMENTATION.md), dựa trên hai PDF gốc trong `paper/`.

## Kết quả

Trung bình trên các cặp đánh giá của mỗi dataset. In đậm là phương pháp có trung bình tốt hơn.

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

- **DLIR có trung bình tốt hơn trên ảnh tim và MNIST.** Rõ nhất là ACDC. Trên MNIST và Sunnybrook 3D nó chỉ thắng khoảng một nửa số cặp, nên hai kết quả này không cho thấy DLIR vượt trội.
- **Rueckert tốt hơn trên bảy dataset còn lại** (não, phổi, bụng, vú).
- **DLIR nhanh hơn nhiều khi áp dụng**: vài chục mili giây trên GPU, còn Rueckert mất 1–150 giây trên CPU. Thời gian DLIR chưa tính lúc train.
- **DLIR thất bại trên AbdomenCTCT**: Dice thấp hơn cả khi chưa đăng ký và 5.57% voxel bị gập.
- **DLIR gần như không cải thiện LungCT** (chỉ có 17 cặp train).

Khi đọc bảng này cần lưu ý:

- IXI và Breast chỉ có độ tương đồng ảnh (NMI, NCC), không có nhãn hay landmark. Trên IXI, Rueckert còn tối ưu trực tiếp NMI.
- LungCT có 10 cặp, một cặp không có landmark nên không tính TRE.
- Vài thiết lập DLIR của LungCT và IXI được sửa sau khi xem kết quả trên chính tập đánh giá.
- Chưa kiểm định thống kê. Các cặp AbdomenCTCT dùng chung ảnh nên không độc lập.

In lại bảng số: `python scripts/summarize.py ../benchmark`.

## Cấu trúc

```text
Image-Registration/
├── b-spline/       # Rueckert affine + NMI + FFD; baseline FFD 2D/3D
├── cnn/            # DLIR nhiều tầng, spline interpolation, data protocol, train; baseline
├── data/           # Loader, chia tập, hình học, đánh giá, download.md
├── demo/           # CLI đăng ký một cặp; web demo so sánh hai phương pháp
├── experiments/    # Protocol và benchmark hai phương pháp trên 11 dataset
├── paper/          # Hai PDF gốc và đối chiếu implementation
├── scripts/        # Chạy benchmark, bảng tổng hợp, đóng gói checkpoint; slurm/
├── tests/          # Kiểm tra thuật toán, gradient, checkpoint và hình học
├── results/        # <dataset>/cnn/ và <dataset>/b-spline/
├── requirement.txt
├── run_demo.py
├── train.py
├── README.md
└── .gitignore
```

Mỗi lần chạy ghi `metrics.json`, `field.npz`, `preview.png` vào
`results/<dataset>/<method>/<split>_seed<seed>/<pair>/<settings>/`.
Checkpoint DLIR nằm trong `results/<dataset>/dlir/<run-name>/`; checkpoint baseline
nằm trong `results/<dataset>/cnn/<run-name>/`. Smoke test lưu ở `/tmp`, không phải
kết quả mô hình train đầy đủ.

## Dataset

Dữ liệu gốc nằm trong `../dataset/`; xem [data/download.md](data/download.md) để biết nguồn và cách tải. Các tên dataset đã có adapter:

`mnist`, `oasis_2d`, `acdc`, `sunnybrook`, `sunnybrook_2d`, `lungct`, `nlst2023`, `oasis_3d`, `abdomenctct`, `tcia_breast_nact`, `ixi`.

Sunnybrook 2D/3D dùng chung dữ liệu. Baseline dùng released train/val/test parts;
DLIR cardiac dùng ba folds, tất cả cine phases để train, ED/ES hai chiều để test.
Contours Sunnybrook được rasterize thành nhãn kèm mask các lát được annotate.
Breast DCE chưa có segmentation voxel trong loader. Mask LungCT/NLST là ROI,
không phải nhãn giải phẫu để tính Dice. IXI đa phương thức: NCC chỉ là baseline kỹ
thuật; có thể chọn Rueckert/NMI để thử phương pháp dùng similarity khác.
Learn2Reg NLST2023 không phải cohort NLST gốc của de Vos. DIR-Lab chưa có adapter
và protocol leave-one-out; không tuyên bố tái lập thí nghiệm đó.

## Chạy phương pháp theo paper

Chạy các lệnh từ `Image-Registration/`. Cài dependencies:

Cài dependency vào môi trường Python của bạn:

```bash
python -m pip install -r requirement.txt
```

Rueckert: affine 12 tham số, cubic FFD nhiều mức, NMI và bending weight 0.01.
Ví dụ smoke trên ACDC (chuyển phương pháp sang dataset khác):

```bash
python run_demo.py --dataset acdc --method rueckert --device cpu \
    --final-spacing-mm 10 --rueckert-levels 3 --max-dim 128
```

Trên breast NACT phải thêm `--roi Z0 Z1 Y0 Y1 X0 X1` với tọa độ voxel `(z,y,x)`
đã kiểm tra trên ảnh; chạy riêng từng breast. `--max-dim` giới hạn độ phân giải
pyramid; cấu hình này không mặc định là độ phân giải gốc của paper.

DLIR cardiac: train các tầng tuần tự, đóng băng tầng trước, loss `-NCC + 0.05*bending`.
Lệnh đầy đủ dưới đây chỉ chạy trong allocation có GPU:

```bash
python train.py --architecture dlir --dataset sunnybrook \
    --preset sunnybrook-multi --fold 1 --run-name multi_fold1_seed42 \
    --steps-per-stage 10000 --device cuda

python run_demo.py --dataset sunnybrook --method dlir --split test \
    --checkpoint results/sunnybrook/dlir/multi_fold1_seed42/best.pt --device cuda
```

`sunnybrook-single` là ablation một tầng; `--bending 0` là ablation bỏ bending.
`chest-ct` cấu hình affine + ba tầng deformable theo Table 3, trên dataset địa
phương LungCT/NLST2023. `custom` nhận JSON stage list qua `--stages-config`.
Không gọi các dataset thay thế là tái lập cohort/thí nghiệm gốc.

Submit ba cardiac folds bằng Slurm (mỗi task 1 GPU, chạy lần lượt):

```bash
cd /mnt/disk1/backup_user/dang.cpm/Optimization
mkdir -p Image-Registration/results/slurm_logs
sbatch --output="$PWD/Image-Registration/results/slurm_logs/dlir_%A_%a.log" \
    Image-Registration/scripts/slurm/train_dlir.sbatch "$PWD"
```

Template này chưa được submit khi sửa code. Để resume cùng run/config, thêm
`--resume` sau `"$PWD"`. Job giữ GPU do Slurm cấp, không gán device vật lý.
Checkpoint lưu optimizer, stage/step, RNG, pair manifest, cấu hình và hash hai paper
cùng source code. `best.pt` chỉ dùng các tầng đã train, kể cả nếu dừng giữa campaign.

## Benchmark hai phương pháp trên toàn bộ dataset

Cấu hình từng dataset (split đánh giá, tham số Rueckert, các tầng DLIR, loss) nằm ở
[experiments/protocol.py](experiments/protocol.py). Đây là bản điều chỉnh, không tái lập
y nguyên paper. Ảnh 2D được xếp thành 3 lát giống nhau và đăng ký trong mặt phẳng.
OASIS 3D và AbdomenCTCT đánh giá trên cặp `val` có nhãn (Learn2Reg giấu nhãn test).
LungCT/NLST có TRE từ landmark/keypoint.

```bash
# Rueckert (CPU; --shard i/n để chia nhiều tiến trình)
python -m experiments.benchmark --method rueckert --datasets all

# DLIR: train 11 model rồi đánh giá, mỗi task 1 GPU (chạy từ thư mục Optimization)
sbatch --output="$PWD/Image-Registration/results/slurm_logs/bench_%A_%a.log" \
    Image-Registration/scripts/slurm/benchmark_dlir.sbatch "$PWD"
# hoặc từng dataset: python train.py --architecture dlir --dataset acdc --preset auto \
#     --run-name bench --device cuda --cache-dir results/cache
#   rồi python -m experiments.benchmark --method dlir --datasets acdc --device cuda

# Hoặc train + đánh giá tuần tự trên GPU laptop (venv .venv có torch CUDA),
# chạy lại để tiếp tục; log ở results/dlir_logs/
bash scripts/train_all_local.sh

# Demo so sánh
python -m demo.export --benchmark ../benchmark
python -m demo.serve          # mở http://127.0.0.1:8000
```

Benchmark ghi kết quả từng cặp vào `results/benchmark/<dataset>/<method>/`. Kết quả
cuối chạy trên server được chép về `../benchmark/` (ngoài repo). Trên laptop phải truyền
`--benchmark ../benchmark`, vì `results/benchmark/` ở đó chỉ là lần chạy thử chưa đủ.
Demo đọc `demo/web/data/` do `demo.export` tạo ra (khoảng 800 MB, không commit) và
không cần checkpoint hay GPU. Có thể mở thẳng một góc nhìn bằng
`#dataset=acdc&mode=difference&plane=coronal`.

### Checkpoint DLIR

Chỉ cần checkpoint khi muốn chạy DLIR trên cặp mới. Trên server, script dưới đây gom
checkpoint của các kết quả trong bảng và đối chiếu stage, step với file kết quả:

```bash
python scripts/pack_checkpoints.py      # tạo results/dlir_checkpoints.tar.gz
```

Trên máy khác, giải nén vào `results/` rồi dùng run `final`:

```bash
tar -xzf dlir_checkpoints.tar.gz -C results
python -m experiments.benchmark --method dlir --datasets acdc --run-name final \
    --device cpu --output results/benchmark_final
```

Rueckert dùng bước gradient chuẩn hoá theo control point dịch nhiều nhất
(`ffd_norm="max"`), vì chuẩn L2 trên cả lưới làm bước quá nhỏ và tối ưu dừng sớm.

## Baseline cũ

B-spline FFD dùng NCC hoặc SSD, không có affine:

```bash
python run_demo.py --dataset oasis_2d --method b-spline
python run_demo.py --dataset acdc --method b-spline --split val --pair-index 0
```

CNN một tầng:

```bash
python train.py --architecture baseline --dataset acdc --device cuda --run-name acdc_v1
python run_demo.py --dataset acdc --method cnn --checkpoint results/acdc/cnn/acdc_v1/best.pt
```

`--root` cho phép trỏ tới thư mục dữ liệu khác; `--output` đổi thư mục kết quả. Với ảnh 3D, `--max-dim` quyết định độ phân giải lưới làm việc. Dùng `--help` ở từng lệnh để xem các tham số còn lại.

## Kiểm tra

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest discover -s tests -v
```

Smoke train CPU trên Sunnybrook thật, với crop và batch nhỏ (khác full protocol):

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python train.py --architecture dlir \
    --dataset sunnybrook --preset sunnybrook-multi --fold 1 --run-name smoke \
    --steps-per-stage 1 --batch-size 1 --val-pairs 1 --val-every 1 \
    --crop-shape 6 24 24 --device cpu --output /tmp/registration-smoke
```

Không diễn giải checkpoint train vài bước thành chất lượng mô hình hoặc kết quả paper.
