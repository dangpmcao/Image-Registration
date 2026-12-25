# Medical Image Registration: Rueckert 1999 vs DLIR

Image registration means finding how to bend one image (the *moving* image) so that it lines up with another (the *fixed* image). For example, it can align two scans of the same heart taken at different moments.

This repo implements two methods and compares them on 11 datasets (ten medical, plus MNIST digits):

| Method | How it works | Speed on a new pair |
|---|---|---|
| **Rueckert 1999** | Moves a grid of control points step by step until the images match. Starts from zero for every pair. No training. | Seconds to minutes |
| **DLIR** (de Vos 2019) | A neural network learns from many image pairs, without labels. It then predicts the deformation directly. | Milliseconds on a GPU |

Both methods are evaluated on the same image pairs. Settings were adapted to each dataset, so the numbers below **do not reproduce the results in the original papers**. The differences are listed in [paper/IMPLEMENTATION.md](paper/IMPLEMENTATION.md).

**Contents:** [Results](#results) · [1. Install](#1-install) · [2. Download data](#2-download-data) · [3. Use the trained models](#3-use-the-trained-models) · [4. Web demo](#4-web-demo) · [5. Train from scratch](#5-train-from-scratch) · [Troubleshooting](#troubleshooting)

**New here?** Follow sections 1 to 4 in order, using only the two small datasets `mnist` and `acdc`. You do not need a GPU.

## Results

Each value is the average over the evaluated pairs. **Bold** marks the better method. ↑ means higher is better, ↓ means lower is better.

| Dataset | Pairs | Metric | Before | Rueckert | DLIR | Pairs won by DLIR |
|---|---|---|---|---|---|---|
| MNIST (synthetic shifts) | 100 | Field error, mm ↓ | 2.46 | 0.96 | **0.38** | 49/100 |
| Sunnybrook 2D (heart) | 40 | Dice ↑ | 0.882 | 0.950 | **0.958** | 25/40 |
| ACDC (heart) | 23 | Dice ↑ | 0.586 | 0.714 | **0.801** | 20/23 |
| Sunnybrook 3D (heart) | 15 | Dice ↑ | 0.698 | 0.846 | **0.883** | 7/15 |
| OASIS 2D (brain) | 31 | Dice ↑ | 0.548 | **0.725** | 0.658 | 0/31 |
| OASIS 3D (brain) | 19 | Dice ↑ | 0.572 | **0.772** | 0.669 | 0/19 |
| LungCT (lung) | 9 | TRE, mm ↓ | 11.18 | **4.59** | 10.78 | 0/9 |
| NLST2023 (lung) | 30 | TRE, mm ↓ | 9.09 | **2.10** | 5.82 | 2/30 |
| AbdomenCTCT (abdomen) | 45 | Dice ↑ | 0.252 | **0.367** | 0.238 | 1/45 |
| IXI (brain, T1↔T2) | 40 | NMI ↑ | 1.086 | **1.116** | 1.094 | 0/40 |
| Breast DCE-MRI | 10 | NCC ↑ | 0.845 | **0.915** | 0.890 | 1/10 |

**What the metrics mean**

- **Dice**: how well the organ outlines overlap after registration, from 0 (no overlap) to 1 (perfect).
- **TRE** (target registration error): distance between matching landmarks in the two images.
- **Field error**: distance between the predicted shift and the true shift. It is known only for MNIST, where we create the shift ourselves.
- **NMI, NCC**: how similar the two images look. Used when a dataset has no labels or landmarks. This is weaker evidence than Dice or TRE.

**Main findings**

- **DLIR has the better average on the heart datasets and MNIST**, most clearly on ACDC. On MNIST and Sunnybrook 3D it wins only about half of the pairs, so those two results do not show a clear advantage.
- **Rueckert is better on the other seven datasets** (brain, lung, abdomen, breast).
- **DLIR is much faster once trained.** Training time is not included in the times below.
- **DLIR fails on AbdomenCTCT**, where Dice is lower than with no registration at all. It barely improves LungCT, which has only 17 training pairs.

<details>
<summary><b>Run time and folding for each dataset</b></summary>

*Folding* is the share of the image where the deformation folds over itself, which is anatomically impossible. Lower is better. Rueckert ran on a CPU and DLIR on a GPU.

| Dataset | Rueckert time per pair | DLIR time per pair | Rueckert folding | DLIR folding |
|---|---|---|---|---|
| MNIST | 1.3 s | 9 ms | 0.00% | 0.00% |
| Sunnybrook 2D | 23.5 s | 14 ms | 0.00% | 0.01% |
| ACDC | 10.3 s | 25 ms | 0.00% | 0.08% |
| Sunnybrook 3D | 12.8 s | 28 ms | 0.00% | 0.02% |
| OASIS 2D | 11.6 s | 13 ms | 2.02% | 0.55% |
| OASIS 3D | 84.8 s | 32 ms | 1.90% | 0.02% |
| LungCT | 143.8 s | 62 ms | 0.14% | 0.07% |
| NLST2023 | 149.5 s | 54 ms | 0.05% | 0.05% |
| AbdomenCTCT | 66.4 s | 26 ms | 2.19% | 5.57% |
| IXI | 102.4 s | 40 ms | 0.26% | 0.00% |
| Breast DCE-MRI | 37.7 s | 52 ms | 0.20% | 0.73% |

</details>

**Read the numbers with care**

- On IXI, Rueckert directly optimizes NMI, the same metric used to score it.
- LungCT has 10 pairs, but one has no landmarks, so TRE covers 9.
- Some DLIR settings for LungCT and IXI were changed after looking at results on the evaluation pairs. Those two DLIR scores may be optimistic.
- No statistical tests were run.

## 1. Install

You need Python 3 (tested with 3.12 and 3.14) and Git. A GPU is needed only to train DLIR. For the CT datasets, 16 GB of RAM is recommended.

**Step 1.** Get the code and create a virtual environment:

```bash
git clone https://github.com/dangpmcao/Image-Registration.git
cd Image-Registration
python -m venv .venv
```

**Step 2.** Activate the environment:

```bash
source .venv/bin/activate          # Linux, macOS
source .venv/Scripts/activate      # Windows, Git Bash
.venv\Scripts\activate             # Windows, PowerShell or CMD
```

**Step 3.** Install the libraries and check that everything works (no data needed):

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

The last line of the output should start with `OK`.

To use an NVIDIA GPU, install the CUDA build of PyTorch by following the [official guide](https://pytorch.org/get-started/locally/).

> **Run every command below from the `Image-Registration` folder**, with the environment activated.

## 2. Download data

You do not need every dataset. **Start with `mnist` and `acdc`** (about 180 MB), which are enough for sections 3 and 4:

```bash
bash scripts/download_datasets.sh mnist acdc
```

On Windows, run this command in **Git Bash**. It is safe to run again: finished datasets are skipped and partial downloads continue. To download everything (about 27 GB), use `all` instead of the names.

The script puts the data in a `dataset/` folder **next to** the repo, not inside it:

```text
your-folder/
├── Image-Registration/     # this repo
└── dataset/                # created by the script
    ├── mnist/
    ├── acdc/
    └── ...
```

| Name | Content | Size |
|---|---|---|
| `mnist` | Handwritten digits | 12 MB |
| `oasis_2d` | Brain MRI, 2D slices | 27 MB |
| `acdc` | Heart MRI | 170 MB |
| `lungct` | Lung CT, breathing in and out | 0.5 GB |
| `sunnybrook` | Heart MRI. Also provides the `sunnybrook_2d` dataset | 0.9 GB |
| `abdomenctct` | Abdomen CT | 1.1 GB |
| `oasis_3d` | Brain MRI, 3D | 1.4 GB |
| `tcia_breast_nact` | Breast MRI | 2.6 GB |
| `ixi` | Brain MRI, T1 and T2 | 8 GB |
| `nlst2023` | Lung CT | 11.7 GB |

No account is needed. The data is public, but each dataset has its own terms of use: read them on the source website, and do not repost the images. If the script fails, see [data/download.md](data/download.md) for manual download links.

## 3. Use the trained models

The trained DLIR models (*checkpoints*) come in one file, `dlir_checkpoints.tar.gz`. It is **shared separately and is not in this repo**. It contains 11 models, one per dataset.

Don't have the file? You can still run Rueckert, which needs no training (see [below](#run-rueckert-on-one-pair)), or [train DLIR yourself](#5-train-from-scratch).

**Step 1.** Put the file in the `Image-Registration` folder and unpack it into `results/`:

```bash
mkdir results
tar -xzf dlir_checkpoints.tar.gz -C results
```

If `results` already exists, skip the first line. You should now have:

```text
results/
├── acdc/dlir/final/best.pt
├── mnist/dlir/final/best.pt
└── ...                         # 11 datasets in total
```

**Step 2.** Register one image pair:

```bash
python run_demo.py --dataset acdc --method dlir --split test --checkpoint results/acdc/dlir/final/best.pt
```

The command prints the scores and, on the last line, the folder where it saved the results:

- `preview.png`: the images before and after registration. **Open this one first.**
- `metrics.json`: all scores.
- `field.npz`: the deformation itself.

Add `--pair-index 1` to try another pair.

**Step 3.** Score the whole evaluation set:

```bash
python -m experiments.benchmark --method dlir --datasets acdc --run-name final --device cpu
python scripts/summarize.py
```

The DLIR Dice for ACDC should be close to 0.801, as in the results table. The Rueckert column stays empty until you run Rueckert. With a GPU, use `--device cuda`.

`--run-name final` tells the program to use the models you just unpacked. Do not leave it out.

### Run Rueckert on one pair

```bash
python run_demo.py --dataset acdc --method rueckert --split test
```

This command supports the 3D datasets only. For the 2D ones, use the benchmark command in section 4.

### Can I use my own images?

Not directly. Each model works only on the dataset it was trained on. For your own images, write a loader in `data/` and train a new model.

## 4. Web demo

The web demo shows both methods side by side: scores for each dataset, and individual image pairs with the deformation grid. The images cannot be included in the repo because of the data terms, so you create the demo data on your own computer. Finish sections 2 and 3 first.

**Step 1.** Run both methods on the first 6 pairs of each dataset:

```bash
python -m experiments.benchmark --method rueckert --datasets mnist acdc --max-pairs 6
python -m experiments.benchmark --method dlir --datasets mnist acdc --max-pairs 6 --run-name final --device cpu
```

On a laptop CPU, Rueckert takes about 7 seconds per MNIST pair and 30–45 seconds per ACDC pair. DLIR takes about 1 second per pair.

**Step 2.** Prepare the demo data and open the demo:

```bash
python -m demo.export
python -m demo.serve
```

Your browser opens http://127.0.0.1:8000. Press `Ctrl+C` in the terminal to stop.

**Good to know**

- Scores will differ from the results table because only 6 pairs are used. Remove `--max-pairs 6` to run them all.
- To add a dataset, download it, add its name after `--datasets`, and repeat both steps. Finished pairs are skipped. Large 3D datasets take several minutes per pair with Rueckert.
- Datasets you have not run appear as "Not scored yet".

Under **Inspect a pair** you can switch between four views:

| View | What it shows |
|---|---|
| Images | The image after registration |
| Difference to fixed | Where the images still disagree. Brighter means a larger difference |
| Checkerboard | Alternating tiles from both images. Edges should continue smoothly across tiles |
| Volume change | Where tissue shrinks or grows. Red marks folding |

## 5. Train from scratch

You need an NVIDIA GPU and the CUDA build of PyTorch. Skip this section if you use the trained models.

**One dataset:** train, then evaluate.

```bash
python train.py --architecture dlir --dataset acdc --preset auto --run-name bench --device cuda --cache-dir results/cache
python -m experiments.benchmark --method dlir --datasets acdc --run-name bench --device cuda --overwrite
```

- `--preset auto` uses the settings for that dataset in [experiments/protocol.py](experiments/protocol.py).
- If training stops early, run the same command again with `--resume` added.
- `lungct` starts from the `nlst2023` model, so train `nlst2023` with `--run-name bench` first.

**Several datasets, both methods** (Linux or Git Bash). More options are described at the top of the script:

```bash
DATASETS="mnist acdc" bash scripts/run_benchmark.sh
```

**Settings from the DLIR paper** (Sunnybrook, fold 1 of 3):

```bash
python train.py --architecture dlir --dataset sunnybrook --preset sunnybrook-multi --fold 1 --run-name multi_fold1 --steps-per-stage 10000 --device cuda
```

## Troubleshooting

| Message or problem | What to do |
|---|---|
| `Dataset is absent: ...` | Download that dataset, and check that `dataset/` is next to the repo folder, not inside it |
| `skipped: no checkpoint at ...` | Add `--run-name final`, and check that the checkpoints were unpacked into `results/` |
| `No demo data yet` | Run `python -m demo.export` first |
| Results do not change when you run again | Finished pairs are skipped. Add `--overwrite` |
| `CUDA requested but unavailable` | Use `--device cpu`, or install the CUDA build of PyTorch |
| Port 8000 is already in use | Run `python -m demo.serve --port 8080` |
| Windows: `bash` is not found | Install [Git for Windows](https://git-scm.com/download/win) and use Git Bash |
| Windows: `running scripts is disabled on this system` | Activate the environment from CMD or Git Bash instead of PowerShell |
| Windows: `An Application Control policy has blocked this file` | Smart App Control is blocking PyTorch. Try again, or use another Python installation or computer |

To see all options of a command, add `--help`, for example `python run_demo.py --help`.

## Repo structure

```text
b-spline/       Rueckert method, plus a simple B-spline baseline
cnn/            DLIR network, loss and training, plus a simple CNN baseline
data/           Dataset loaders, train/test splits and metrics
experiments/    Settings for each dataset and the benchmark program
demo/           Single-pair command and web demo
scripts/        Download data, run the full benchmark, print the summary table
paper/          How the code differs from the two papers
tests/          Tests that need no data
results/        Created when you run the code; not stored in Git
```

## References

1. D. Rueckert et al., "Nonrigid registration using free-form deformations: application to breast MR images", *IEEE TMI*, 1999. [doi:10.1109/42.796284](https://doi.org/10.1109/42.796284)
2. B. D. de Vos et al., "A deep learning framework for unsupervised affine and deformable image registration", *Medical Image Analysis*, 2019. [arXiv:1809.06130](https://arxiv.org/abs/1809.06130)
