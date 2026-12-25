# How the code compares with the two papers

This page is for readers who know the papers and want to see what was kept and what was changed. To just run the code, see the [README](../README.md).

- **Rueckert**: Rueckert et al., "Nonrigid Registration Using Free-Form Deformations", IEEE TMI 1999 ([doi:10.1109/42.796284](https://doi.org/10.1109/42.796284)). Code: [b-spline/rueckert.py](../b-spline/rueckert.py).
- **DLIR**: de Vos et al., "A deep learning framework for unsupervised affine and deformable image registration", MedIA 2019 ([arXiv:1809.06130](https://arxiv.org/abs/1809.06130)). Code: [cnn/devos.py](../cnn/devos.py), [cnn/dlir_training.py](../cnn/dlir_training.py), [cnn/dlir_data.py](../cnn/dlir_data.py).

The benchmark settings for each dataset are in [experiments/protocol.py](../experiments/protocol.py).

## Conventions

- Arrays and displacement fields use `(z, y, x)` order. The papers write `x × y × z`.
- A field `u` is defined on the fixed image grid, in voxels. It says where to read from in the moving image: `warped(p) = moving(p + u(p))`.
- Bending energy, the penalty that keeps the deformation smooth, is computed in mm, not voxels.
- Images are warped with linear interpolation and labels with nearest neighbor, as in DLIR section 5.1.

## Rueckert 1999

FFD means free-form deformation: a grid of control points that bends the image.

| Part | Paper | This code |
|---|---|---|
| Transformation | Affine with 12 parameters + cubic B-spline FFD | Same |
| Similarity | NMI `(H(A)+H(B))/H(A,B)` from a joint histogram | Same, with 32 bins and a triangular Parzen window so that it has a gradient |
| Smoothness | Bending energy, λ = 0.01 chosen by experiment | Same (`bending_weight=0.01`), applied to the FFD part only |
| Coarse to fine | One control grid; its spacing is halved at each level, together with the image resolution | Same, with exact B-spline grid subdivision (`subdivide_lattice`) |
| Order | Affine first, then FFD | Same |
| Optimizer | Gradient descent with a fixed step along the gradient; stops when the gradient is small | Normalized gradient descent with backtracking; stops when the cost no longer decreases |
| Control point spacing | 20, 15 and 10 mm (10 mm for patients) | 10 mm for most 3D images; 6 mm for OASIS 3D; 4–8 mm for the 2D datasets |
| Region used | Rectangle drawn by hand around each breast | Foreground or lung mask; `run_demo.py` also has `--roi` |

**Main differences**

- **FFD step size.** The benchmark uses `ffd_norm="max"`: the control point that moves the most moves exactly `ffd_step_mm`. Normalizing by the L2 norm of the whole grid makes the steps too small on dense grids, and the optimization stops too early.
- **Resolution limit.** `max_dim` (usually 128) shrinks the image during optimization. The final field is computed again on the original grid.
- **Gradients** come from PyTorch autograd.

## DLIR (de Vos 2019)

| Part | Paper | This code |
|---|---|---|
| Affine network | Two branches with shared weights, global average pooling, 12 outputs | Same; the hidden layer width (128) is our choice |
| Affine limits | Rotation and shear within ±π, scale 0.5–1.5, free translation | Same |
| Deformable network | Fully convolutional; downsampling depends on grid spacing; then two 3×3×3 and two 1×1×1 convolutions | Same |
| Dense field | Cubic B-spline through transposed convolution | B-spline interpolation with a fixed kernel ([cnn/bspline.py](../cnn/bspline.py)) |
| Multiple stages | Trained one after another, earlier stages frozen | Same; the fields are composed, so the original image is warped only once |
| Loss | `-NCC + 0.05 × bending`; no bending term for the affine stage | Same, except for IXI (see below) |
| Initialization, optimizer | Glorot uniform, Adam | Same; the learning rate of 1e-4 is our choice because the paper does not give one |
| Mini-batch | Per stage: 16/8 (heart), 16/8/4/2 (chest CT) | Same in the paper presets; 8 or less in the benchmark. Gradients are accumulated pair by pair because image sizes differ |
| Iterations | 10,000 per stage (heart) | 1,500–9,000 per stage in the benchmark, depending on the dataset |

**Presets that follow the paper**

- `sunnybrook-single`, `sunnybrook-multi` (Table 1): grid of 8 × 1.25 × 1.25 mm `(z, y, x)`, 3 folds (30 training cases, 15 test cases), 90° rotations and crops of up to 16 voxels.
- `chest-ct` (Table 3): affine stage at 8 mm, then three deformable stages (64, 32 and 16 mm grids), HU values from −1000 to 3095, strided convolutions, 32 mm crops.

**Changes made for the benchmark**

- **2D images** are stacked into three identical slices, and movement along z is locked.
- **IXI (T1↔T2)** uses an NMI loss instead of NCC because the two images have different contrasts. The bending weight is 5.0, because 0.05 and 0.5 folded 8% and 6.5% of the voxels.
- **LungCT** (`chest-ct-lung`) shows the network only the lungs, skips the affine stage and starts from the NLST model. With the whole image, the body outline dominated NCC and TRE rose from 11 to 24 mm (measured on a few pairs).
- **AbdomenCTCT** trains on every ordered pair of training images.

## Limits

- The numbers in the papers are not reproduced. The datasets, splits and iteration counts are different.
- The Rueckert paper used its own breast MRI of volunteers and patients. This repo uses TCIA Breast-MRI-NACT-Pilot.
- Learn2Reg NLST2023 pairs come from the same patient. The NLST experiment in de Vos registers different patients and is scored with the aorta and 10 landmarks.
- DIR-Lab 4D-CT (de Vos section 8) is not supported.
- Sunnybrook 3D runs only fold 1 of 3 in the benchmark. Its validation loss is measured on training cases.
- The DLIR paper compares with SimpleElastix. This repo compares with its own Rueckert implementation.
- Some DLIR settings (LungCT, IXI) were changed after looking at results on the evaluation pairs, so those two scores may be optimistic.
