"""Per-dataset benchmark protocol for both paper methods.

These are pragmatic adaptations, not reproductions of the papers' cohorts or
exact settings. Every dataset is evaluated on one split with labels, landmarks
or a known field; DLIR is trained on a disjoint split and monitored on a third.
Spacings are (z, y, x) millimetres; 2D datasets are lifted to three identical
slices with unit z spacing and registered in-plane ("planar").
"""

from copy import deepcopy


def _deformable(target, spacing, pools, **extra):
    return {"kind": "deformable", "target_spacing_mm": list(target),
            "spacing_mm": list(spacing), "pool_counts": list(pools), **extra}


def _affine(target, depth=4):
    return {"kind": "affine", "target_spacing_mm": list(target), "depth": depth,
            "channels": 32, "downsampling": "strided"}


def _planar(*stages):
    return [{**stage, "planar": True} for stage in stages]


# eval_split: labelled/landmarked split used for the reported comparison.
# monitor_split: DLIR validation-loss split (never the evaluation split).
# max_eval_pairs: deterministic first-N cap to keep CPU optimization affordable.
PROTOCOL = {
    "mnist": {
        "title": "MNIST (synthetic shifts)", "dim": 2, "modality": "Digits",
        "eval_split": "test", "monitor_split": "val", "max_eval_pairs": 100,
        "rueckert": {"final_spacing_mm": 4.0, "levels": 2, "max_dim": 28, "full_mask": True},
        "dlir": {"input_spacing_mm": [1, 1, 1], "batch": [8, 8], "steps": [1500, 1500],
                 "stages": _planar(_deformable([1, 2, 2], [1, 8, 8], [0, 2, 2]),
                                   _deformable([1, 1, 1], [1, 4, 4], [0, 2, 2]))},
    },
    "oasis_2d": {
        "title": "OASIS brain (2D slice)", "dim": 2, "modality": "T1 MRI",
        "eval_split": "test", "monitor_split": "val", "max_eval_pairs": 40,
        "rueckert": {"final_spacing_mm": 5.0, "max_dim": 192},
        "dlir": {"input_spacing_mm": [1, 1, 1], "batch": [8, 8], "steps": [9000, 9000],
                 "stages": _planar(_deformable([1, 2, 2], [1, 16, 16], [0, 3, 3]),
                                   _deformable([1, 1, 1], [1, 8, 8], [0, 3, 3]))},
    },
    "sunnybrook_2d": {
        "title": "Sunnybrook cardiac (2D slice)", "dim": 2, "modality": "Cine MRI",
        "eval_split": "test", "monitor_split": "val", "max_eval_pairs": 40,
        "rueckert": {"final_spacing_mm": 8.0, "max_dim": 256},
        "dlir": {"input_spacing_mm": [1, 1.25, 1.25], "batch": [8, 8], "steps": [3000, 3000],
                 "stages": _planar(_deformable([1, 2.5, 2.5], [1, 20, 20], [0, 3, 3]),
                                   _deformable([1, 1.25, 1.25], [1, 10, 10], [0, 3, 3]))},
    },
    "acdc": {
        "title": "ACDC cardiac ED→ES", "dim": 3, "modality": "Cine MRI",
        "eval_split": "test", "monitor_split": "val", "max_eval_pairs": 40,
        "rueckert": {"final_spacing_mm": 10.0, "max_dim": 128},
        "dlir": {"input_spacing_mm": [10, 1.5, 1.5], "batch": [8, 8], "steps": [3000, 3000],
                 "stages": [_deformable([10, 3, 3], [10, 24, 24], [0, 3, 3]),
                            _deformable([10, 1.5, 1.5], [10, 12, 12], [0, 3, 3])]},
    },
    "sunnybrook": {
        "title": "Sunnybrook cardiac ED→ES (3D)", "dim": 3, "modality": "Cine MRI",
        "eval_split": "test", "monitor_split": "val", "max_eval_pairs": 40,
        "rueckert": {"final_spacing_mm": 10.0, "max_dim": 128},
        # de Vos cardiac preset; fold 1 holds out released part 1 = registry test split.
        "dlir": {"preset": "sunnybrook-multi", "fold": 1, "steps": [3000, 3000], "batch": [8, 8]},
    },
    "lungct": {
        "title": "Learn2Reg LungCT insp/exp", "dim": 3, "modality": "CT",
        "eval_split": "test", "monitor_split": "val", "max_eval_pairs": 40,
        "rueckert": {"final_spacing_mm": 10.0, "max_dim": 128},
        # Only 17 training pairs with large insp/exp motion; lungs are ~12% of each
        # scan. Whole-image NCC rewarded ~40 mm shifts of the body (TRE 11 -> 24 mm),
        # so the network sees the lungs only (dilated lung masks, like the Rueckert
        # NMI mask), the affine stage is dropped and the deformable stages start
        # from the NLST model.
        "dlir": {"preset": "chest-ct-lung", "skip_stages": 1, "steps": [2000, 2000, 2000],
                 "batch": [4, 2, 2], "init_from": "results/nlst2023/dlir/bench/best.pt"},
    },
    "nlst2023": {
        "title": "Learn2Reg NLST follow-up", "dim": 3, "modality": "CT",
        "eval_split": "test", "monitor_split": "val", "max_eval_pairs": 40,
        "rueckert": {"final_spacing_mm": 10.0, "max_dim": 128},
        "dlir": {"preset": "chest-ct", "steps": [3000, 6000, 6000, 6000], "batch": [4, 4, 2, 2]},
    },
    "oasis_3d": {
        "title": "Learn2Reg OASIS brain (3D)", "dim": 3, "modality": "T1 MRI",
        # Learn2Reg withholds test labels, so the labelled validation pairs are evaluated.
        "eval_split": "val", "monitor_split": "test", "max_eval_pairs": 40,
        "rueckert": {"final_spacing_mm": 6.0, "max_dim": 128},
        "dlir": {"input_spacing_mm": [2, 2, 2], "batch": [4, 4, 4], "steps": [9000, 9000, 9000],
                 "stages": [_deformable([4, 4, 4], [32, 32, 32], [3, 3, 3]),
                            _deformable([2, 2, 2], [16, 16, 16], [3, 3, 3]),
                            _deformable([2, 2, 2], [8, 8, 8], [2, 2, 2])]},
    },
    "abdomenctct": {
        "title": "Learn2Reg Abdomen CT inter-patient", "dim": 3, "modality": "CT",
        "eval_split": "val", "monitor_split": "test", "max_eval_pairs": 45,
        "rueckert": {"final_spacing_mm": 10.0, "max_dim": 128},
        # All ordered pairs of the training images (DLIR needs no labels); 3 mm grid.
        "dlir": {"input_spacing_mm": [3, 3, 3], "batch": [4, 4, 4], "steps": [6000, 6000, 6000],
                 "all_pairs": True,
                 "stages": [_affine([6, 6, 6]),
                            _deformable([6, 6, 6], [48, 48, 48], [3, 3, 3]),
                            _deformable([3, 3, 3], [24, 24, 24], [3, 3, 3])]},
    },
    "ixi": {
        "title": "IXI brain T1↔T2", "dim": 3, "modality": "T1/T2 MRI",
        "eval_split": "test", "monitor_split": "val", "max_eval_pairs": 40,
        "rueckert": {"final_spacing_mm": 10.0, "max_dim": 128},
        # Multimodal: NCC is unsuitable, so DLIR is trained with Parzen NMI.
        "dlir": {"input_spacing_mm": [2, 2, 2], "batch": [4, 4], "steps": [6000, 9000],
                 # NMI folded 8% of voxels with bending 0.05 and 6.5% with 0.5.
                 "similarity": "nmi", "bending": 5.0,
                 "stages": [_affine([4, 4, 4]),
                            _deformable([4, 4, 4], [32, 32, 32], [3, 3, 3])]},
    },
    "tcia_breast_nact": {
        "title": "Breast DCE-MRI pre→post contrast", "dim": 3, "modality": "DCE MRI",
        "eval_split": "test", "monitor_split": "val", "max_eval_pairs": 40,
        "rueckert": {"final_spacing_mm": 10.0, "max_dim": 128},
        "dlir": {"input_spacing_mm": [2, 1.4, 1.4], "batch": [4, 4], "steps": [3000, 3000],
                 "stages": [_deformable([4, 2.8, 2.8], [16, 22.4, 22.4], [2, 3, 3]),
                            _deformable([2, 1.4, 1.4], [8, 11.2, 11.2], [2, 3, 3])]},
    },
}

# Settings shared by every Rueckert run unless a dataset overrides them.
RUECKERT_DEFAULTS = {"levels": 3, "affine_iterations": 60, "ffd_iterations": 150,
                     "ffd_step_mm": 1.0, "bending_weight": 0.01, "bins": 32}


def rueckert_settings(dataset: str) -> dict:
    return {**RUECKERT_DEFAULTS, **PROTOCOL[dataset]["rueckert"]}


def dlir_settings(dataset: str) -> dict:
    """Preset, stage list, batch sizes, steps and similarity for one dataset."""
    entry = deepcopy(PROTOCOL[dataset]["dlir"])
    entry.setdefault("preset", "auto")
    entry.setdefault("similarity", "ncc")
    entry.setdefault("monitor_split", PROTOCOL[dataset]["monitor_split"])
    return entry
