"""Explicit data protocols for DLIR; baseline preprocessing remains unchanged.

Presets: ``sunnybrook-*`` and ``chest-ct`` follow paper/cnn.pdf; ``auto`` uses
the per-dataset adaptation in experiments/protocol.py. 2D pairs are lifted to
three identical slices (unit z spacing) and registered in-plane.
"""

import hashlib
import math
import re
from pathlib import Path

import numpy as np
import torch

from cnn.devos import sample_grid
from data.geometry3d import lift2d, lift_spacing
from data.pairs import Pair, PairSpec
from data.registry import dataset_root, list_pairs, load_pair

SUNNYBROOK_SPACING = (8.0, 1.25, 1.25)  # Table 1, converted from x,y,z to z,y,x.


def pair_specs(dataset: str, split: str, preset: str, root, seed: int,
               fold: int | None) -> list[PairSpec]:
    if preset.startswith("sunnybrook"):
        if dataset != "sunnybrook" or fold not in (1, 2, 3):
            raise ValueError("Sunnybrook presets require --dataset sunnybrook and --fold 1/2/3")
        from data.dicom_data import list_sunnybrook_paper_pairs
        return list_sunnybrook_paper_pairs(dataset_root(dataset, root), split, fold, seed)
    pairs = list_pairs(dataset, split, root=root, seed=seed)
    if preset == "auto" and split == "train":
        from experiments.protocol import dlir_settings
        if dlir_settings(dataset).get("all_pairs"):
            pairs = all_ordered_pairs(pairs)
    return pairs


def all_ordered_pairs(pairs: list[PairSpec]) -> list[PairSpec]:
    """Every ordered pair of distinct images seen in ``pairs`` (unsupervised training)."""
    images = sorted({spec.fixed_path for spec in pairs} | {spec.moving_path for spec in pairs})
    name = lambda path: Path(path).name.removesuffix(".nii.gz")
    dataset = pairs[0].dataset
    return [PairSpec(dataset, f"{name(f)}__{name(m)}", name(f), name(m), f, m)
            for f in images for m in images if f != m]


def load_dlir_pair(spec: PairSpec, preset: str) -> Pair:
    if preset.startswith("sunnybrook"):
        from data.dicom_data import _sunnybrook_volume
        return _sunnybrook_volume(spec, paper_normalization=True)
    if preset in ("chest-ct", "chest-ct-lung"):
        if spec.dataset not in ("lungct", "nlst2023"):
            raise ValueError("chest-ct expects lungct or nlst2023 (adaptations of the original cohort)")
        from data.nifti_data import load_pair as load_nifti
        pair = load_nifti(spec, intensity_range=(-1000.0, 3095.0))
        if preset == "chest-ct-lung":
            pair = _lung_only(pair)
        return pair
    return load_pair(spec)


def _lung_only(pair: Pair, margin_mm: float = 8.0) -> Pair:
    """Keep each scan's (dilated) lung mask and set everything else to air (0).

    Whole-image NCC on insp/exp scans is dominated by the body outline, arms and
    table, and rewards large non-lung shifts; the Rueckert baseline likewise
    measures NMI only inside the fixed lung mask.
    """
    from dataclasses import replace
    from scipy.ndimage import binary_dilation

    if pair.fixed_mask is None or pair.moving_mask is None:
        raise ValueError(f"chest-ct-lung needs lung masks for both scans of {pair.fixed_id}")
    radius = [max(1, round(margin_mm / step)) for step in pair.spacing]
    structure = np.zeros([2 * r + 1 for r in radius], bool)
    grid = np.ogrid[tuple(slice(-r, r + 1) for r in radius)]
    structure[sum((g / r) ** 2 for g, r in zip(grid, radius)) <= 1.0] = True
    keep = [binary_dilation(mask, structure) for mask in (pair.fixed_mask, pair.moving_mask)]
    return replace(pair, fixed=np.where(keep[0], pair.fixed, 0).astype(np.float32),
                   moving=np.where(keep[1], pair.moving, 0).astype(np.float32))


def input_grid(preset: str, input_spacing=None) -> tuple[float, float, float] | None:
    if preset.startswith("sunnybrook"):
        return SUNNYBROOK_SPACING
    return tuple(float(v) for v in input_spacing) if input_spacing is not None else None


def network_arrays(pair: Pair, preset: str, input_spacing=None):
    """Lift 2D, then resample to the network input grid; returns numpy and spacing."""
    fixed, moving = lift2d(pair.fixed), lift2d(pair.moving)
    spacing = lift_spacing(pair.spacing)
    target = input_grid(preset, input_spacing)
    if target is not None and not np.allclose(target, spacing, rtol=1e-5):
        shape = tuple(max(3, math.ceil((n - 1) * old / new) + 1)
                      for n, old, new in zip(fixed.shape, spacing, target))
        with torch.no_grad():
            stacked = torch.from_numpy(np.stack([fixed, moving]).astype(np.float32))[:, None]
            resampled = sample_grid(stacked, shape, spacing, target).numpy()[:, 0]
        fixed, moving, spacing = resampled[0], resampled[1], target
    return (np.ascontiguousarray(fixed, dtype=np.float32),
            np.ascontiguousarray(moving, dtype=np.float32), tuple(spacing))


def to_tensors(fixed: np.ndarray, moving: np.ndarray, device: torch.device):
    return tuple(torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32))[None, None].to(device)
                 for image in (fixed, moving))


def tensors(pair: Pair, preset: str, device: torch.device, input_spacing=None):
    fixed, moving, spacing = network_arrays(pair, preset, input_spacing)
    return (*to_tensors(fixed, moving, device), spacing)


class PairCache:
    """Load network-ready pairs, keeping a float16 copy on disk when allowed.

    Sunnybrook is cached per cine phase (pairs reuse the same 600 phases) and
    MNIST is synthesized on the fly; everything else is cached per pair.
    """

    def __init__(self, preset: str, input_spacing=None, directory: Path | None = None):
        self.preset, self.input_spacing = preset, input_spacing
        self.directory = Path(directory) if directory is not None else None

    def _file(self, dataset: str, key: str) -> Path:
        return self.directory / dataset / f"{hashlib.sha1(key.encode()).hexdigest()[:20]}.npz"

    @staticmethod
    def _save(path: Path, **arrays) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.stem + ".tmp.npz")
        np.savez(temporary, **arrays)
        temporary.replace(path)

    def _sunnybrook_phase(self, dicom_dir: Path, phase: int):
        """One cine phase, min/99th-percentile normalized and resampled (Section 6.1)."""
        path = None if self.directory is None else self._file(
            "sunnybrook", f"phase|{self.preset}|{dicom_dir}|{phase}")
        if path is not None and path.is_file():
            with np.load(path) as data:
                return data["image"].astype(np.float32), tuple(float(v) for v in data["spacing"])
        from data.dicom_data import load_sunnybrook_phase
        volume, spacing = load_sunnybrook_phase(Path(dicom_dir), phase)[:2]
        low, high = float(volume.min()), float(np.percentile(volume, 99))
        image = np.clip((volume - low) / max(high - low, 1e-6), 0, 1).astype(np.float32)
        shape = tuple(max(3, math.ceil((n - 1) * old / new) + 1)
                      for n, old, new in zip(image.shape, spacing, SUNNYBROOK_SPACING))
        with torch.no_grad():
            image = sample_grid(torch.from_numpy(image)[None, None], shape, spacing,
                                SUNNYBROOK_SPACING).numpy()[0, 0]
        if path is not None:
            self._save(path, image=image.astype(np.float16), spacing=np.asarray(SUNNYBROOK_SPACING))
        return image, SUNNYBROOK_SPACING

    def __call__(self, spec: PairSpec):
        if self.preset.startswith("sunnybrook"):
            phases = [int(re.search(r":(?:ED|ES|p)(\d+)$", text).group(1))
                      for text in (spec.fixed_id, spec.moving_id)]
            fixed, spacing = self._sunnybrook_phase(spec.fixed_path, phases[0])
            moving, _ = self._sunnybrook_phase(spec.moving_path, phases[1])
            return fixed, moving, spacing
        path = None
        if self.directory is not None and spec.dataset != "mnist":
            path = self._file(spec.dataset, f"{self.preset}|{self.input_spacing}|{spec.pair_id}|"
                                            f"{spec.fixed_path}|{spec.moving_path}")
        if path is not None and path.is_file():
            with np.load(path) as data:
                return (data["fixed"].astype(np.float32), data["moving"].astype(np.float32),
                        tuple(float(v) for v in data["spacing"]))
        fixed, moving, spacing = network_arrays(load_dlir_pair(spec, self.preset),
                                                self.preset, self.input_spacing)
        if path is not None:
            self._save(path, fixed=fixed.astype(np.float16), moving=moving.astype(np.float16),
                       spacing=np.asarray(spacing))
        return fixed, moving, spacing


def augment(fixed, moving, spacing, rng, preset: str,
            crop_shape: tuple[int, int, int] | None = None):
    """Corresponding augmentations; labels are never used in the training loss."""
    if preset.startswith("sunnybrook"):
        k = int(rng.integers(4))
        fixed, moving = (torch.rot90(image, k, (-2, -1)) for image in (fixed, moving))
        if k % 2:
            spacing = (spacing[0], spacing[2], spacing[1])
        maximum = (0, 16, 16)
    elif preset.startswith("chest-ct"):
        maximum = tuple(round(32 / step) for step in spacing)
    else:
        maximum = (0, 0, 0)
    slices = []
    for axis, (size, limit) in enumerate(zip(fixed.shape[-3:], maximum)):
        if crop_shape is not None:
            length = min(crop_shape[axis], size)
            start = int(rng.integers(size - length + 1))
            slices.append(slice(start, start + length))
        else:
            # Keep at least six voxels for a two-level cardiac pyramid.
            limit = min(limit, max(0, (size - 6) // 2))
            left, right = rng.integers(limit + 1, size=2)
            slices.append(slice(int(left), size - int(right)))
    index = (slice(None), slice(None), *slices)
    return fixed[index], moving[index], spacing
