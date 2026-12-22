"""Run either paper method on one loaded pair and return a native-grid pull field.

2D pairs are stacked as three identical slices and registered in-plane, so both
3D methods apply unchanged; the middle slice of the result is returned.
"""

from dataclasses import dataclass
from importlib import import_module
from time import perf_counter

import numpy as np

from data.geometry import warp
from data.geometry3d import lift2d as lift, lift_spacing, lower_field, warp3d
from data.pairs import Pair


@dataclass
class MethodOutput:
    field: np.ndarray       # native shape + (ndim,), voxel units, array order
    warped: np.ndarray
    seconds: float
    info: dict


def apply_field(moving: np.ndarray, field: np.ndarray, order: int = 1) -> np.ndarray:
    return warp(moving, field, order=order) if moving.ndim == 2 else warp3d(moving, field, order=order)


def rueckert(pair: Pair, *, final_spacing_mm: float = 10.0, levels: int = 3,
             max_dim: int = 128, affine_iterations: int = 60, ffd_iterations: int = 150,
             ffd_step_mm: float = 1.0, affine_step: float = 0.02, bins: int = 32,
             bending_weight: float = 0.01, tolerance: float = 1e-6,
             full_mask: bool = False, device: str = "cpu") -> MethodOutput:
    """``full_mask`` uses every voxel for NMI instead of the fixed foreground."""
    register = import_module("b-spline.rueckert").register
    ndim = pair.fixed.ndim
    mask = (np.ones(pair.fixed.shape, bool) if full_mask else
            pair.fixed_mask if pair.fixed_mask is not None else pair.fixed > 0)
    start = perf_counter()
    result = register(lift(pair.fixed), lift(pair.moving), voxel_spacing=lift_spacing(pair.spacing),
                      mask=lift(mask), final_spacing_mm=final_spacing_mm, levels=levels,
                      affine_iterations=affine_iterations, ffd_iterations=ffd_iterations,
                      bins=bins, max_dim=max_dim, bending_weight=bending_weight,
                      affine_step=affine_step, ffd_step_mm=ffd_step_mm, tolerance=tolerance,
                      device=device, planar=ndim == 2, ffd_norm="max")
    field = lower_field(result.field, ndim)
    warped = apply_field(pair.moving, field)
    seconds = perf_counter() - start
    return MethodOutput(field, warped, seconds, {
        "final_spacing_mm": final_spacing_mm, "levels": levels, "max_dim": max_dim,
        "affine_iterations": affine_iterations, "ffd_iterations": ffd_iterations,
        "ffd_step_mm": ffd_step_mm, "bending_weight": bending_weight, "bins": bins,
        "objective_start": result.history[0], "objective_end": result.history[-1],
        "accepted_steps": len(result.history), "working_shapes": result.working_shapes,
        "device": device})


def load_dlir(checkpoint_path, device: str = "cpu"):
    """Model in eval mode plus its checkpoint dictionary."""
    import torch
    from cnn.devos import DLIR3D

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if checkpoint["config"].get("architecture") != "dlir":
        raise ValueError(f"not a DLIR checkpoint: {checkpoint_path}")
    model = DLIR3D(checkpoint["config"]["stage_specs"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, checkpoint


def dlir(spec, pair: Pair, model, checkpoint, device: str = "cpu") -> MethodOutput:
    """Predict with a trained DLIR model; the field is returned on the pair's grid.

    Network inputs use the checkpoint's preset (its intensity normalization and
    input grid); evaluation uses ``pair`` as loaded by the registry.
    """
    import torch
    from cnn.devos import sample_grid
    from cnn.dlir_data import load_dlir_pair, network_arrays, to_tensors

    config = checkpoint["config"]
    preset = config["preset"]
    torch_device = torch.device(device)
    net_pair = pair if preset in ("auto", "custom") else load_dlir_pair(spec, preset)
    fixed, moving, spacing = network_arrays(net_pair, preset, config.get("input_spacing_mm"))
    fixed_t, moving_t = to_tensors(fixed, moving, torch_device)
    native_shape, native_spacing = lift(pair.fixed).shape, lift_spacing(pair.spacing)
    if torch_device.type == "cuda":
        torch.cuda.synchronize()
    start = perf_counter()
    with torch.inference_mode():
        field, _ = model(fixed_t, moving_t, voxel_spacing=spacing, upto_stage=checkpoint["stage"])
        field = sample_grid(field.permute(0, 4, 1, 2, 3), native_shape,
                            spacing, native_spacing).permute(0, 2, 3, 4, 1)
        field = field * field.new_tensor(spacing) / field.new_tensor(native_spacing)
    if torch_device.type == "cuda":
        torch.cuda.synchronize()
    network_seconds = perf_counter() - start
    field = lower_field(field[0].cpu().numpy(), pair.fixed.ndim)
    warped = apply_field(pair.moving, field)
    return MethodOutput(field, warped, network_seconds, {
        "preset": preset, "stages": len(config["stage_specs"]),
        "trained_through_stage": checkpoint["stage"], "checkpoint_step": checkpoint["step"],
        "similarity": config.get("similarity", "ncc"), "input_spacing_mm": list(spacing),
        "device": device})
