"""Run one paper method over every dataset's evaluation split.

    python -m experiments.benchmark --method rueckert --datasets all --device cpu
    python -m experiments.benchmark --method dlir --datasets all --device cuda \
        --checkpoint-root results --run-name bench

Per-pair metrics go to <output>/<dataset>/<method>/<pair>.json. The first
--viz-pairs pairs also store display volumes for the demo under
<output>/<dataset>/viz/<pair>/ (images as uint8, det(J), a coarse field).
"""

import argparse
import json
import re
import sys
import traceback
from pathlib import Path

import numpy as np
from scipy.ndimage import zoom

from data.evaluate import compute_metrics
from data.registry import list_pairs, load_pair
from experiments import methods
from experiments.protocol import PROTOCOL, rueckert_settings

DISPLAY_MAX = 192      # largest side of stored display volumes
GRID_POINTS = 40       # approximate field samples per axis for grid overlays


def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text)[:120]


def display_factors(shape) -> tuple[float, ...]:
    scale = min(1.0, DISPLAY_MAX / max(shape))
    return tuple(1.0 if n <= 24 else scale for n in shape)


def _resize(array, factors, order):
    if all(f == 1.0 for f in factors):
        return array
    return zoom(array, factors, order=order, grid_mode=False)


def _uint8(image):
    return np.clip(np.rint(np.asarray(image, np.float32) * 255), 0, 255).astype(np.uint8)


def _labels(seg):
    if seg is None:
        return np.zeros(0, np.uint8)
    return np.asarray(seg).astype(np.int16 if np.max(seg) > 255 else np.uint8)


def save_viz(directory: Path, pair, method: str, output, determinant, warped_seg) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    factors = display_factors(pair.fixed.shape)
    spacing = tuple(s / f for s, f in zip(pair.spacing, factors))
    base = directory / "base.npz"
    if not base.is_file():
        np.savez_compressed(
            base, fixed=_uint8(_resize(pair.fixed, factors, 1)),
            moving=_uint8(_resize(pair.moving, factors, 1)),
            fixed_seg=_labels(None if pair.fixed_seg is None else _resize(pair.fixed_seg, factors, 0)),
            moving_seg=_labels(None if pair.moving_seg is None else _resize(pair.moving_seg, factors, 0)),
            spacing=np.asarray(spacing, np.float32))
    field = np.stack([_resize(output.field[..., axis], factors, 1) * factors[axis]
                      for axis in range(pair.fixed.ndim)], axis=-1)
    steps = tuple(max(1, round(n / GRID_POINTS)) for n in field.shape[:-1])
    coarse = field[tuple(slice(None, None, step) for step in steps)]
    np.savez_compressed(
        directory / f"{method}.npz",
        warped=_uint8(_resize(output.warped, factors, 1)),
        warped_seg=_labels(None if warped_seg is None else _resize(warped_seg, factors, 0)),
        jacobian=_resize(determinant, factors, 1).astype(np.float16),
        field=coarse.astype(np.float16), field_step=np.asarray(steps, np.int32))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", choices=("rueckert", "dlir"), required=True)
    parser.add_argument("--datasets", nargs="+", default=["all"])
    parser.add_argument("--output", type=Path, default=Path("results/benchmark"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint-root", type=Path, default=Path("results"),
                        help="DLIR checkpoints at <root>/<dataset>/dlir/<run-name>/best.pt")
    parser.add_argument("--run-name", default="bench")
    parser.add_argument("--max-pairs", type=int, help="Override the protocol's pair cap")
    parser.add_argument("--viz-pairs", type=int, default=6)
    parser.add_argument("--shard", default="0/1", help="i/n: process every n-th pair from i")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    datasets = list(PROTOCOL) if args.datasets == ["all"] else args.datasets
    unknown = set(datasets) - set(PROTOCOL)
    if unknown:
        parser.error(f"unknown datasets: {', '.join(sorted(unknown))}")
    shard, shards = (int(v) for v in args.shard.split("/"))

    for dataset in datasets:
        protocol = PROTOCOL[dataset]
        cap = args.max_pairs or protocol["max_eval_pairs"]
        specs = list_pairs(dataset, protocol["eval_split"])[:cap]
        model = checkpoint = None
        if args.method == "dlir":
            path = args.checkpoint_root / dataset / "dlir" / args.run_name / "best.pt"
            if not path.is_file():
                print(f"[{dataset}] skipped: no checkpoint at {path}", flush=True)
                continue
            model, checkpoint = methods.load_dlir(path, args.device)
        folder = args.output / dataset / args.method
        folder.mkdir(parents=True, exist_ok=True)
        for index, spec in enumerate(specs):
            if index % shards != shard:
                continue
            target = folder / f"{safe_name(spec.pair_id)}.json"
            if target.is_file() and not args.overwrite:
                continue
            try:
                pair = load_pair(spec)
                if args.method == "rueckert":
                    output = methods.rueckert(pair, device=args.device, **rueckert_settings(dataset))
                else:
                    output = methods.dlir(spec, pair, model, checkpoint, args.device)
                label_count = 0 if pair.fixed_seg is None else len(np.unique(pair.fixed_seg))
                metrics, determinant, warped_seg = compute_metrics(
                    pair, output.field, output.warped, surface=0 < label_count <= 8)
                metrics.update(method=args.method, pair_id=spec.pair_id, pair_index=index,
                               split=protocol["eval_split"], seconds=output.seconds,
                               config=output.info)
                if index < args.viz_pairs:
                    save_viz(args.output / dataset / "viz" / safe_name(spec.pair_id), pair,
                             args.method, output, determinant, warped_seg)
            except Exception as error:  # record and continue with the next pair
                metrics = {"dataset": dataset, "method": args.method, "pair_id": spec.pair_id,
                           "pair_index": index, "error": f"{type(error).__name__}: {error}",
                           "traceback": traceback.format_exc()}
            target.write_text(json.dumps(metrics, indent=1, allow_nan=False, default=float) + "\n",
                              encoding="utf-8")
            status = metrics.get("error") or (
                f"dice {metrics['dice_before']}->{metrics['dice_after']} "
                if metrics.get("dice_after") is not None else
                f"tre {metrics['tre']['before_mean_mm']:.2f}->{metrics['tre']['after_mean_mm']:.2f} mm "
                if metrics.get("tre") else
                f"ncc {metrics['ncc_before']:.3f}->{metrics['ncc_after']:.3f} ") + \
                f"({metrics.get('seconds', 0):.1f}s)"
            print(f"[{dataset} {index + 1}/{len(specs)}] {spec.pair_id}: {status}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
