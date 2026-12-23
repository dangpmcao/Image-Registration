"""Per-stage DLIR check: metric after each stage on a few evaluation pairs.

    python scripts/diagnose_dlir.py lungct long [n_pairs] [--device cuda]

Prints, for every pair, the identity value and the value after stages 0..K, so a
stage that makes the alignment worse (e.g. the affine stage) stands out.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.evaluate import compute_metrics  # noqa: E402
from data.registry import list_pairs, load_pair  # noqa: E402
from experiments import methods  # noqa: E402
from experiments.protocol import PROTOCOL  # noqa: E402


def score(dataset, metrics):
    if metrics.get("tre"):
        return "tre", metrics["tre"]["after_mean_mm"]
    if metrics.get("dice_after") is not None:
        return "dice", metrics["dice_after"]
    return "ncc", metrics["ncc_after"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    parser.add_argument("run", nargs="?", default="bench")
    parser.add_argument("pairs", nargs="?", type=int, default=4)
    parser.add_argument("--checkpoint", type=Path, help="default results/<ds>/dlir/<run>/best.pt")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    path = args.checkpoint or ROOT / "results" / args.dataset / "dlir" / args.run / "best.pt"
    model, checkpoint = methods.load_dlir(path, args.device)
    stages = checkpoint["config"]["stage_specs"]
    print(f"{path}: {len(stages)} stages, best.pt from stage {checkpoint['stage']} "
          f"step {checkpoint['step']}")
    for i, spec in enumerate(stages):
        print(f"  stage {i}: {spec.get('kind')} target={spec.get('target_spacing_mm')}")
    specs = list_pairs(args.dataset, PROTOCOL[args.dataset]["eval_split"])[:args.pairs]
    rows = []
    for spec in specs:
        pair = load_pair(spec)
        identity = np.zeros((*pair.fixed.shape, pair.fixed.ndim), np.float32)
        name, base = score(args.dataset, compute_metrics(pair, identity, pair.moving, surface=False)[0])
        values, folds = [base], []
        for stage in range(checkpoint["stage"] + 1):
            output = methods.dlir(spec, pair, model, {**checkpoint, "stage": stage}, args.device)
            metrics = compute_metrics(pair, output.field, output.warped, surface=False)[0]
            values.append(score(args.dataset, metrics)[1])
            folds.append(metrics.get("folding_percent_foreground") or 0.0)
            if stage == 0:
                mean_disp = np.abs(output.field).reshape(-1, output.field.shape[-1]).mean(0)
        rows.append(values)
        print(f"{spec.pair_id[:40]:40s} {name}: " + "  ".join(
            f"{label}={value:.3f}" for label, value in
            zip(["identity", *[f"s{i}" for i in range(len(values) - 1)]], values))
            + f"   fold%=" + "/".join(f"{f:.2f}" for f in folds)
            + f"   |stage0 disp| (z,y,x vox)={np.round(mean_disp, 2).tolist()}")
    means = np.mean(np.asarray(rows, float), axis=0)
    print("mean".ljust(40), " ".join(f"{v:.3f}" for v in means))


if __name__ == "__main__":
    main()
