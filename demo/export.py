"""Convert benchmark results into the static data the web demo reads.

    python -m demo.export [--benchmark results/benchmark] [--out demo/web/data]

Writes index.json (protocol, per-dataset summaries, per-pair primary metrics)
and, for each visualized pair, pair.json plus raw little-endian volumes:
uint8 images/labels and det(J) quantized as uint8 over [0, 2].
"""

import argparse
import json
import math
import re
import shutil
from pathlib import Path

import numpy as np

from experiments.protocol import PROTOCOL, rueckert_settings, dlir_settings

METHODS = ("rueckert", "dlir")
# metric key, label, unit, higher is better
PRIMARY = {
    "mnist": ("field_error", "Field error", "mm", False),
    "lungct": ("tre", "Landmark error (TRE)", "mm", False),
    "nlst2023": ("tre", "Keypoint error (TRE)", "mm", False),
    "ixi": ("nmi", "Mutual information (NMI)", "", True),
    "tcia_breast_nact": ("ncc", "Correlation (NCC)", "", True),
}
DEFAULT_PRIMARY = ("dice", "Label overlap (Dice)", "", True)
# Array axis cut by the demo's opening view; axis 1 (coronal) shows breathing motion best.
VIEW_AXIS = {"lungct": 1, "nlst2023": 1, "abdomenctct": 1}


def primary_values(dataset: str, metrics: dict):
    key = PRIMARY.get(dataset, DEFAULT_PRIMARY)[0]
    if key == "dice":
        return metrics.get("dice_before"), metrics.get("dice_after")
    if key == "tre":
        tre = metrics.get("tre")
        return (tre["before_mean_mm"], tre["after_mean_mm"]) if tre else (None, None)
    if key == "field_error":
        match = re.match(r"shift:(-?\d+):(-?\d+)", metrics.get("moving", ""))
        before = math.hypot(int(match.group(1)), int(match.group(2))) if match else None
        return before, metrics.get("field_error_mm")
    return metrics.get(f"{key}_before"), metrics.get(f"{key}_after")


def stats(values):
    values = [v for v in values if v is not None and math.isfinite(v)]
    if not values:
        return None
    array = np.asarray(values, float)
    return {"mean": float(array.mean()), "std": float(array.std()),
            "median": float(np.median(array)), "n": len(values)}


def load_results(folder: Path) -> dict:
    results = {}
    for file in sorted(folder.glob("*.json")) if folder.is_dir() else []:
        record = json.loads(file.read_text(encoding="utf-8"))
        results[record["pair_id"]] = record
    return results


def hd95ish(record: dict):
    """Mean over labels of the max surface distance (Hausdorff), when computed."""
    surfaces = record.get("surface_distances_after")
    if not surfaces:
        return None
    values = [v["hausdorff_mm"] for v in surfaces.values() if v["hausdorff_mm"] is not None]
    return float(np.mean(values)) if values else None


def write_volume(path: Path, array: np.ndarray) -> list[int]:
    np.ascontiguousarray(array).astype(array.dtype.newbyteorder("<"), copy=False).tofile(path)
    return list(array.shape)


def export_thumbnail(source: Path, target: Path, axis: int) -> dict:
    """Fixed-image slice for the dataset picker: most labelled slice, else the middle one."""
    with np.load(source / "base.npz") as data:
        fixed, labels = data["fixed"], data["fixed_seg"]
        spacing = [float(v) for v in data["spacing"]]
    if fixed.ndim == 3:
        index = fixed.shape[axis] // 2
        if labels.size:
            others = tuple(a for a in range(3) if a != axis)
            index = int(np.argmax(np.count_nonzero(labels, axis=others)))
        fixed = fixed.take(index, axis=axis)
        spacing = [v for a, v in enumerate(spacing) if a != axis]
    return {"shape": write_volume(target, fixed), "spacing": spacing}


def export_pair(source: Path, target: Path, dataset: str, records: dict) -> dict | None:
    base = source / "base.npz"
    if not base.is_file():
        return None
    target.mkdir(parents=True, exist_ok=True)
    meta = {"methods": {}}
    with np.load(base) as data:
        meta["spacing"] = [float(v) for v in data["spacing"]]
        meta["shape"] = write_volume(target / "fixed.u8", data["fixed"])
        write_volume(target / "moving.u8", data["moving"])
        meta["labels"] = bool(data["fixed_seg"].size)
        if meta["labels"]:
            for name in ("fixed_seg", "moving_seg"):
                write_volume(target / f"{name}.u8", np.clip(data[name], 0, 255).astype(np.uint8))
    for method in METHODS:
        file = source / f"{method}.npz"
        if not file.is_file():
            continue
        with np.load(file) as data:
            write_volume(target / f"{method}_warped.u8", data["warped"])
            jac = np.clip(np.nan_to_num(data["jacobian"].astype(np.float32), nan=1.0), 0, 2)
            write_volume(target / f"{method}_jac.u8", np.rint(jac / 2 * 255).astype(np.uint8))
            if data["warped_seg"].size:
                write_volume(target / f"{method}_seg.u8",
                             np.clip(data["warped_seg"], 0, 255).astype(np.uint8))
            field = data["field"].astype(np.float32)
            write_volume(target / f"{method}_field.f32", field)
            meta["methods"][method] = {"field_shape": list(field.shape),
                                       "field_step": [int(v) for v in data["field_step"]],
                                       "metrics": summarize_record(dataset, records[method])}
    (target / "pair.json").write_text(json.dumps(meta), encoding="utf-8")
    return meta


def summarize_record(dataset: str, record: dict | None) -> dict | None:
    if record is None or "error" in record:
        return None
    before, after = primary_values(dataset, record)
    return {"primary_before": before, "primary_after": after,
            "ncc_before": record.get("ncc_before"), "ncc_after": record.get("ncc_after"),
            "nmi_before": record.get("nmi_before"), "nmi_after": record.get("nmi_after"),
            "folding": record.get("folding_percent_foreground"),
            "jacobian_std": record.get("jacobian_std_foreground"),
            "hausdorff": hd95ish(record), "seconds": record.get("seconds")}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=Path("results/benchmark"))
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "web" / "data")
    args = parser.parse_args(argv)
    if args.out.exists():
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True)
    index = {"methods": list(METHODS), "datasets": []}
    for dataset, protocol in PROTOCOL.items():
        results = {method: load_results(args.benchmark / dataset / method) for method in METHODS}
        key, label, unit, higher = PRIMARY.get(dataset, DEFAULT_PRIMARY)
        pair_ids = sorted(set().union(*results.values()),
                          key=lambda pid: min(r[pid].get("pair_index", 0)
                                              for r in results.values() if pid in r))
        rows, summary = [], {}
        for pair_id in pair_ids:
            row = {"pair_id": pair_id}
            for method in METHODS:
                row[method] = summarize_record(dataset, results[method].get(pair_id))
            rows.append(row)
        befores = [next((r[m]["primary_before"] for m in METHODS if r[m]), None) for r in rows]
        summary["before"] = stats(befores)
        for method in METHODS:
            done = [r[method] for r in rows if r[method]]
            errors = sum(1 for r in results[method].values() if "error" in r)
            summary[method] = None if not done else {
                "primary": stats([d["primary_after"] for d in done]),
                "ncc": stats([d["ncc_after"] for d in done]),
                "nmi": stats([d["nmi_after"] for d in done]),
                "folding": stats([d["folding"] for d in done]),
                "hausdorff": stats([d["hausdorff"] for d in done]),
                "seconds": stats([d["seconds"] for d in done]), "errors": errors}
        both = [r for r in rows if r["rueckert"] and r["dlir"]
                and r["rueckert"]["primary_after"] is not None and r["dlir"]["primary_after"] is not None]
        sign = 1 if higher else -1
        summary["dlir_wins"] = sum(1 for r in both if sign * (r["dlir"]["primary_after"]
                                                             - r["rueckert"]["primary_after"]) > 0)
        summary["paired"] = len(both)
        viz, thumbnail = [], None
        view_axis = VIEW_AXIS.get(dataset, 0)
        viz_root = args.benchmark / dataset / "viz"
        for folder in sorted(viz_root.iterdir()) if viz_root.is_dir() else []:
            pair_id = next((pid for pid in pair_ids
                            if re.sub(r"[^A-Za-z0-9_.-]+", "_", pid)[:120] == folder.name), folder.name)
            records = {m: results[m].get(pair_id) for m in METHODS}
            meta = export_pair(folder, args.out / dataset / folder.name, dataset, records)
            if meta and meta["methods"]:
                viz.append({"folder": folder.name, "pair_id": pair_id})
                if thumbnail is None:
                    thumbnail = export_thumbnail(folder, args.out / dataset / "thumb.u8", view_axis)
        dlir = dlir_settings(dataset)
        index["datasets"].append({
            "id": dataset, "title": protocol["title"], "dim": protocol["dim"],
            "modality": protocol["modality"], "split": protocol["eval_split"],
            "primary": {"key": key, "label": label, "unit": unit, "higher_is_better": higher},
            "summary": summary, "pairs": rows, "viz": viz,
            "view_axis": view_axis, "thumbnail": thumbnail,
            "settings": {"rueckert": rueckert_settings(dataset),
                         "dlir": {"preset": dlir["preset"], "similarity": dlir["similarity"],
                                  "stages": len(dlir.get("stages", [])) or None}}})
    (args.out / "index.json").write_text(json.dumps(index, allow_nan=False, default=float),
                                         encoding="utf-8")
    print(f"Exported {len(index['datasets'])} datasets to {args.out.resolve()}")


if __name__ == "__main__":
    main()
