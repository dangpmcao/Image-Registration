"""Pack the DLIR checkpoints behind the reported results into one archive.

    python scripts/pack_checkpoints.py            (on the server, from Image-Registration/)

Writes results/dlir_checkpoints.tar.gz with <dataset>/dlir/final/{best.pt,config.json,
history.jsonl,pairs.json,source.json}. Unpack it into results/ on another machine and use
``--run-name final``. Each checkpoint is compared with the stage and step stored in
results/benchmark/<dataset>/dlir/*.json; a dataset that does not match is left out.
"""
import argparse
import io
import json
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.protocol import PROTOCOL  # noqa: E402

# Training run behind the reported DLIR numbers; every other dataset uses "bench".
RUNS = {"oasis_2d": "long", "oasis_3d": "long", "nlst2023": "long", "abdomenctct": "long",
        "lungct": "fix2", "ixi": "fix2"}
EXTRA = ("config.json", "history.jsonl", "pairs.json")


def check(dataset: str, run: Path, benchmark: Path) -> str | None:
    """Reason why this run is not the one behind the benchmark results, or None."""
    import torch

    if not (run / "best.pt").is_file():
        others = sorted(p.parent.name for p in run.parent.glob("*/best.pt"))
        return f"no {run / 'best.pt'}; available runs: {', '.join(others) or 'none'}"
    checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    records = [json.loads(f.read_text(encoding="utf-8"))
               for f in sorted((benchmark / dataset / "dlir").glob("*.json"))]
    used = next((r["config"] for r in records if "config" in r), None)
    if used is None:
        return f"no DLIR results in {benchmark / dataset / 'dlir'}"
    found = (checkpoint["stage"], checkpoint["step"], config["preset"])
    expected = (used["trained_through_stage"], used["checkpoint_step"], used["preset"])
    if found != expected:
        return f"checkpoint (stage, step, preset) {found} but results used {expected}"
    bending = PROTOCOL[dataset]["dlir"].get("bending", 0.05)
    if config["bending"] != bending:
        return f"checkpoint bending {config['bending']} but protocol has {bending}"
    return None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", choices=list(PROTOCOL), default=list(PROTOCOL))
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--benchmark", type=Path, help="default <results>/benchmark")
    parser.add_argument("--out", type=Path, help="default <results>/dlir_checkpoints.tar.gz")
    args = parser.parse_args(argv)
    benchmark = args.benchmark or args.results / "benchmark"
    out = args.out or args.results / "dlir_checkpoints.tar.gz"
    problems = 0
    with tarfile.open(out, "w:gz") as archive:
        for dataset in args.datasets:
            name = RUNS.get(dataset, "bench")
            run = args.results / dataset / "dlir" / name
            problem = check(dataset, run, benchmark)
            if problem:
                problems += 1
                print(f"SKIPPED {dataset}: {problem}")
                continue
            target = f"{dataset}/dlir/final"
            for file in ("best.pt", *EXTRA):
                if (run / file).is_file():
                    archive.add(run / file, arcname=f"{target}/{file}")
            source = json.dumps({"run_name": name}).encode()
            info = tarfile.TarInfo(f"{target}/source.json")
            info.size = len(source)
            archive.addfile(info, io.BytesIO(source))
            print(f"ok      {dataset}: {name}")
    print(f"{len(args.datasets) - problems}/{len(args.datasets)} datasets -> {out} "
          f"({out.stat().st_size / 1e6:.1f} MB)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
