"""Print a per-dataset comparison of Rueckert vs DLIR from results/benchmark.

    python scripts/summarize.py [results/benchmark]
"""
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from demo.export import DEFAULT_PRIMARY, PRIMARY, load_results, primary_values  # noqa: E402
from experiments.protocol import PROTOCOL  # noqa: E402


def mean(values):
    values = [v for v in values if v is not None and math.isfinite(v)]
    return (sum(values) / len(values), len(values)) if values else (None, 0)


def fmt(value, width=7, digits=3):
    return f"{value:{width}.{digits}f}" if value is not None else " " * (width - 1) + "-"


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "benchmark"
    print(f"{'dataset':17s} {'metric':6s} {'n':>4s} {'before':>7s} {'rueck':>7s} {'dlir':>7s} "
          f"{'dlir>R':>6s} | {'fold% R':>7s} {'fold% D':>7s} | {'sec R':>6s} {'sec D':>6s}  errors")
    for dataset in PROTOCOL:
        key, _, _, higher = PRIMARY.get(dataset, DEFAULT_PRIMARY)
        runs = {m: load_results(folder / dataset / m) for m in ("rueckert", "dlir")}
        errors = {m: sum(1 for r in runs[m].values() if r.get("error")) for m in runs}
        ok = {m: {p: r for p, r in runs[m].items() if not r.get("error")} for m in runs}
        before = mean(primary_values(dataset, r)[0] for r in ok["rueckert"].values() or ok["dlir"].values())[0]
        after = {m: mean(primary_values(dataset, r)[1] for r in ok[m].values()) for m in ok}
        common = sorted(set(ok["rueckert"]) & set(ok["dlir"]))
        wins = 0
        for pair in common:
            r = primary_values(dataset, ok["rueckert"][pair])[1]
            d = primary_values(dataset, ok["dlir"][pair])[1]
            if r is not None and d is not None and ((d > r) if higher else (d < r)):
                wins += 1
        fold = {m: mean(r.get("folding_percent_foreground") for r in ok[m].values())[0] for m in ok}
        sec = {m: mean(r.get("seconds") for r in ok[m].values())[0] for m in ok}
        n = f"{after['rueckert'][1]}/{after['dlir'][1]}"
        print(f"{dataset:17s} {key[:6]:6s} {n:>7s} {fmt(before)} {fmt(after['rueckert'][0])} "
              f"{fmt(after['dlir'][0])} {f'{wins}/{len(common)}':>6s} | {fmt(fold['rueckert'], 7, 2)} "
              f"{fmt(fold['dlir'], 7, 2)} | {fmt(sec['rueckert'], 6, 1)} {fmt(sec['dlir'], 6, 2)}  "
              f"R={errors['rueckert']} D={errors['dlir']}")
    print("\nmetric: dice/ncc/nmi higher is better; tre/field_error (mm) lower is better.")
    print("dlir>R: pairs where DLIR beats Rueckert on the metric.")


if __name__ == "__main__":
    main()
