"""Run train.py or a module with a cap on PyTorch GPU memory.

    GPU_MEM_GB=5 python scripts/gpu_cap.py train.py --dataset acdc ...
    GPU_MEM_GB=5 python scripts/gpu_cap.py -m experiments.benchmark --method dlir ...

The cap applies to PyTorch's allocator on the first visible GPU (set
CUDA_VISIBLE_DEVICES to pick the card). The CUDA context adds roughly 0.3-0.5 GB on
top, so the default leaves that headroom under the requested limit. Running the
target through runpy keeps train.py and the source hashes unchanged.
"""
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

limit_gb = float(os.environ.get("GPU_MEM_GB", "5"))
context_gb = float(os.environ.get("GPU_CONTEXT_GB", "0.5"))
if torch.cuda.is_available():
    total_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    fraction = max(0.05, min(1.0, (limit_gb - context_gb) / total_gb))
    torch.cuda.set_per_process_memory_fraction(fraction, device=0)
    print(f"[gpu_cap] {torch.cuda.get_device_name(0)}: allocator capped at "
          f"{fraction * total_gb:.2f} GB of {total_gb:.1f} GB", flush=True)

args = sys.argv[1:]
if not args:
    sys.exit(__doc__)
if args[0] == "-m":
    sys.argv = [args[1], *args[2:]]
    runpy.run_module(args[1], run_name="__main__", alter_sys=True)
else:
    script = str(Path(args[0]).resolve())
    sys.argv = [script, *args[1:]]
    runpy.run_path(script, run_name="__main__")
