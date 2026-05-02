"""Windows-friendly entry point for train_mab_single.py.

Monkey-patches two upstream issues so training runs on a single 4080:
- Environment.__init__ in utils.py doesn't accept the `args` kwarg that
  train_mab_single.py passes; we make it tolerate (and ignore) it.
- select_gpu(10) in utils.py demands 20 GB free; we override it to honor
  whatever device was passed via --device.
"""
import os
import sys
import runpy

import utils

_orig_env_init = utils.Environment.__init__
def _patched_env_init(self, arms, dataset, preding=False, args=None, **kwargs):
    return _orig_env_init(self, arms, dataset, preding=preding)
utils.Environment.__init__ = _patched_env_init

def _select_gpu_passthrough(_required_memory_gb):
    return 0
utils.select_gpu = _select_gpu_passthrough

import train_mab_single
train_mab_single.select_gpu = _select_gpu_passthrough

out_dir_idx = None
for i, a in enumerate(sys.argv):
    if a == "--out_dir" and i + 1 < len(sys.argv):
        out_dir_idx = i + 1
        break
    if a.startswith("--out_dir="):
        out_dir_idx = i
        break
if out_dir_idx is not None:
    raw = sys.argv[out_dir_idx]
    out_dir = raw.split("=", 1)[1] if raw.startswith("--out_dir=") else raw
    os.makedirs(out_dir, exist_ok=True)

runpy.run_module("train_mab_single", run_name="__main__", alter_sys=True)
