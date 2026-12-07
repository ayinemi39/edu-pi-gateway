"""Check your machine before any run.

Run:   python 04_src/00_check_env.py
Prints Python and package versions, RAM, disk, GPU, and whether keys are SET (never their values).
"""
import os
import shutil
import sys

from common import ROOT, versions, say, next_step

say("Environment check")
for k, v in versions().items():
    say(f"  {k:13s} {v}")
ok = sys.version_info >= (3, 10)
say(f"  Python 3.10 or later: {'yes' if ok else 'NO - install Python 3.10+'}")
total, used, free = shutil.disk_usage(ROOT)
say(f"  free disk: {free / 1e9:.1f} GB (the real study needs about 10 GB for models and data)")
try:
    import psutil
    say(f"  RAM: {psutil.virtual_memory().total / 1e9:.1f} GB")
except ImportError:
    say("  RAM: psutil not installed (optional)")
try:
    import torch
    if torch.cuda.is_available():
        say(f"  GPU: {torch.cuda.get_device_name(0)}")
    else:
        say("  GPU: none found. Demo and TF-IDF run on CPU. Training needs Colab or Kaggle (Appendix A).")
except ImportError:
    say("  GPU: torch not installed. That is fine for the demo. Install requirements-extra.txt for real training.")
for key in ("HF_TOKEN",):
    say(f"  {key}: {'SET' if os.environ.get(key) else 'not set (needed only for gated downloads: LMSYS, Prompt Guard 2)'}")
next_step("bash run_demo.sh   (or, for the real study: python 04_src/01_get_data.py)")
