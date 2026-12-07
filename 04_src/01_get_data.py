"""Fetch the PIDS-Bench release at its tag and check every file against its SHA-256.

Run:   python 04_src/01_get_data.py                 (clone the tag and verify)
       python 04_src/01_get_data.py --rebuild-lmsys (also restore the 664 LMSYS rows; needs HF_TOKEN
                                                     and the LMSYS-Chat-1M licence accepted on your own account)
Makes: 02_data/raw/pids_release/ (clone), 02_data/raw/pids_bench_v3/ (verified copies)
Third-party data is never committed to GitHub. .gitignore blocks 02_data/raw/.
"""
import hashlib
import os
import shutil
import subprocess
import sys

from common import ROOT, load_cfg, p, say, next_step

cfg = load_cfg()
rel = cfg["pids_release"]
clone = p(cfg, "pids_repo_dir")
dest = p(cfg, "pids_dir")

if not (clone / ".git").exists():
    say(f"Cloning {rel['repo']} at tag {rel['tag']} (shallow) ...")
    subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", rel["tag"], rel["repo"], str(clone)], check=True)
head = subprocess.run(["git", "-C", str(clone), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
if head != rel["commit"]:
    raise SystemExit(f"Commit {head} does not match the paper's commit {rel['commit']}.\nFix: delete {clone} and run again.")
say(f"  tag {rel['tag']} -> commit {head[:7]} (matches the paper)")

src = clone / "data" / "pids_bench_v3"
bad = 0
for name, want in rel["sha256"].items():
    f = src / name
    got = hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else "MISSING"
    status = "ok" if got == want else "MISMATCH"
    bad += status != "ok"
    (dest / name).parent.mkdir(parents=True, exist_ok=True)
    if status == "ok":
        shutil.copy2(f, dest / name)
    say(f"  {status:8s} {name}")
if bad:
    raise SystemExit(f"{bad} file(s) failed the checksum. Do not continue. Tell your supervisor.")
say("All files match the freeze manifest.")

if "--rebuild-lmsys" in sys.argv:
    if not os.environ.get("HF_TOKEN"):
        raise SystemExit("HF_TOKEN is not set. Accept the LMSYS-Chat-1M licence on Hugging Face, create a token, then set HF_TOKEN.")
    say("Restoring LMSYS rows with the release's own rebuild_restricted.py (streams LMSYS, matches fingerprints) ...")
    subprocess.run([sys.executable, str(clone / "data_builder" / "rebuild_restricted.py"), "--help"], check=False)
    say("Read the help text above, then run the script with the paths it asks for.")
    say("When done, copy the rebuilt hard_benign_test.csv into 02_data/raw/pids_bench_v3/eval_subsets/.")
else:
    say("LMSYS rows are still empty (664 of 872 real-source hard-benign rows). Scripts skip empty rows and report the 208 open rows.")
    say("Run again with --rebuild-lmsys once your licence and HF_TOKEN are ready.")
next_step("python 04_src/02_tfidf_repro.py")
