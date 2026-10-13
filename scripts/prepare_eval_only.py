"""Unpack the evaluation splits of SHIQ and PSD (never their training splits).

    uv run --no-project --with libarchive-c --with pillow python -I \\
        scripts/prepare_eval_only.py shiq SHIQ_data_10825.zip
    uv run --no-project --with libarchive-c --with pillow python -I \\
        scripts/prepare_eval_only.py psd PSD_Dataset.rar

Writes $DATASET_DIR/EVAL_ONLY/<NAME>/test/{rgb,diffuse[,specular,mask]}/<id>.png,
read by utilities/real_paired_eval.py. Archive member names only select files:
output paths are built here, never taken from the archive.

SHIQ (Fu et al., CVPR 2021, https://github.com/KosRud/SHIQ): the 1000 test
quadruples <id>_{A,D,S,T}.png = input, diffuse, specular, highlight mask.
PSD (Wu et al., TMM 2021, https://github.com/jianweiguo/SpecularityNet-PSD):
the 893 PSD_val pairs (*_specular = input, *_diffuse = target). PSD_Test is
left out: its 54 "pairs" are misnumbered after #24, #31-37 have no matching
target and #39-54 repeat #1-16 (the official test script reads it unpaired).
"""

import io
import os
import re
import sys

import libarchive
from PIL import Image

ROOT = os.path.join(os.path.expandvars(os.environ.get("DATASET_DIR", "DATA/datasets")), "EVAL_ONLY")


def _members(archive, keep):
    with libarchive.file_reader(archive) as a:
        for entry in a:
            target = keep(entry.pathname)
            if target is not None:
                yield target, b"".join(entry.get_blocks())


def _save(data: bytes, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    image = Image.open(io.BytesIO(data))
    image = image.convert("L" if image.mode in ("1", "L", "P") and "/mask/" in path else "RGB")
    image.save(path)


def shiq(name):
    m = re.fullmatch(r"SHIQ_data_10825/test/(\d+)_([ADST])\.png", name)
    if not m:
        return None
    kind = {"A": "rgb", "D": "diffuse", "S": "specular", "T": "mask"}[m[2]]
    return os.path.join(ROOT, "SHIQ", "test", kind, f"{m[1]}.png")


def _psd_pairs(names):
    """{archive member: output path} for the 893 PSD_val pairs.

    Most inputs and targets share a file name; the Val_IMG_* shots do not
    (consecutive camera frame numbers), so the rest pair in sorted order
    (checked: each input correlates with its target, median r = 0.98).
    """
    image = re.compile(r".*\.(png|jpe?g)$", re.I)
    plan = {}
    base = "PSD_Dataset/PSD_val/PSD_val_"
    a = sorted(n for n in names if n.startswith(base + "specular/") and image.match(n))
    b = sorted(n for n in names if n.startswith(base + "diffuse/") and image.match(n))
    a_name = {os.path.basename(n): n for n in a}
    b_name = {os.path.basename(n): n for n in b}
    same = sorted(set(a_name) & set(b_name))
    pairs = [(a_name[k], b_name[k]) for k in same]
    rest_a = [n for n in a if os.path.basename(n) not in b_name]
    rest_b = [n for n in b if os.path.basename(n) not in a_name]
    assert len(rest_a) == len(rest_b), (len(rest_a), len(rest_b))
    pairs += list(zip(rest_a, rest_b))
    for i, (x, y) in enumerate(pairs):
        plan[x] = os.path.join(ROOT, "PSD", "test", "rgb", f"val_{i:04d}.png")
        plan[y] = os.path.join(ROOT, "PSD", "test", "diffuse", f"val_{i:04d}.png")
    return plan


if __name__ == "__main__":
    which, archive = sys.argv[1], sys.argv[2]
    if which == "psd":
        with libarchive.file_reader(archive) as a:
            plan = _psd_pairs([e.pathname for e in a])
        keep = plan.get
    else:
        keep = shiq
    n = 0
    for path, data in _members(archive, keep):
        _save(data, path)
        n += 1
    print(f"{which}: wrote {n} files under {ROOT}")
