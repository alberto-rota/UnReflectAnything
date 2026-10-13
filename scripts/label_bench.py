"""How good are highlight labels on real photos? (SHIQ / PSD / Hypersim val)

    python scripts/label_bench.py <out_dir> [--n 300] [--teachers dir1,dir2]

Scores label sources against real highlight ground truth:
- positive labellers (heuristics, teacher maps saved as <teacher_dir>/<SET>/<id>.png,
  a model's detector): precision / recall / F1 of the pixels they call highlight;
- exclusion rules (what training leaves unsupervised): "wrong_negative" = share
  of true highlight pixels still supervised as clean, "excluded" = share of
  non-highlight pixels lost from supervision.

Images are resized to the training scale first (SHIQ 448, PSD / Hypersim short
side 896), because the rules are written in pixels at that scale. Thresholds
are chosen on Hypersim val (training data) and only reported on SHIQ / PSD,
which are evaluation-only.
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from utilities import real_paired_eval as rpe
from utilities.material_prior import MaterialPrior, gloss_probability
from utilities.real_highlights import dim_highlight_band, real_highlight_labels

LUMA = torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)


def sets(n):
    hyp = sorted(Path(os.path.expandvars("$DATASET_DIR/HYPERSIM/val/rgb")).glob("*.png"))
    hyp = [(str(p), str(p).replace("/rgb/", "/diffuse/"), None) for p in hyp]
    return {
        "HYPERSIM": (rpe.pick(hyp, n, 1), 896),
        "SHIQ": (rpe.pick(rpe.list_pairs("SHIQ"), n), 448),
        "PSD": (rpe.pick(rpe.list_pairs("PSD"), n), 896),
    }


def load(item, size, dev):
    rgb = rpe._read(item[0])[None]
    gt = rpe._read(item[1])[None]
    if gt.shape[-2:] != rgb.shape[-2:]:
        gt = F.interpolate(gt, size=rgb.shape[-2:], mode="area")
    if item[2] is not None:
        mask = F.interpolate(rpe._read(item[2], "L")[None], size=rgb.shape[-2:], mode="nearest") > 0.5
    else:
        mask = rpe.highlight_mask(rgb, gt, 0.1)
    hw = rpe.model_size(*rgb.shape[-2:], size)
    rgb = F.interpolate(rgb, size=hw, mode="bilinear", antialias=True).clamp(0, 1)
    mask = F.interpolate(mask.float(), size=hw, mode="nearest") > 0.5
    return rgb.to(dev), mask.to(dev)


def tophat(luma, k):
    k = int(k) | 1
    opened = F.max_pool2d(-F.max_pool2d(-luma, k, 1, k // 2), k, 1, k // 2)
    return luma - opened


def grow(m, px):
    return F.max_pool2d(m.float(), 2 * px + 1, 1, px) > 0 if px > 0 else m


def exclusion_rules(rgb, gloss):
    """{name: unsupervised mask} for the current rule and candidate 'unsure' bands."""
    luma = (rgb * LUMA.to(rgb)).sum(1, keepdim=True)
    current = grow(luma >= 0.9, 12)  # DATASET_HIGHLIGHT: 0.9, dilation 25
    matte = F.max_pool2d((gloss >= 0.1).float(), 9, 1, 4) == 0  # MATTE_BRIGHT_NEGATIVES
    trained = current & ~matte  # what training leaves unsupervised today
    rules = {"current": current, "current+matte": trained}
    for c in (0.05, 0.08, 0.12):
        for g in (0.0, 0.3):
            for whiter in (False, True):
                cfg = dict(SPOT_SIZE=31, SPOT_CONTRAST=c, MIN_GLOSS=g, WHITER=whiter, GROW=4)
                name = f"band_spot{c}_gloss{g}" + ("_whiter" if whiter else "")
                rules[name] = trained | dim_highlight_band(rgb, gloss, cfg)
    return rules


def positive_labellers(rgb, gloss):
    luma = (rgb * LUMA.to(rgb)).sum(1, keepdim=True)
    cfg = dict(EVERYDAY=True, MIN_PEAK=0.9, MAX_CHROMA=0.3, SPOT_SIZE=31, MIN_CONTRAST=0.15,
               MIN_CONTRAST_EVERYDAY=0.25, DARK_LUMA=0.1, MAX_DARK=0.3, DARK_WINDOW=41,
               DENSITY_WINDOW=31, MAX_DENSITY=0.6, MAX_AREA=0.05, GROW=2)
    out = {
        "lum>=0.9": luma >= 0.9,
        "r10_rule_everyday": real_highlight_labels(rgb, None, cfg)[0],
        "r10_rule_everyday_gloss0.5": real_highlight_labels(rgb, None, dict(cfg, MIN_GLOSS=0.5), gloss)[0],
    }
    spot = tophat(luma, 31)
    for c in (0.08, 0.12, 0.2):
        out[f"spot{c}_gloss0.3"] = (spot >= c) & (gloss >= 0.3)
    return out


def counts(pred, mask):
    return {
        "tp": (pred & mask).sum().item(),
        "fp": (pred & ~mask).sum().item(),
        "fn": (~pred & mask).sum().item(),
        "tn": (~pred & ~mask).sum().item(),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--teachers", default="", help="dirs holding <SET>/<stem>.png soft maps")
    p.add_argument("--teacher-thresholds", default="0.05,0.1,0.2,0.3")
    a = p.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prior = MaterialPrior().to(dev).eval()
    teachers = [t for t in a.teachers.split(",") if t]
    rows = []
    for name, (items, size) in sets(a.n).items():
        acc = {}
        for item in items:
            rgb, mask = load(item, size, dev)
            gloss = gloss_probability(prior(rgb))
            rules = exclusion_rules(rgb, gloss)
            labels = positive_labellers(rgb, gloss)
            stem = Path(item[0]).stem
            luma = (rgb * LUMA.to(rgb)).sum(1, keepdim=True)
            for t in teachers:
                path = Path(t) / name / f"{stem}.png"
                if path.exists():
                    # Low-resolution maps are upsampled, as training will.
                    m = F.interpolate(rpe._read(str(path), "L")[None].to(dev), size=rgb.shape[-2:], mode="bilinear")
                    tn = Path(t).name
                    for th in map(float, a.teacher_thresholds.split(",")):
                        labels[f"{tn}>{th}"] = m >= th
                        labels[f"{tn}>{th}&lum0.75"] = (m >= th) & (luma >= 0.75)
                        for px in (0, 4):  # teacher "unsure" on top of today's exclusion
                            rules[f"{tn}>{th}_grow{px}"] = rules["current+matte"] | grow(m >= th, px)
            for k, excl in rules.items():
                acc.setdefault(("exclude", k), []).append(counts(excl, mask))
            for k, lab in labels.items():
                acc.setdefault(("positive", k), []).append(counts(lab, mask))
        for (kind, k), cs in acc.items():
            s = {key: sum(c[key] for c in cs) for key in cs[0]}
            r = {"set": name, "kind": kind, "label": k, "images": len(cs)}
            if kind == "exclude":
                r["wrong_negative"] = s["fn"] / max(1, s["tp"] + s["fn"])
                r["excluded"] = s["fp"] / max(1, s["fp"] + s["tn"])
            else:
                r["precision"] = s["tp"] / max(1, s["tp"] + s["fp"])
                r["recall"] = s["tp"] / max(1, s["tp"] + s["fn"])
                r["f1"] = 2 * s["tp"] / max(1, 2 * s["tp"] + s["fp"] + s["fn"])
                r["labelled"] = (s["tp"] + s["fp"]) / max(1, sum(s.values()))
            rows.append(r)
        print(f"{name}: {len(items)} images", flush=True)
    os.makedirs(a.out, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "label_bench.csv"), index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 300)
    for kind in ("exclude", "positive"):
        cols = ["wrong_negative", "excluded"] if kind == "exclude" else ["precision", "recall", "f1", "labelled"]
        print(df[df.kind == kind].pivot(index="label", columns="set", values=cols).round(3).to_string())


if __name__ == "__main__":
    main()
