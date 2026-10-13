"""Why does the detector miss real highlights? (SHIQ / PSD / Hypersim val)

    python scripts/detector_diag.py <config.yaml> <weights.pt> <out_dir> [--ema] [--n 300]

Per set, at the model's input scale (short side IMAGE_SIZE, tiled):
- ranking: average precision of the detector's soft map and of the radiance
  head (max channel) as a detector, over all thresholds; the threshold with
  the best F1 and recall / precision there and at INPAINT_MASK_THRESHOLD;
- recall at INPAINT_MASK_THRESHOLD by brightness of the highlight pixel
  (input luma) and by size of the highlight region (connected components).
Answers: no signal (labels) vs signal below the threshold (calibration), and
which highlights are missed. SHIQ / PSD are evaluation-only: report, never tune.
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from inference_model import load_inference_model
from label_bench import sets
from utilities import real_paired_eval as rpe

BINS = 1000
LUMA = torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
BRIGHTNESS = [0.0, 0.5, 0.7, 0.85, 0.95, 1.01]
SIZES = [0, 50, 500, 5000, 10**9]  # component area in pixels at model scale


def average_precision(pos_hist, neg_hist):
    """AP and the PR curve from score histograms (threshold = bin lower edge)."""
    tp = np.cumsum(pos_hist[::-1])[::-1].astype(np.float64)  # score >= bin
    fp = np.cumsum(neg_hist[::-1])[::-1].astype(np.float64)
    recall = tp / max(1, pos_hist.sum())
    precision = tp / np.maximum(1, tp + fp)
    order = np.arange(len(recall))[::-1]  # high threshold -> low
    r, p = recall[order], precision[order]
    ap = float(np.sum(np.diff(np.concatenate([[0.0], r])) * p))
    return ap, recall, precision


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("weights")
    ap.add_argument("out")
    ap.add_argument("--ema", action="store_true")
    ap.add_argument("--n", type=int, default=300)
    a = ap.parse_args()
    model, cfg, forward = load_inference_model(a.config, a.weights, a.ema)
    size = int(cfg.MODEL.RGB_ENCODER.IMAGE_SIZE)
    thr = float(cfg.INPAINT_MASK_THRESHOLD)
    rows, curves = [], []
    for name, (items, _) in sets(a.n).items():
        hist = {k: np.zeros((2, BINS), np.int64) for k in ("detector", "radiance")}
        bright = np.zeros((2, len(BRIGHTNESS) - 1))  # [detected, total]
        sized = np.zeros((2, len(SIZES) - 1))
        for item in items:
            rgb = rpe._read(item[0])[None]
            gt = rpe._read(item[1])[None]
            if gt.shape[-2:] != rgb.shape[-2:]:
                gt = F.interpolate(gt, size=rgb.shape[-2:], mode="area")
            if item[2] is not None:
                mask = F.interpolate(rpe._read(item[2], "L")[None], size=rgb.shape[-2:], mode="nearest") > 0.5
            else:
                mask = rpe.highlight_mask(rgb, gt, 0.1)
            h, w = rgb.shape[-2:]
            s = size / min(h, w)
            hw = (max(size, round(h * s)), max(size, round(w * s)))
            x = F.interpolate(rgb, size=hw, mode="bicubic", align_corners=False).clamp(0, 1).cuda()
            mask = F.interpolate(mask.float(), size=hw, mode="nearest").cuda() > 0.5
            with torch.no_grad():
                out = rpe.tiled(forward, x, size, keys=("highlight", "radiance"))
            scores = {
                "detector": out["highlight"][:, :1].clamp(0, 1),
                "radiance": out["radiance"].amax(1, keepdim=True).clamp(0, 1),
            }
            for k, sc in scores.items():
                idx = (sc * (BINS - 1)).round().long().view(-1)
                m = mask.view(-1)
                hist[k][0] += torch.bincount(idx[m], minlength=BINS).cpu().numpy()
                hist[k][1] += torch.bincount(idx[~m], minlength=BINS).cpu().numpy()
            det = (scores["detector"] >= thr)[0, 0].cpu().numpy()
            luma = (x * LUMA.to(x)).sum(1)[0].cpu().numpy()
            mk = mask[0, 0].cpu().numpy()
            for i in range(len(BRIGHTNESS) - 1):
                sel = mk & (luma >= BRIGHTNESS[i]) & (luma < BRIGHTNESS[i + 1])
                bright[0, i] += (det & sel).sum()
                bright[1, i] += sel.sum()
            n, lab, stats, _ = cv2.connectedComponentsWithStats(mk.astype(np.uint8), connectivity=8)
            for c in range(1, n):
                area = stats[c, cv2.CC_STAT_AREA]
                i = np.searchsorted(SIZES, area, side="right") - 1
                comp = lab == c
                sized[0, i] += (det & comp).sum()
                sized[1, i] += area
        row = {"set": name, "images": len(items)}
        for k, (pos, neg) in hist.items():
            ap_k, recall, precision = average_precision(pos, neg)
            f1 = 2 * precision * recall / np.maximum(1e-9, precision + recall)
            best = int(np.argmax(f1))
            at = int(round(thr * (BINS - 1)))
            row.update({
                f"{k}_AP": ap_k,
                f"{k}_best_thr": best / (BINS - 1),
                f"{k}_best_f1": f1[best],
                f"{k}_best_recall": recall[best],
                f"{k}_best_precision": precision[best],
                f"{k}_recall@{thr}": recall[at],
                f"{k}_precision@{thr}": precision[at],
                f"{k}_pos_mean_score": float((pos * np.arange(BINS)).sum() / max(1, pos.sum()) / (BINS - 1)),
                f"{k}_neg_mean_score": float((neg * np.arange(BINS)).sum() / max(1, neg.sum()) / (BINS - 1)),
            })
            for t in (0.02, 0.05, 0.1, 0.2, 0.3, 0.5):
                i = int(round(t * (BINS - 1)))
                curves.append({"set": name, "score": k, "threshold": t, "recall": recall[i], "precision": precision[i]})
        for i in range(len(BRIGHTNESS) - 1):
            row[f"recall_luma[{BRIGHTNESS[i]},{min(1.0, BRIGHTNESS[i + 1])})"] = bright[0, i] / max(1, bright[1, i])
            row[f"share_luma[{BRIGHTNESS[i]},{min(1.0, BRIGHTNESS[i + 1])})"] = bright[1, i] / max(1, bright[1].sum())
        for i in range(len(SIZES) - 1):
            row[f"recall_area[{SIZES[i]},{SIZES[i + 1] if SIZES[i + 1] < 10**9 else 'inf'})"] = sized[0, i] / max(1, sized[1, i])
            row[f"share_area[{SIZES[i]},{SIZES[i + 1] if SIZES[i + 1] < 10**9 else 'inf'})"] = sized[1, i] / max(1, sized[1].sum())
        rows.append(row)
        print(f"{name}: {len(items)} images", flush=True)
    os.makedirs(a.out, exist_ok=True)
    df = pd.DataFrame(rows).set_index("set")
    df.to_csv(os.path.join(a.out, "detector_diag.csv"))
    pd.DataFrame(curves).to_csv(os.path.join(a.out, "detector_curves.csv"), index=False)
    pd.set_option("display.width", 200)
    print(df.T.round(3).to_string())
    print(pd.DataFrame(curves).pivot_table(index=["score", "threshold"], columns="set", values=["recall", "precision"]).round(3).to_string())


if __name__ == "__main__":
    main()
