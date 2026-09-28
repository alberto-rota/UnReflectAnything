"""Generate domain contact sheets for the fixed frozen/prior experiment."""

import json
import argparse
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--candidate", default="prior_residual_no_refiner")
parser.add_argument("--baseline", default="frozen_decoder")
parser.add_argument(
    "--root",
    type=Path,
    default=Path(__file__).resolve().parents[1] / "DATA/visual_review_v2",
)
args = parser.parse_args()
root = args.root
manifest = json.loads((root / "manifest.json").read_text())
for domain in sorted({c["domain"] for c in manifest["cases"]}):
    cases = [c for c in manifest["cases"] if c["domain"] == domain]
    sheet = Image.new("RGB", (960, 260 * len(cases)), "#202020")
    draw = ImageDraw.Draw(sheet)
    for row, case in enumerate(cases):
        paths = [
            root / args.baseline / case["id"] / "input.png",
            root / args.baseline / case["id"] / "output.png",
            root / args.candidate / case["id"] / "output.png",
        ]
        for col, (path, title) in enumerate(
            zip(paths, ["Input", args.baseline, args.candidate])
        ):
            with Image.open(path) as im:
                pic = ImageOps.contain(im.convert("RGB"), (320, 230))
            sheet.paste(
                pic,
                (
                    col * 320 + (320 - pic.width) // 2,
                    row * 260 + 25 + (230 - pic.height) // 2,
                ),
            )
            draw.text(
                (col * 320 + 4, row * 260 + 4), case["id"] + " " + title, fill="white"
            )
    sheet.save(root / args.candidate / f"contact_{domain}.jpg")
