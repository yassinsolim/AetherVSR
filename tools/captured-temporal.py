#!/usr/bin/env python3
"""Temporal behaviour on captured motion.

The synthetic harness measured roughly 3x Catmull-Rom sub-pixel response and
called it architectural. That was measured on procedural translation with
known, exact displacement. Real footage has parallax, rolling shutter, motion
blur and compression noise, so the question here is whether that response
shows up as measurable instability on actual camera motion.

Two metrics, both relative to a baseline measured on identical frames:

**Motion-compensated residual.** Warp frame t-1 to frame t using dense optical
flow estimated on the *reference* footage, then measure how much each
upscaler's output changes beyond what the motion explains. Flow is estimated
once per frame pair from the ground-truth HR reference, never from the
upscaled output, so a method cannot influence its own compensation. Flow error
still inflates every method equally, which is why only the *ratio* between
methods is interpreted, never the absolute value.

**Static-region variance.** Find the pixels the flow says did not move, and
measure temporal variance there. On a locked-off region, any variance an
upscaler adds beyond the reference's own is shimmer it invented.

Both are validated on controls first: Catmull-Rom and bilinear must order
sensibly, and a still region must score near the reference floor.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from evaluate import catmull_rom_2x, load_model

try:
    import cv2  # type: ignore
    HAVE_CV2 = True
except ImportError:
    HAVE_CV2 = False


def load_png(path: str) -> torch.Tensor:
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        raw = torch.frombuffer(bytearray(im.tobytes()), dtype=torch.uint8)
        return raw.reshape(h, w, 3).permute(2, 0, 1).float().div_(255.0).unsqueeze(0)


def to_luma(t: torch.Tensor) -> np.ndarray:
    a = t.squeeze(0).permute(1, 2, 0).numpy()
    return (0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]).astype(np.float32)


def warp_forward(img: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """Resamples `img` (at time t) back onto the time t-1 grid.

    `calcOpticalFlowFarneback(prev, cur)` returns FORWARD flow: the pixel at
    (x, y) in prev appears at (x+u, y+v) in cur. So the frame that can be
    compared against prev is cur sampled at grid+flow - not prev sampled at
    grid+flow, which displaces prev a second time in the same direction and
    roughly doubles the apparent motion.

    Independent review caught the original as anti-compensating: it scored
    *worse* than plain frame differencing on every clip tested (10.826 against
    6.789 on maplefest), which is only possible if the compensation is moving
    pixels the wrong way.
    """
    h, w = img.shape
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def gaussian(img: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE)


def ratio(value: float, base: float) -> float | None:
    """`value / base`, or None when the clip gives no base to divide by.

    A static clip has a residual of exactly zero, so the ratio is undefined
    rather than infinite or zero, and JSON has no NaN to record it with.
    """
    return value / base if base else None


def spread(values: list[float | None]) -> dict[str, float | None]:
    """Mean, min and max over the defined values; all None when there are none."""
    defined = [v for v in values if v is not None]
    if not defined:
        return {"mean": None, "min": None, "max": None}
    return {"mean": st.fmean(defined), "min": min(defined), "max": max(defined)}


def shown(value: float | None) -> str:
    return "not measured" if value is None else f"{value:.3f}"


def main() -> int:
    ap = argparse.ArgumentParser(description="Temporal metrics on captured footage.")
    ap.add_argument("--model", required=True)
    ap.add_argument("--root", default="data/captured")
    ap.add_argument("--condition", default="h264_typical")
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--out", default="results/captured-temporal.json")
    args = ap.parse_args()

    if not HAVE_CV2:
        print("opencv not available; install opencv-python-headless to run this", file=sys.stderr)
        return 2

    model, payload = load_model(args.model)
    model.eval()
    with open(os.path.join(args.root, "prepared.json"), encoding="utf-8") as fh:
        prepared = json.load(fh)

    per_clip = {}
    for clip in prepared["clips"]:
        cid = clip["id"]
        root = os.path.join(args.root, "clips", cid)
        mdir, ddir = os.path.join(root, "master"), os.path.join(root, "decoded", args.condition)
        if not os.path.isdir(ddir):
            continue
        names = sorted(os.listdir(mdir))[: args.frames]

        methods = ("reference", "neural", "catmull_rom", "bilinear")
        controls = ("reference_blur0p5", "reference_blur1p0")
        residual: dict[str, list[float]] = {m: [] for m in (*methods, *controls)}
        static_var = {m: [] for m in methods}
        sharpness = {m: [] for m in methods}

        prev = None
        for name in names:
            ref = load_png(os.path.join(mdir, name))
            lr = load_png(os.path.join(ddir, name))
            with torch.no_grad():
                frames = {
                    "reference": ref,
                    "neural": model(lr).clamp(0, 1),
                    "catmull_rom": catmull_rom_2x(lr),
                    "bilinear": F.interpolate(lr, scale_factor=2, mode="bilinear", align_corners=False).clamp(0, 1),
                }
            cur = {m: to_luma(v) for m, v in frames.items()}
            # Output sharpness of each method, in the same units, every frame.
            # The residual ratio responds strongly to spatial frequency, so two
            # models cannot be compared on it without knowing how sharp each one
            # is: a softer model scores a lower residual for no temporal reason.
            # The existing blur control establishes that sensitivity but is only
            # ever applied to the reference, so it never caught this between two
            # models.
            for m in methods:
                gy = np.abs(np.diff(cur[m], axis=0)).mean()
                gx = np.abs(np.diff(cur[m], axis=1)).mean()
                sharpness[m].append(float((gx + gy) / 2))
            if prev is not None:
                # Flow from the reference only, so no method compensates itself.
                flow = cv2.calcOpticalFlowFarneback(
                    (prev["reference"] * 255).astype(np.uint8),
                    (cur["reference"] * 255).astype(np.uint8),
                    None, 0.5, 3, 21, 3, 5, 1.2, 0,
                )
                mag = np.linalg.norm(flow, axis=2)
                still = mag < 0.25
                for m in methods:
                    # Bring frame t back onto the t-1 grid and compare there.
                    warped = warp_forward(cur[m], flow)
                    residual[m].append(float(np.mean(np.abs(prev[m] - warped)) * 255.0))
                    if still.sum() > 1000:
                        static_var[m].append(float(np.mean((cur[m][still] - prev[m][still]) ** 2) * 255.0 * 255.0))

                # Sharpness control. Blurring the reference cannot change the
                # footage's true temporal consistency - it is the same footage -
                # so any residual drop is the metric responding to spatial
                # frequency rather than to instability. Without this the ratio
                # cannot be read as a temporal cost at all.
                for sigma, key in ((0.5, "reference_blur0p5"), (1.0, "reference_blur1p0")):
                    warped = warp_forward(gaussian(cur["reference"], sigma), flow)
                    residual[key].append(
                        float(np.mean(np.abs(gaussian(prev["reference"], sigma) - warped)) * 255.0)
                    )
            prev = cur

        if not residual["neural"]:
            continue
        entry = {m: {"mcResidual": st.fmean(residual[m])} for m in (*methods, *controls)}
        # How much of a residual gap is purchasable by blurring alone.
        entry["blurControl0p5OverReference"] = ratio(
            entry["reference_blur0p5"]["mcResidual"], entry["reference"]["mcResidual"]
        )
        entry["blurControl1p0OverReference"] = ratio(
            entry["reference_blur1p0"]["mcResidual"], entry["reference"]["mcResidual"]
        )
        for m in methods:
            if static_var[m]:
                entry[m]["staticRegionVariance"] = st.fmean(static_var[m])
            if sharpness[m]:
                entry[m]["sharpness"] = st.fmean(sharpness[m])
        over_catmull = ratio(entry["neural"]["mcResidual"], entry["catmull_rom"]["mcResidual"])
        # Express both quantities as excess over Catmull-Rom, since the residual
        # ratio already is one. If a method's excess residual is simply
        # proportional to its excess sharpness, there is nothing left to call a
        # temporal difference: the metric is reading spatial frequency.
        cat_sharp = entry["catmull_rom"].get("sharpness")
        if cat_sharp:
            excess_sharp = (entry["neural"]["sharpness"] - cat_sharp) / cat_sharp
            excess_resid = None if over_catmull is None else over_catmull - 1.0
            entry["neuralExcessSharpnessOverCatmull"] = excess_sharp
            entry["neuralExcessResidualOverCatmull"] = excess_resid
            entry["excessResidualPerExcessSharpness"] = (
                excess_resid / excess_sharp
                if excess_resid is not None and abs(excess_sharp) > 1e-9 else None
            )
        entry["neuralOverCatmullResidual"] = over_catmull
        entry["neuralOverReferenceResidual"] = ratio(
            entry["neural"]["mcResidual"], entry["reference"]["mcResidual"]
        )
        entry["catmullOverReferenceResidual"] = ratio(
            entry["catmull_rom"]["mcResidual"], entry["reference"]["mcResidual"]
        )
        per_clip[cid] = entry
        print(
            f"  {cid[:38]:<38} residual ref {entry['reference']['mcResidual']:6.3f}  "
            f"catmull {entry['catmull_rom']['mcResidual']:6.3f}  neural {entry['neural']['mcResidual']:6.3f}  "
            f"neural/catmull {shown(over_catmull)}",
            file=sys.stderr,
        )

    if not per_clip:
        raise SystemExit(
            f"no clip under {args.root!r} has two or more frames decoded for "
            f"--condition {args.condition!r}; nothing was measured"
        )

    clips = list(per_clip.values())
    ratios = [v["neuralOverCatmullResidual"] for v in clips if v["neuralOverCatmullResidual"] is not None]
    over_catmull_spread = spread(ratios)
    report = {
        "schema": "aethervsr.captured-temporal/1",
        "model": os.path.basename(args.model),
        "condition": args.condition,
        "method": (
            "Dense Farneback flow estimated on the HR reference only; each method's own output "
            "is warped by that flow and the residual measured. Flow error inflates every method "
            "equally, so only ratios between methods are interpreted."
        ),
        "controls": {
            "flowError": (
                "catmullOverReferenceResidual: how much residual is flow error rather than "
                "upscaler behaviour."
            ),
            "sharpness": (
                "Blurring the reference cannot change the footage's real temporal consistency, so "
                "any residual drop measures the metric's response to spatial frequency. If the "
                "blur control moves the score as much as the methods do, the ratio cannot be read "
                "as a temporal cost."
            ),
        },
        "perClip": per_clip,
        "aggregate": {
            "neuralOverCatmullResidual": {
                "mean": over_catmull_spread["mean"], "median": st.median(ratios) if ratios else None,
                "min": over_catmull_spread["min"], "max": over_catmull_spread["max"],
                "clipsWorseThanCatmull": sum(1 for r in ratios if r > 1.0), "clips": len(ratios),
                "clipsWithoutRatio": len(clips) - len(ratios),
            },
            "catmullOverReferenceResidual": {
                "mean": spread([v["catmullOverReferenceResidual"] for v in clips])["mean"],
            },
            "blurControl0p5OverReference": spread([v["blurControl0p5OverReference"] for v in clips]),
            "blurControl1p0OverReference": spread([v["blurControl1p0OverReference"] for v in clips]),
            "neuralSharpness": {"mean": st.fmean(v["neural"]["sharpness"] for v in clips)},
            "catmullSharpness": {"mean": st.fmean(v["catmull_rom"]["sharpness"] for v in clips)},
            "excessResidualPerExcessSharpness": {
                "mean": spread([v.get("excessResidualPerExcessSharpness") for v in clips])["mean"],
                "note": (
                    "Excess motion-compensated residual divided by excess output sharpness, both "
                    "relative to Catmull-Rom. Two models landing on the same value means their "
                    "residual difference is explained by sharpness alone, and neither is more "
                    "temporally stable than the other."
                ),
            },
        },
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1, allow_nan=False)
    print(f"\nneural/catmull residual ratio: mean {shown(over_catmull_spread['mean'])}, "
          f"worse on {report['aggregate']['neuralOverCatmullResidual']['clipsWorseThanCatmull']}/{len(ratios)} clips",
          file=sys.stderr)
    print(f"wrote {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
