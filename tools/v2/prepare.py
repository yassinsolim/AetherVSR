#!/usr/bin/env python3
"""Prepare captured clips for the v2 temporal and compression evaluation.

Uses the geometry, colour contract, start times and H.264 settings of
`tools/captured.py`, with two differences:

* Sources are read by HTTP range seek instead of downloaded whole. A run needs
  one second of each file and the sources total several gigabytes.
* Masters are stored as one lossless RGB file per clip, not a PNG directory.

The two sets have different roles and must not be mixed:

* `dev`   - clips from the *training* pool. Every constant was tuned on these.
* `test`  - the 18 clips of `data/captured` and `data/captured-faces`. Reported,
  never tuned on. Not the 17-clip confirmation set of M5.5, which stays untouched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

FFMPEG = os.environ.get("AETHER_FFMPEG", "ffmpeg")
UA = "AetherVSR/0.2 (https://github.com/yassinsolim/AetherVSR) evaluation"
HR = (2560, 1440)
LR = (1280, 720)
FPS = 24

DEV_IDS = (
    "lowlight-mick-jagger-dancing-to-the-crowd-2024-04-28",
    "texture-easton-lodge-walled-kitchen-garden-wall-scan-lit",
    "urban-ferry-terminal-eq",
    "text-northeast-corridor-line-solari-board-at-secaucus",
    "nature-squirrels-at-point-pleasant-park",
    "faces-cemetery-speech-997052",
    "motion-charlwood-music-festival-2026-surrey-england",
    "motion-climbing-andalucia-sector-rajo-de-mija-arrampica",
    "nature-korkeakoski-waterfalls",
    "urban-interior-of-yevropeisky-shopping-mall-26",
)
DEV_START = 2.0

COLOUR = ["-pix_fmt", "yuv420p", "-color_range", "tv", "-colorspace", "bt709",
          "-color_primaries", "bt709", "-color_trc", "bt709"]
TO_RGB = "scale=in_range=tv:out_range=pc,format=rgb24"
CRFS = {"crf18": 18, "crf26": 26, "crf34": 34}


def load(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def clip_list(which: str) -> list[dict]:
    if which == "dev":
        by_id = {c["id"]: c for c in load("data/captured-train-v2/manifest.json")["clips"]}
        return [{"id": i, "url": by_id[i]["source_url"], "start": DEV_START, "crop": None} for i in DEV_IDS]
    out = []
    for root in ("data/captured", "data/captured-faces"):
        urls = {c["id"]: c["source_url"] for c in load(f"{root}/manifest.json")["clips"]}
        for c in load(f"{root}/prepared.json")["clips"]:
            out.append({"id": c["id"], "url": urls[c["id"]], "start": c["start_seconds"], "crop": c["activeAreaCrop"]})
    return out


def distinct_frames(clip: dict, frames: int) -> list[bytes]:
    """The first `frames` distinct images; repeated transcode frames are dropped."""
    pre = f"crop={clip['crop']}," if clip["crop"] else ""
    vf = (f"{pre}scale={HR[0]}:{HR[1]}:force_original_aspect_ratio=increase:flags=lanczos,"
          f"crop={HR[0]}:{HR[1]},{TO_RGB}")
    proc = subprocess.Popen(
        [FFMPEG, "-hide_banner", "-loglevel", "error", "-user_agent", UA, "-ss", str(clip["start"]),
         "-i", clip["url"], "-frames:v", str(frames * 4), "-vf", vf, "-fps_mode", "passthrough",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    size = HR[0] * HR[1] * 3
    seen: set[bytes] = set()
    kept: list[bytes] = []
    while len(kept) < frames:
        data = proc.stdout.read(size)
        if len(data) != size:
            break
        digest = hashlib.sha256(data).digest()
        if digest not in seen:
            seen.add(digest)
            kept.append(data)
    proc.stdout.close()
    proc.kill()
    proc.wait()
    return kept


def prepare(clip: dict, root: str, frames: int) -> dict:
    out = os.path.join(root, clip["id"])
    done = os.path.join(out, "clip.json")
    if os.path.exists(done):
        return load(done)
    os.makedirs(out, exist_ok=True)
    for attempt in range(4):
        data = distinct_frames(clip, frames)
        if len(data) == frames:
            break
        time.sleep(5 * 2 ** attempt)
    else:
        raise RuntimeError(f"extracted {len(data)} of {frames} frames")
    master = os.path.join(out, "master.mkv")
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                    "-s", f"{HR[0]}x{HR[1]}", "-r", str(FPS), "-i", "-", "-c:v", "libx264rgb", "-qp", "0",
                    "-preset", "veryfast", master], input=b"".join(data), check=True)
    sizes = {}
    scale = f"scale={LR[0]}:{LR[1]}:flags=area"
    base = [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-i", master]
    subprocess.run([*base, "-vf", f"{scale},format=rgb24", "-c:v", "libx264rgb", "-qp", "0",
                    os.path.join(out, "clean.mkv")], check=True)
    for name, crf in CRFS.items():
        path = os.path.join(out, f"{name}.mp4")
        subprocess.run([*base, "-vf", f"{scale},format=yuv420p", *COLOUR, "-c:v", "libx264", "-crf", str(crf),
                        "-preset", "medium", "-g", "48", "-threads", "1", path], check=True)
        sizes[name] = round(os.path.getsize(path) * 8 * FPS / frames / 1000)
    record = {**clip, "frames": frames, "fps": FPS, "bitrateKbps": sizes,
              "masterSha256": hashlib.sha256(b"".join(data)).hexdigest()}
    with open(done, "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=1)
    return record


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("set", choices=("dev", "test"))
    ap.add_argument("--root", required=True, help="output directory, outside the repository")
    ap.add_argument("--frames", type=int, default=24)
    args = ap.parse_args()
    failed = 0
    for clip in clip_list(args.set):
        try:
            r = prepare(clip, os.path.join(args.root, args.set), args.frames)
            print(f"{clip['id']}: {r['bitrateKbps']} kbps", flush=True)
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAILED {clip['id']}: {exc}", file=sys.stderr, flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
