#!/usr/bin/env python3
"""Score the shipped WGSL upscalers on prepared clips, or time them.

Headless Chrome runs `clip-eval.html` on the real GPU; this process serves it
decoded low-resolution frames and scores what comes back against the 1440p
master. Clips come from `tools/v2/prepare.py`.

Metrics, all on full 1440p frames:

* psnr      - over all RGB samples, dB, per frame then averaged.
* ssim      - BT.709 luma, 11x11 Gaussian (sigma 1.5).
* flicker   - mean |e(t) - warp(e(t-1))| in 8-bit luma levels, where e is
              output minus master and warp follows the *master's* optical flow.
              It asks how much the upscaler's error changes from frame to frame
              along the motion. A soft output does not score well merely for
              being soft, and real scene change cancels because it is in both.
* static    - the same quantity restricted to pixels the master moves by less
              than 0.25 px, unwarped: shimmer on things that stand still.
* warp      - mean |out(t) - warp(out(t-1))|, the residual earlier milestones
              reported. It rewards blur, so read it beside `sharp`.
* sharp     - mean gradient magnitude of the output over that of the master.

Flow is Farneback on half-resolution master luma, computed once per clip.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import functools
import http.server
import json
import os
import queue
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request

import cv2
import numpy as np

FFMPEG = os.environ.get("AETHER_FFMPEG", "ffmpeg")
CHROME = os.environ.get("AETHER_CHROME", r"C:\Program Files\Google\Chrome\Application\chrome.exe")
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LR = (1280, 720)
HR = (2560, 1440)
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
METRICS = ("psnr", "ssim", "flicker", "static", "warp", "sharp")
PRESETS = {
    "bilinear": {"baseline": "bilinear"},
    "catmull-rom": {"baseline": "catmull-rom"},
    "neural": {"neural": {}},
}


def decode(path: str, size: tuple[int, int], pix: str, frames: int) -> np.ndarray:
    vf = f"scale=in_range=tv:out_range=pc,format={pix}" if path.endswith(".mp4") else f"format={pix}"
    raw = subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-i", path, "-vf", vf,
                          "-frames:v", str(frames), "-f", "rawvideo", "-pix_fmt", pix, "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(frames, size[1], size[0], -1)


def luma(rgb: np.ndarray) -> np.ndarray:
    return cv2.transform(rgb[..., :3].astype(np.float32), LUMA[None, :])


def gradient(y: np.ndarray) -> float:
    return float(np.abs(np.diff(y, axis=0)).mean() + np.abs(np.diff(y, axis=1)).mean())


def ssim(a: np.ndarray, b: np.ndarray, mb: np.ndarray, vb: np.ndarray) -> float:
    blur = functools.partial(cv2.GaussianBlur, ksize=(11, 11), sigmaX=1.5)
    ma = blur(a)
    va = blur(a * a) - ma * ma
    cov = blur(a * b) - ma * mb
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    return float((((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))).mean())


class Clip:
    """Master frames plus everything derived from them alone."""

    def __init__(self, root: str, ident: str) -> None:
        self.id = ident
        self.dir = os.path.join(root, ident)
        with open(os.path.join(self.dir, "clip.json"), encoding="utf-8") as fh:
            self.frames = json.load(fh)["frames"]
        self.master = decode(os.path.join(self.dir, "master.mkv"), HR, "rgb24", self.frames)
        with cf.ThreadPoolExecutor(8) as pool:
            self.y = list(pool.map(luma, self.master))
            self.sharp = list(pool.map(gradient, self.y))
            stats = list(pool.map(self._stats, self.y))
            self.flow = self._flows(pool)
        self.mean = [s[0] for s in stats]
        self.var = [s[1] for s in stats]
        gx, gy = np.meshgrid(np.arange(HR[0], dtype=np.float32), np.arange(HR[1], dtype=np.float32))
        self.grid = (gx, gy)

    @staticmethod
    def _stats(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        m = cv2.GaussianBlur(y, (11, 11), 1.5)
        return m, cv2.GaussianBlur(y * y, (11, 11), 1.5) - m * m

    def _flows(self, pool: cf.Executor) -> np.ndarray:
        """Flow from frame t to t-1, half resolution, 1/64 px fixed point."""
        path = os.path.join(self.dir, "flow.npy")
        if os.path.exists(path):
            return np.load(path)
        half = [cv2.resize(y, LR, interpolation=cv2.INTER_AREA).astype(np.uint8) for y in self.y]
        flows = pool.map(lambda t: cv2.calcOpticalFlowFarneback(
            half[t], half[t - 1], None, 0.5, 4, 15, 3, 5, 1.2, 0), range(1, self.frames))
        fixed = np.stack([np.clip(f * 64, -32768, 32767).astype(np.int16) for f in flows])
        np.save(path, fixed)
        return fixed

    def motion(self, t: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        f = cv2.resize(self.flow[t - 1].astype(np.float32) / 32, HR, interpolation=cv2.INTER_LINEAR)
        mx, my = self.grid[0] + f[..., 0], self.grid[1] + f[..., 1]
        inside = (mx >= 0) & (my >= 0) & (mx <= HR[0] - 1) & (my <= HR[1] - 1)
        return mx, my, inside, np.hypot(f[..., 0], f[..., 1]) < 0.25

    def score(self, t: int, out: np.ndarray, prev: np.ndarray | None) -> dict[str, float]:
        ref = self.master[t]
        d = cv2.absdiff(out[..., :3].copy(), ref)
        mse = float(cv2.multiply(d, d, dtype=cv2.CV_32F).mean())
        y = luma(out)
        r = {"psnr": 10 * np.log10(255 ** 2 / max(mse, 1e-9)), "ssim": ssim(y, self.y[t], self.mean[t], self.var[t]),
             "sharp": gradient(y) / self.sharp[t]}
        if prev is not None:
            yp = luma(prev)
            mx, my, inside, still = self.motion(t)
            warp = functools.partial(cv2.remap, map1=mx, map2=my, interpolation=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REPLICATE)
            err, errp = y - self.y[t], yp - self.y[t - 1]
            r["flicker"] = float(np.abs(err - warp(errp))[inside].mean())
            r["warp"] = float(np.abs(y - warp(yp))[inside].mean())
            # Too few still pixels make the static figure noise, so it is absent.
            if still.mean() > 0.01:
                r["static"] = float(np.abs(err - errp)[still].mean())
        return r


class Runner:
    """Serves jobs to one browser page and collects what it posts back."""

    def __init__(self, flags: list[str]) -> None:
        self.jobs: queue.Queue = queue.Queue()
        self.blobs: dict[str, bytes] = {}
        self.sink = None
        self.finished = threading.Event()
        self.failure: str | None = None
        self.hello: dict | None = None
        self.perf: list | None = None
        runner = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_: object) -> None:
                pass

            def reply(self, body: bytes) -> None:
                self.send_response(200)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/job":
                    self.reply(json.dumps(runner.jobs.get()).encode())
                else:
                    self.reply(runner.blobs[self.path])

            def do_POST(self) -> None:  # noqa: N802
                body = self.rfile.read(int(self.headers["Content-Length"]))
                url = urllib.parse.urlparse(self.path)
                if url.path == "/frame":
                    q = dict(urllib.parse.parse_qsl(url.query))
                    runner.sink(q["label"], int(q["i"]), body)
                elif url.path == "/hello":
                    runner.hello = json.loads(body)
                elif url.path == "/perf":
                    runner.perf = json.loads(body)
                elif url.path == "/error":
                    runner.failure = body.decode()
                    runner.finished.set()
                elif url.path == "/finished":
                    runner.finished.set()
                self.reply(b"")

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.httpd.handle_error = self._handler_failed
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        port = self.httpd.server_address[1]
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            vite_port = probe.getsockname()[1]
        self.vite = subprocess.Popen(
            ["node", "node_modules/vite/bin/vite.js", "--mode", "benchmark", "--host", "127.0.0.1",
             "--strictPort", "--port", str(vite_port)],
            cwd=REPO, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        page = f"http://127.0.0.1:{vite_port}/clip-eval.html"
        self._await_page(page)
        page += f"?server=http://127.0.0.1:{port}"
        self.profile = tempfile.mkdtemp(prefix="aethervsr-eval-")
        self.chrome = subprocess.Popen(
            [CHROME, "--headless=new", f"--user-data-dir={self.profile}", "--no-first-run",
             "--no-default-browser-check", "--enable-webgpu-developer-features",
             "--disable-background-timer-throttling", "--disable-renderer-backgrounding", *flags, page],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def _await_page(self, page: str) -> None:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and self.vite.poll() is None:
            try:
                with urllib.request.urlopen(page, timeout=30):
                    return
            except OSError:
                time.sleep(0.2)
        self.vite.terminate()
        raise RuntimeError("Vite did not serve the page")

    def _handler_failed(self, *_: object) -> None:
        exc = sys.exc_info()[1]
        # Chrome drops its keep-alive sockets on exit; anything else is a real fault.
        if not isinstance(exc, ConnectionError):
            self.failure = repr(exc)
            self.finished.set()

    def run(self, job: dict, timeout: float) -> None:
        self.finished.clear()
        self.jobs.put(job)
        if not self.finished.wait(timeout):
            raise TimeoutError("the browser page did not finish the job")
        if self.failure:
            raise RuntimeError(self.failure)

    def close(self) -> None:
        self.jobs.put({"type": "done"})
        time.sleep(0.3)
        # Only processes this object started.
        for proc in (self.chrome, self.vite):
            proc.terminate()
        for proc in (self.chrome, self.vite):
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                # Seen once on a busy GPU: a terminated Chrome that the driver held on to.
                print(f"process {proc.pid} is still exiting", file=sys.stderr)
        self.httpd.shutdown()
        time.sleep(1)
        shutil.rmtree(self.profile, ignore_errors=True)


def lr_frames(clip_dir: str, condition: str, frames: int) -> bytes:
    path = os.path.join(clip_dir, f"{condition}.{'mkv' if condition == 'clean' else 'mp4'}")
    return decode(path, LR, "rgba", frames).tobytes()


def quality(runner: Runner, root: str, clips: list[str], conditions: list[str], variants: list[dict]) -> list[dict]:
    rows = []
    for ident in clips:
        clip = Clip(root, ident)
        for condition in conditions:
            blob = f"/lr/{ident}/{condition}"
            runner.blobs[blob] = lr_frames(clip.dir, condition, clip.frames)
            last: dict[str, np.ndarray] = {}
            futures: dict[str, list] = {v["label"]: [] for v in variants}
            with cf.ThreadPoolExecutor(12) as pool:
                # Bounds the frames in flight; each is 15 MB and scoring is slower than the GPU.
                slots = threading.Semaphore(24)

                def sink(label: str, i: int, body: bytes) -> None:
                    slots.acquire()
                    out = np.frombuffer(body, np.uint8).reshape(HR[1], HR[0], 4)
                    fut = pool.submit(clip.score, i, out, last.get(label))
                    fut.add_done_callback(lambda _: slots.release())
                    futures[label].append(fut)
                    last[label] = out

                runner.sink = sink
                runner.run({"type": "quality", "id": ident, "source": {"width": LR[0], "height": LR[1]},
                            "frames": clip.frames, "framesUrl": blob, "variants": variants}, 600)
                for label, futs in futures.items():
                    per = [f.result() for f in futs]
                    row = {"clip": ident, "condition": condition, "variant": label}
                    for m in METRICS:
                        vals = [p[m] for p in per if m in p]
                        row[m] = statistics.fmean(vals) if vals else None
                    rows.append(row)
            del runner.blobs[blob]
        print(f"  {ident}", flush=True)
    return rows


def summary(rows: list[dict], variants: list[str], conditions: list[str]) -> str:
    lines = [f"{'condition':9} {'variant':28} " + " ".join(f"{m:>8}" for m in METRICS)]
    for c in conditions:
        for v in variants:
            sel = [r for r in rows if r["condition"] == c and r["variant"] == v]
            cells = []
            for m in METRICS:
                vals = [r[m] for r in sel if r[m] is not None]
                cells.append(f"{statistics.fmean(vals):8.4f}" if vals else "     n/a")
            lines.append(f"{c:9} {v:28} " + " ".join(cells))
    return "\n".join(lines)


def perf_summary(rounds: list[dict], variants: list[str]) -> str:
    lines = [f"{'variant':28} {'p50 med':>8} {'p50 min':>8} {'p50 max':>8} {'p95 med':>8} {'wall med':>8}  ms"]
    for v in variants:
        sel = [r for r in rounds if r["label"] == v]
        p50 = [r["p50"] for r in sel]
        lines.append(f"{v:28} {statistics.median(p50):8.4f} {min(p50):8.4f} {max(p50):8.4f} "
                     f"{statistics.median(r['p95'] for r in sel):8.4f} "
                     f"{statistics.median(r['wallPerFrameMs'] for r in sel):8.4f}")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("quality", "perf"))
    ap.add_argument("--root", required=True, help="a set directory written by prepare.py")
    ap.add_argument("--clips", nargs="*")
    ap.add_argument("--conditions", nargs="*", default=["clean", "crf18", "crf26", "crf34"])
    ap.add_argument("--variants", nargs="*", default=list(PRESETS),
                    help="preset name, or label=<JSON NeuralUpscalerOptions>")
    ap.add_argument("--rounds", type=int, default=9)
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--chrome-flag", action="append", default=[])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    variants = []
    for spec in args.variants:
        label, _, body = spec.partition("=")
        variants.append({"label": label, **({"neural": json.loads(body)} if body else PRESETS[label])})
    labels = [v["label"] for v in variants]
    clips = args.clips or sorted(d for d in os.listdir(args.root)
                                 if os.path.exists(os.path.join(args.root, d, "clip.json")))
    runner = Runner(args.chrome_flag)
    try:
        if args.mode == "quality":
            data: list = quality(runner, args.root, clips, args.conditions, variants)
            text = summary(data, labels, args.conditions)
        else:
            clip_dir = os.path.join(args.root, clips[0])
            runner.blobs["/lr"] = lr_frames(clip_dir, "crf26", 8)
            runner.run({"type": "perf", "source": {"width": LR[0], "height": LR[1]}, "frames": 8,
                        "framesUrl": "/lr", "variants": variants, "rounds": args.rounds, "warmup": 60,
                        "samples": args.samples}, 900)
            data = runner.perf or []
            text = perf_summary(data, labels)
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({"commit": commit, "browser": runner.hello, "variants": variants, "clips": clips, "rows": data}, fh)
        print(text)
    finally:
        runner.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
