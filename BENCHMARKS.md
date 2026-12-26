# BENCHMARKS.md

Every number in this file was measured on the machine its section names. Nothing
here is estimated, extrapolated, or carried over from another project. Where a
measurement could not be taken, the row says so.

See `AGENTS.md` §2 and §3 for the rules this file exists to enforce.

## v2 - Faster shaders and temporal accumulation, RTX 5080

Windows 11 build 26300, Core i9-14900KF, GeForce RTX 5080 16 GB (driver 621.47),
headless Chrome 159.0.8154.113, WebGPU on D3D12 with `shader-f16` and
`timestamp-query`. "Old" is `d2c682c`; "new" is `8694ae7`. Nothing here was run on
Apple hardware, so the effect of either change on the M5 is **not measured**.

### GPU time per 1280x720 -> 2560x1440 frame

Five trials per build, builds alternating. Each trial takes 9 rounds of 200
timestamped frames after 60 warm-up frames, variants interleaved. The span brackets
the whole upscale stage from the first convolution (or the baseline's draw) to the
end of the blit into an offscreen `bgra8unorm` target. Decode, external-texture
import, page compositing and display are excluded. Values are the median over trials
of the trial's median, with the lowest and highest trial in brackets.

| Upscaler | Old p50 ms | New p50 ms | Change | Old p95 ms | New p95 ms |
|---|---:|---:|---:|---:|---:|
| Bilinear | 0.0128 [0.0128-0.0128] | 0.0127 [0.0127-0.0127] | - | 0.0132 | 0.0132 |
| Catmull-Rom | 0.0364 [0.0364-0.0365] | 0.0363 [0.0362-0.0363] | - | 0.0371 | 0.0368 |
| Neural, f16 | 1.0852 [1.0851-1.0852] | **0.8261** [0.8255-0.8268] | **-23.9%** | 1.7489 | 1.4218 |
| Neural, fp32 | 1.1596 [1.1588-1.1601] | 0.9375 [0.9356-0.9393] | -19.2% | 1.8366 | 1.6151 |
| Neural + temporal, f16 | n/a | 1.3148 [1.3146-1.3150] | +21.2% vs old f16 | n/a | 2.1242 |
| Neural + temporal, fp32 | n/a | 1.4119 [1.4102-1.4122] | +21.8% vs old fp32 | n/a | 2.2551 |

The temporal pass costs 0.489 ms, more than the shader work saves. The web harness
turns it on, so its default frame is slower than before; with it off the frame is
faster. p95 varies far more between trials than p50 because the desktop and an idle
local model share this GPU.

The saving comes from two changes. The head folds its nine taps into the four
distinct source pixels they hit, and the stem reads its input once per workgroup
tile. Against the old f16 shaders on four frames, the output differs by at most
1/255 in 0.98% of samples.

Reading storage buffers directly in the body convolutions, with no workgroup tile,
was faster still (0.8092 against 0.8752 ms, in a run without exclusive use of the
GPU). It is not shipped: it makes about three times as many buffer reads per pixel,
and its cost on other GPUs is not measured.

### Real playback, 720p60 H.264

The bundled 4-second clip, looped in the harness at 1440x900, external-texture
import, f16, headless at 60 Hz. Each configuration has eight 10-second windows over
four page loads, order rotated. GPU figures cover the last 240 frames of a window
and here include sampling the external texture. Median over windows, range in
brackets:

| Configuration | GPU p50 ms | GPU p95 ms | Decoder presented fps | Rendered fps |
|---|---:|---:|---:|---:|
| Catmull-Rom, old | 0.059 [0.059-0.060] | 0.061 | 59.64 | 57.37 [46.81-58.84] |
| Neural, old | 1.077 [1.076-1.077] | 1.130 | 59.55 | 54.95 [51.70-57.24] |
| Neural, new | 0.822 [0.820-0.823] | 0.994 | 59.60 | 52.32 [43.90-54.86] |
| Neural + temporal, new | 1.278 [1.276-1.279] | 1.533 | 59.66 | 55.56 [48.35-58.34] |
| Neural + temporal + slider, new | 1.278 [1.276-1.280] | 1.466 | 59.66 | 55.42 [50.87-58.40] |

**No frame-rate improvement is claimed, and a steady 60 fps was not reached.**
Every configuration skipped frames, including Catmull-Rom at 0.06 ms, and rendered
fps does not follow GPU cost: the temporal pass costs more yet rendered more than
the network alone. The upscaler is therefore not the ceiling in this setup. The
cause was not found, and a visible window was not tested.

### Quality on held-out clips

18 clips from `data/captured` and `data/captured-faces`, 24 frames each, scored
against 1440p masters. The inputs are the lossless 720p downscale ("clean") and
H.264 at three CRFs. No constant was tuned on them, and this is not the 17-clip
confirmation set used for M5.5. The browser runs the shipped shaders; Python
computes the scores (`tools/v2/evaluate.py`). Means over clips:

| Input | Upscaler | PSNR dB | SSIM | Flicker | Static flicker | Sharpness |
|---|---|---:|---:|---:|---:|---:|
| clean | Bilinear | 35.3873 | 0.9596 | **0.8092** | 0.2163 | 0.7168 |
| clean | Catmull-Rom | 36.9253 | 0.9714 | 0.8412 | **0.2061** | 0.8067 |
| clean | Neural, old | 38.5200 | 0.9755 | 0.9611 | 0.2363 | 0.8853 |
| clean | Neural, new | 38.5198 | 0.9755 | 0.9609 | 0.2358 | 0.8851 |
| clean | Neural + temporal | **38.5822** | **0.9757** | 0.8626 | 0.2533 | 0.8714 |
| CRF 18 | Bilinear | 33.7115 | 0.9470 | **1.1363** | **0.3957** | 0.7156 |
| CRF 18 | Catmull-Rom | 34.5812 | 0.9567 | 1.2036 | 0.4036 | 0.8051 |
| CRF 18 | Neural, old | 35.9128 | 0.9640 | 1.2498 | 0.3994 | 0.8648 |
| CRF 18 | Neural, new | 35.9122 | 0.9640 | 1.2494 | 0.3988 | 0.8646 |
| CRF 18 | Neural + temporal | **36.0276** | **0.9647** | 1.1407 | 0.4009 | 0.8543 |
| CRF 26 | Bilinear | 32.5548 | 0.9282 | **1.3164** | **0.4365** | 0.6769 |
| CRF 26 | Catmull-Rom | 33.1172 | 0.9355 | 1.3871 | 0.4437 | 0.7548 |
| CRF 26 | Neural, old | 34.0216 | 0.9431 | 1.4248 | 0.4446 | 0.8072 |
| CRF 26 | Neural, new | 34.0210 | 0.9431 | 1.4245 | 0.4441 | 0.8071 |
| CRF 26 | Neural + temporal | **34.1055** | **0.9440** | 1.3438 | 0.4456 | 0.8012 |
| CRF 34 | Bilinear | 30.4589 | 0.8879 | **1.5313** | **0.4890** | 0.6079 |
| CRF 34 | Catmull-Rom | 30.6755 | 0.8910 | 1.5955 | 0.4972 | 0.6655 |
| CRF 34 | Neural, old | 31.0603 | 0.8964 | 1.6096 | 0.5000 | 0.6928 |
| CRF 34 | Neural, new | 31.0600 | 0.8964 | 1.6094 | 0.4996 | 0.6927 |
| CRF 34 | Neural + temporal | **31.0980** | **0.8971** | 1.5704 | 0.5001 | 0.6916 |

- **Flicker** is the mean change of the error from one frame to the next, following
  the master's motion, in 8-bit levels. Lower is better. A blurrier image can still
  score lower, so read it next to sharpness.
- **Static flicker** is the same without motion compensation, only where the
  master moves less than 0.25 pixels.
- **Sharpness** is gradient energy relative to the master.

Clips on which the temporal pass improves on the new shaders alone, of 18:

| Input | PSNR | Flicker | Static flicker |
|---|---:|---:|---:|
| clean | 13 | 10 | 1 |
| CRF 18 | 18 | 18 | 8 |
| CRF 26 | 18 | 18 | 6 |
| CRF 34 | 18 | 18 | 5 |

What this supports, and what it does not:

- On compressed input, neural output with the temporal pass flickers less than
  Catmull-Rom. On clean input it still flickers slightly more. Bilinear flickers
  least everywhere and is much blurrier.
- It does not steady static areas. There the measure gets slightly worse.
- The PSNR gain on compressed video is small: 0.12, 0.08 and 0.04 dB.
- It costs sharpness, between 0.001 and 0.014.
- The worst clip on clean input loses 0.98 dB
  (`reunion-artemis-ii-crew-welcomed-home`). On compressed input no clip loses PSNR.

### Ghosting

A 400-pixel object crosses a still wall, scored only on pixels uncovered within
the last three frames. Error is RMSE in 8-bit levels:

| Speed, output px per frame | Neural | Neural + temporal |
|---:|---:|---:|
| 4 | 7.334 | 7.574 |
| 16 | 5.912 | 5.964 |
| 48 | 6.013 | 6.037 |
| 96 | 5.832 | 5.848 |

So ghosting is small but not zero; the largest change to any one sample is 21 to 23
levels. No trail was visible in the enlarged crops that were inspected. On the first
frame after a scene cut PSNR moves from 33.735 to 33.68 dB.

### Measured and not shipped

**Heavier or looser history.** Ten development clips, taken from the training pool,
with an earlier version of the pass that did not adjust history for brightness
changes. "Trust" is the luma mismatch at which history starts to fade and is dropped.

| Input | Weight, trust | PSNR dB | Flicker | Sharpness |
|---|---|---:|---:|---:|
| clean | none | 35.0905 | 1.7059 | 0.8652 |
| clean | 0.50, 0.008/0.03 | 35.0151 | 1.4947 | 0.8427 |
| clean | 0.65, 0.008/0.03 | 34.8447 | 1.4916 | 0.8367 |
| clean | 0.65, 0.004/0.016 | 34.8976 | 1.6050 | 0.8526 |
| clean | 0.65, 0.016/0.06 | 34.6162 | 1.4908 | 0.8226 |
| CRF 26 | none | 30.6549 | 2.6989 | 0.7913 |
| CRF 26 | 0.50, 0.008/0.03 | 30.7753 | 2.3980 | 0.7757 |
| CRF 26 | 0.65, 0.008/0.03 | 30.7774 | 2.3519 | 0.7718 |
| CRF 26 | 0.65, 0.004/0.016 | 30.7302 | 2.4871 | 0.7834 |
| CRF 26 | 0.65, 0.016/0.06 | 30.7584 | 2.3057 | 0.7620 |

**Deblocking, deringing and detail clamping.** Four development clips, without the
temporal pass, filters simulated in Python around the shipped network. PSNR in dB,
with sharpness in brackets:

| Filter | clean | CRF 18 | CRF 26 | CRF 34 |
|---|---:|---:|---:|---:|
| None | 35.2963 (0.8686) | 32.5058 (0.8313) | 29.7716 (0.7755) | 26.1501 (0.6535) |
| Before: bilateral | 35.1601 (0.8552) | 32.4700 (0.8179) | 29.7663 (0.7638) | 26.1561 (0.6442) |
| Before: directional dering | 35.0096 (0.8414) | 32.4078 (0.8047) | 29.7506 (0.7527) | not measured |
| After: bilateral | 35.2228 (0.8441) | 32.4848 (0.8078) | 29.7676 (0.7547) | 26.1527 (0.6373) |
| After: clamp to source 3x3 range | 35.1412 (0.8241) | 32.3990 (0.7956) | 29.7265 (0.7487) | 26.1521 (0.6390) |
| After: same clamp, 10 levels of slack | 35.3235 (0.8598) | 32.5096 (0.8245) | 29.7720 (0.7708) | 26.1525 (0.6514) |
| After: residual coring | 35.6044 (0.8682) | 32.5122 (0.8351) | 29.7561 (0.7784) | 26.1431 (0.6576) |
| After: blend 15% Catmull-Rom | 35.6052 (0.8479) | 32.5778 (0.8140) | 29.7949 (0.7621) | 26.1664 (0.6459) |

No filter gains more than 0.08 dB on compressed input. The clamp with slack gains
at most 0.004 dB there. The blend gains the most, but it lowers PSNR on the faces
clip at every CRF and costs 0.008 to 0.021 of sharpness. No restoration stage ships.

### Reproducing v2

```bash
python tools/v2/prepare.py test --root clips
python tools/v2/prepare.py dev --root clips
python tools/v2/evaluate.py quality --root clips/test --variants catmull-rom neural 'temporal={"temporal":true}' --out quality.json
python tools/v2/evaluate.py perf --root clips/dev --variants bilinear catmull-rom neural 'temporal={"temporal":true}' --out perf.json
```

## M13 Phase 2 - Native Local Playback, Partial

Apple M5 / Mac17,2,24GiB, macOS26.6.2 build25G83, Xcode27.0 build27A266a,
SDK27.0, Swift6.4. Source `c20e066971a3c7c4c3f0d81bb561f624e485e3c8`.
Native AVFoundation420v BT.709 ingest, nearest2x baseline and Metal presentation;
no browser. Committed720p30 H.264 fixture, complete AVPlayer loops. Display
maximum120Hz, requested60Hz, backing scale2; GPU timestamps available.
WindowVisible=true but windowKey=false/occlusionVisible=false in all recorded
heartbeats. This is an **occluded failed trial, not a foreground benchmark**.

| Binding case |Wall window s|Unique frames|Overall fps|Final20 fps|Age p95/max ms|Outcome|
|---|---:|---:|---:|---:|---:|---|
| Baseline30 |60.033667|110|1.832305|1.75|981.263103 /985.343416|FAIL|
| Neural30 |not measured|not measured|not measured|not measured|not measured|NOT_RUN|
| All baseline/neural60 |not measured|not measured|not measured|not measured|not measured|NOT_RUN|
| Ten-minute neural soak |not measured|not measured|not measured|not measured|not measured|NOT_RUN|

Five elapsed warmup seconds produced only11 useful frames, below116 required.
The29fps overall/final floors and66.667/250ms age bounds fail. Every loop gap
remains in the denominator. Software age is originating item time minus decoded
PTS at presentation opportunity, not physical scanout latency. No favorable rerun.

Descriptive baseline active-GPU-path p50/p95/max:3.532000/3.839542/4.159625ms,
110 completed samples over the full window. Each sample sums its own ingest,
nearest-compute and presentation-render intervals; queue/display gaps, decode,
CPU logging and physical display are excluded. This headroom does not qualify
cadence or replace neural timing. Foreground performance, observer cost and
causation of the recorded long presentation waits are unresolved. Thermal state
was nominal; no sustained thermal claim. Audio tracks are absent from both clips.
[34-section report](docs/M13-PHASE2-NATIVE-PLAYBACK.md) and
[replayable evidence index](results/m13-phase2-playback.json).

## M13 Phase 1.5 - Optimized Native Metal

Measured Apple M5 / Mac17,2, 24 GiB, macOS 26.6.2 build 25G83, Xcode 27.0
build 27A266a, SDK 27.0, Swift 6.4. Code
`523217d336e92f60efae7bcd89bc4489c5012b6d`, candidate F selected prospectively
at `a6c4ea73d2eee5921dd6ad853a96cdd2147205af` after the complete fixed B-G sweep.
Exact production C16D2 f16; 1280x720 tiled trusted RGB to 2560x1440 RGBA8.
No codec, import, display-refresh, drawable or presentation scope applies.

| Binding run | GPU p50 ms | GPU p95 ms | GPU max ms | Valid samples | Wall observation ms |
|---|---:|---:|---:|---:|---:|
| 1 | 3.921708 | 4.458015 | 4.757042 | 60/60 | 256.835292 |
| 2 | 3.932604 | 4.451823 | 4.554542 | 60/60 | 255.409125 |

Ten warmups precede each independent process/engine run. Timestamps bracket
one whole-graph command buffer containing four fused compute passes, including
RGBA conversion. Compilation, allocation, upload, CPU readback, decoding and
presentation are excluded. Thermal state was nominal before, after and at
every recorded completion. These short windows are not a sustained thermal soak.
Both fixed <=8 ms p50 / <=10 ms p95 targets pass: **METAL REALTIME BACKEND
QUALIFIED**, isolated measured-M5 inference only, not 60 FPS video playback.

Configured fast f16 buffers: 88,487,010 bytes plus 14,745,600 logical output
texture bytes, excluding driver overhead. All six candidate outcomes, exact
numerical errors, selection rationale and raw hashes are retained in the
[28-section report](docs/M13-PHASE1.5-METAL-OPTIMIZATION.md) and
[compact evidence](results/m13-phase15-metal.json). Phase-1 results below are
unchanged, not relabeled optimized results. No WebGPU API speedup ratio or
Phase-2 integration claim follows.

## M13 Phase 1 - Offline Native Metal

Measured 2026-09-22 on Apple M5 (Mac17,2), 24 GiB, macOS 26.6.2 build 25G83,
Xcode 27.0 build 27A266a / SDK 27.0 / Swift 6.4. Source
`f370d6ccac90779aa1028589f08904a5e59dcaf2`. Exact production C16D2, planar
1280x720 tiled trusted input to 2560x1440 output; no codec, video import,
drawable, display-refresh or presentation scope. No browser participates in
native execution. GPU command-buffer timestamps were available for all samples.

| Precision | GPU p50 ms | GPU p95 ms | GPU max ms | Samples | Observation window ms |
|---|---:|---:|---:|---:|---:|
| f32 | 83.980375 | 84.548329 | 84.898750 | 60 | 5058.778042 |
| f16 | 65.852229 | 66.653373 | 67.086625 | 60 | 3970.640292 |

Ten warmups precede each whole-graph series. Each sample brackets all unfused
convolution/tanh/nearest/residual/clamp/RGBA operations in one completed command
buffer. Compilation, allocation, upload, CPU readback, decode, ingest and
presentation are excluded. This is not real-time 720p performance or an
equivalent-scope comparison with the optimized historical WebGPU pass.
No tuning followed the slow result. Both precision golden/parity gates and
post-window finite/range/RGBA checks pass. Separate stage-isolated results,
their 60-sample windows, raw hashes and limitations are in the
[22-section report](docs/M13-PHASE1-METAL.md) and
[compact evidence](results/m13-phase1-metal.json).

## Benchmark record format

A benchmark result is only meaningful with its environment. Record all of:

| Field | Why it matters |
|---|---|
| Machine, SoC, memory | GPU architecture dominates every number here |
| OS and build | Media stack and Metal version |
| Browser and exact build | WebGPU and decoder behaviour changes between builds |
| Display refresh rate | Caps presented FPS; measure it, do not assume 60 |
| Window state | A backgrounded tab throttles timers and suspends rVFC entirely |
| Clip: codec, container, resolution, frame rate, source | Decode cost and cadence are codec-dependent |
| Import path | `importExternalTexture` vs `copyExternalImageToTexture` |
| Upscaler id | e.g. `baseline-catmull-rom` |
| GPU timestamp availability | Without `timestamp-query` there is no honest processing time |
| Measurement scope | Exactly what the timestamps bracket, and what they exclude |
| Sample count and window | An average over 12 frames is not a benchmark |

The **copy benchmark JSON** button emits everything in that list that is
observable from a web page: adapter identity and features, limits, canvas
format, DPR, document visibility and focus, clip path and decoded size,
playback rate, import path, upscaler, run duration, aggregation windows, and
all measurements. Machine, SoC, OS build, browser build and display refresh
rate are **not** web-exposed; the record lists them under `manualFields` and
they must be filled in by hand. See `benchmarkRecord()` in `src/main.ts`; the
schema id is `aethervsr.benchmark/1`.

### Metric definitions

| Metric | Definition | Trap it avoids |
|---|---|---|
| `presented fps` | Frames the compositor presented per second, from rVFC `presentedFrames` deltas | Not the same as decoded frames |
| `rendered fps` | Frames this pipeline actually upscaled per second | Diverges from presented when we miss callbacks |
| `skipped frames` | Presented frames that never reached a callback: `max(0, presentedDelta - 1)` summed, so a counter reset on seek or loop contributes zero rather than a negative | Distinct from decoder drops |
| `decoder drops` | `getVideoPlaybackQuality().droppedVideoFrames`, reported as a **delta since the last stats reset** (the underlying counter is cumulative from media load and cannot be zeroed) | A *different counter* from `skipped frames`, with a different definition; never subtract one from the other |
| `gpu upscale` | GPU execution time of the upscale render pass, from `timestamp-query` | Not CPU time, not frame time |
| `cpu per frame` | Main-thread wall time for the frame: the import call, command recording, and submit | Not GPU time. It excludes decode, compositing and present, so it is not "the frame's cost" either |
| `decode latency` | rVFC `processingDuration`: packet-submit to frame-ready | A **latency that includes decoder queueing**, not a per-frame cost. The decoder runs ahead of presentation, so this can exceed the frame interval by a wide margin while nothing is wrong. Never add it to upscale time. This document publishes no decode-latency figures |
| `callback lag` | `now - presentationTime` at callback entry | Negative values are normal (callback can precede the recorded presentation instant) |

### Measurement scope, stated explicitly

- **External import path:** the timestamps bracket the upscale render pass.
  AetherVSR records no separate import pass, so this is the full cost of the
  work *we* encode — but any GPU work the browser performs inside
  `importExternalTexture()` is outside the bracket and was not observed.
- **Copy fallback path:** the timestamps bracket the render pass **only**.
  `copyExternalImageToTexture()` is a queue operation outside our command
  encoder and cannot be bracketed by our pass timestamps, so its cost is
  **excluded**. Copy-path and external-path numbers therefore measure different
  things and must not be ranked against each other as total stage cost. The
  overlay and the JSON export both carry this caveat inline.

### Known measurement caveats

- Chromium quantises WebGPU timestamp values for fingerprinting resistance.
  Individual samples are coarse; aggregate over hundreds of frames. The initial
  Milestone 1 runs use n=240 samples; later sections state their own windows.
- rVFC caps callback rate at the lesser of the video frame rate and the
  browser's paint rate. A 30 fps clip cannot demonstrate 60 fps operation.
- **A backgrounded or occluded window invalidates the run.** rVFC stops firing
  and `setTimeout` is clamped to 1 s. The harness must be frontmost.

## Environment for the initial Milestone 1 runs

| Field | Value |
|---|---|
| Machine | MacBook Pro, Apple M5, 24 GB unified memory |
| Display | 3024x1964 Retina, `devicePixelRatio` 2 |
| Measured paint rate | 59.2 Hz (`requestAnimationFrame` over 5 s, in the benchmarked window) |
| OS | macOS 26.6.2 (build 25G83) |
| Browser | Google Chrome for Testing 152.0.7977.42 |
| Launch flags | `--remote-debugging-port`, `--no-first-run`, `--enable-unsafe-webgpu`, `--autoplay-policy=no-user-gesture-required` |
| Window state | Headful, foregrounded via CDP `Page.bringToFront` before each run |
| WebGPU adapter | `apple` / `metal-3` (`device` and `description` masked by Chrome) |
| Preferred canvas format | `bgra8unorm` |
| `timestamp-query` | Available and used |
| Output | 2560x1440 in every run (exact 2x of 1280x720) |
| Warm-up | 5 s of playback, then counters reset |
| Run duration | 30 s after reset |
| Rate aggregation | `presented fps` / `rendered fps` are trailing 1 s sliding windows, sampled at the end of the run |
| Timing aggregation | Each timing statistic is over the trailing **240 samples**, not the whole run. At ~60 fps that is roughly the last 4 s; at 30 fps roughly the last 8 s. `framesRendered`, `skipped` and `decoder drops` are cumulative over the full 30 s |
| Date | 2026-09-01 |

Clips are the committed deterministic test patterns in `public/media/`,
generated by `tools/make-test-clip.html` (see README).

## Results

**Scope for the Milestone 1 tables in this section:** each `GPU upscale` figure brackets the
upscale render pass only. On external rows AetherVSR encodes no other GPU
work, but browser-internal import work is outside the bracket and unmeasured.
On the copy-fallback row the `copyExternalImageToTexture` upload is also
outside the bracket. Rows are therefore not directly rankable across import
paths. FPS columns are means over the full run; timing columns aggregate the
trailing 240 samples.

### 720p60 → 1440p, H.264 (the 60 fps target case)

| Upscaler | Import | Presented fps | Rendered fps | Frames | Skipped | Decoder drops | GPU upscale (ms) | 60 Hz budget | Scope |
|---|---|---:|---:|---:|---:|---:|---|---:|---|
| Catmull-Rom 9-tap | external | 59.7 | 59.3 | 1779 | 13 | 13 / 1792 | 3.90 avg · p50 3.93 · p95 4.52 · max 5.49 | 23.4% | render pass; no other AetherVSR GPU work |
| Bilinear | external | 59.7 | 59.5 | 1786 | 6 | 6 / 1792 | 0.86 avg · p50 0.81 · p95 1.96 · max 4.29 | 5.1% | render pass; no other AetherVSR GPU work |
| Catmull-Rom 9-tap | copy fallback | 59.7 | 59.3 | 1779 | 13 | 12 / 1792 | 1.55 avg · p50 1.47 · p95 3.11 · max 4.48 | 9.3% | **render pass only, excludes import copy** |

`cpu per frame` was 0.11–0.13 ms average in all three runs.

The pipeline tracks a 60 fps source essentially frame for frame at the measured
59.2 Hz paint rate: 1779–1786 frames upscaled in 30 s, with 6–13 presented
frames skipped over the whole run (0.3–0.7%).

### 720p60 → 1440p, VP9

| Upscaler | Import | Presented fps | Rendered fps | Frames | Skipped | Decoder drops | GPU upscale (ms) | 60 Hz budget |
|---|---|---:|---:|---:|---:|---:|---|---:|
| Catmull-Rom 9-tap | external | 59.9 | 59.5 | 1785 | 12 | 10 / 1797 | 2.43 avg · p50 2.32 · p95 3.59 · max 4.46 | 14.6% |

### 720p30 → 1440p

| Clip | Upscaler | Import | Presented fps | Rendered fps | Frames | Skipped | Decoder drops | GPU upscale (ms) | 60 Hz budget |
|---|---|---|---:|---:|---:|---:|---:|---|---:|
| VP9 | Catmull-Rom 9-tap | external | 29.9 | 29.9 | 899 | 0 | 0 / 898 | 2.55 avg · p50 2.37 · p95 4.09 · max 5.82 | 15.3% |
| VP9 | Bilinear | external | 29.9 | 29.9 | 898 | 0 | 0 / 899 | 0.48 avg · p50 0.36 · p95 1.38 · max 4.04 | 2.9% |
| H.264 | Catmull-Rom 9-tap | external | 30.1 | 30.1 | 903 | 0 | 0 / 903 | 4.64 avg · p50 4.42 · p95 6.50 · max 8.25 | 27.8% |

At 30 fps the pipeline is frame-perfect: zero skipped frames and zero decoder
drops over 30 s in all three runs.

### Re-verification run — 2026-09-02

Independent re-run of the two H.264 60 fps rows above on the same machine and
browser, after the Milestone 1 audit. Recorded separately rather than replacing
the originals: the run-to-run spread is itself information.

| Upscaler | Import | Presented fps | Rendered fps | Frames | Skipped | Decoder drops | GPU upscale (ms) | 60 Hz budget | Duration |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| Catmull-Rom 9-tap | external | 59.7 | 59.3 | 1778 | 13 | 13 / 1791 | 3.79 avg · p50 3.54 · p95 5.57 · max 8.13 | 22.7% | 30 s |
| Bilinear | external | 59.7 | 59.3 | 1778 | 13 | 13 / 1792 | 0.91 avg · p50 0.59 · p95 2.23 · max 5.90 | 5.4% | 30 s |

`cpu per frame` 0.14–0.15 ms avg; `decode latency` ~101 ms avg (queueing, not
cost). Input 1280x720 H.264/MP4 at 60 fps, output 2560x1440, exact 2x.

Averages agree with the originals to within 0.11 ms (Catmull-Rom 3.79 vs 3.90)
and 0.05 ms (bilinear 0.91 vs 0.86); p95 and max are noisier, as expected from
a 240-sample trailing window on a quantised timer. Frame delivery is
indistinguishable. **The original rows above remain the reference figures.**

## Observations

**The upscaler is not the bottleneck.** Bilinear costs 0.86 ms and Catmull-Rom
3.90 ms on the same 60 fps clip — a 4.5x difference in stage cost — yet both
upscale within seven frames of each other over 30 s (1786 vs 1779). A stage
consuming 5–23% of the frame interval leaves the frame rate unchanged, which is
the evidence needed before attributing any frame drop to the upscaler.

**Sampling an external texture repeatedly is expensive.** On the same H.264
clip and the same kernel, nine taps cost 3.90 ms through `texture_external` but
1.55 ms through an ordinary `texture_2d<f32>`. The likely mechanism is that
each `textureSampleBaseClampToEdge` on a multi-planar external texture samples
the planes and performs colour conversion, so a 9-tap kernel pays for that nine
times — but that mechanism is inferred from the specification, not measured
here. **This comparison is also not a total-cost ranking**: the copy path's own
upload is not in its number. It is evidence about per-tap sampling cost only,
and it is the reason `ARCHITECTURE.md` expects a multi-tap neural stage to want
a one-time ingest pass. Quantifying the copy itself is Milestone 2 work.

**Codec changes upscale cost, and the cause is not established.** The identical
Catmull-Rom kernel at identical resolution measured 4.64 ms on H.264 and
2.55 ms on VP9 at 30 fps. The plausible explanation is a different decoded
pixel format reaching the external texture, but this was not verified and is
recorded as an open question, not a conclusion.

## Superseded measurements — not results

The figures in this section are **not** AetherVSR benchmark results. They were
measured on the recorded hardware but against a test asset that has since been
replaced, so they are kept only as the record of a diagnosis. Nothing here may
be quoted as a result. See `AGENTS.md` §3.

**A generated clip's frame cadence is part of the experiment.** The first
60 fps test clips were captured with a `setTimeout`-paced loop. Because
`MediaRecorder` timestamps frames by wall clock, their presentation timestamps
scattered between 15 and 21 ms with frequent 31–33 ms gaps (measured from rVFC
`mediaTime` deltas). Chrome could not align them to vsync and presented only
46–50 fps *regardless of which upscaler ran* — which reads exactly like a
pipeline that cannot keep up, and would have been reported as a hard 60 fps
limitation. Re-pacing the generator on `requestAnimationFrame` put the
timestamps on the display grid; the same configurations then reached
58.7–59.5 fps with the committed clips, as reported above.

The lesson, and the reason this is recorded: when a frame rate ceiling does not
move as the cost of the stage under test changes by 5x, the ceiling is
somewhere else — and the test asset is part of the apparatus.

## Not measured

These were not obtained and must not be inferred:

- **Image quality.** No PSNR/SSIM/LPIPS/VMAF comparison was run. Bilinear and
  Catmull-Rom are compared on cost only. Quality metrics need a reference
  pipeline that does not exist yet.
- **Cost of `copyExternalImageToTexture`.** Not bracketable by our render-pass
  timestamps; see above.
- **Whether Chromium took its internal zero-copy branch.** `isZeroCopy` is only
  exposed under `WebGPUDeveloperFeatures`, which was not enabled. "external
  import path" here means we called `importExternalTexture()`, not that no copy
  occurred inside the browser.
- **Hardware vs software decode.** Not observable from the page; would need
  `chrome://media-internals`. No claim is made either way.
- **Other browsers.** Only Chrome for Testing 152 was run. Safari and Firefox
  were not tested at all; no claim is made about either.
- **Other GPUs, and power draw.** Single machine, no power instrumentation.
- **Sustained thermal behaviour.** Longest measurement window was 30 s.

## Milestone 2 — feasibility spike measurements

Same machine and browser as above (MacBook Pro, Apple M5, 24 GB; macOS 26.6.2
build 25G83; Chrome for Testing 152.0.7977.42; adapter `apple`/`metal-3`).
Date 2026-09-02. Run from `bench.html`, which is a separate Vite entry point so
none of this code ships in the Milestone 1 harness.

Device limits recorded for these runs: `maxStorageBufferBindingSize`
134,217,728 (128 MiB), `maxBufferSize` 268,435,456, `maxComputeInvocationsPerWorkgroup`
256, `maxComputeWorkgroupStorageSize` 16,384. `timestamp-query` and
`shader-f16` both available.

### External-texture ingest

720p60 H.264 clip, live rVFC loop, both passes timed with independent
`timestamp-query` sets in the same command encoder, n=240 trailing samples.

| Mode | Consumer | ingest (ms) | upscale (ms) | total GPU (ms) |
|---|---|---:|---:|---:|
| direct | bilinear — 1 external tap | — | 0.882 | 0.882 |
| direct | Catmull-Rom — 9 external taps | — | 3.765 | 3.765 |
| ingest `rgba8unorm` | bilinear — 1 2D tap | 0.357 | 0.510 | 0.867 |
| ingest `rgba8unorm` | Catmull-Rom — 9 2D taps | 0.391 | 1.312 | **1.703** |
| ingest `rgba16float` | bilinear — 1 2D tap | 0.447 | 0.643 | 1.090 |
| ingest `rgba16float` | Catmull-Rom — 9 2D taps | 0.359 | 1.128 | 1.487 |

Both totals now cover all GPU work AetherVSR encodes, so unlike the Milestone 1
comparison these rows *are* rankable against each other.

Differencing the two filters within a mode isolates the marginal cost of eight
extra taps:

| Sampling domain | 8 extra taps cost | per tap |
|---|---:|---:|
| `texture_external` | 2.883 ms | **≈0.360 ms** |
| `texture_2d<f32>` from `rgba8unorm` | 0.802 ms | **≈0.100 ms** |
| `texture_2d<f32>` from `rgba16float` | 0.485 ms | ≈0.061 ms |

**Caveat on that derivation:** bilinear and Catmull-Rom differ by more than tap
count — the cubic also evaluates weights and clamps — so the per-tap figures
are upper bounds that attribute all of the difference to sampling. The
direction and rough magnitude are robust; the exact numbers are not.

The ingest pass costs ~0.36–0.45 ms and saves ~0.26 ms per subsequent tap, so
it pays for itself at roughly two taps. A 3x3 convolution reads nine times per
output pixel per input channel, which is far past that break-even.

### 3x3 convolution throughput

1280x720, planar storage buffers, median of 40 timed dispatches after 8
warm-up dispatches. Every kernel was first verified against a CPU reference. The fp32 variant
passes 9 cases at ≤1.5e-7 absolute error. The fp16 variant is verified
separately against the same fp32 reference at a tolerance appropriate to half
precision: 4 cases, absolute error 0.0006–0.006, growing with accumulation
depth (144 MACs at 16→16) exactly as half precision predicts.

Channel sweep, `blockX=4`, workgroup 8x8, ReLU:

| Case | Precision | GMAC/dispatch | median (ms) | GMAC/s |
|---|---|---:|---:|---:|
| 3 → 16 | fp32 | 0.40 | 1.966 | 202.5 |
| 16 → 16 | fp32 | 2.12 | 11.207 | 189.5 |
| 28 → 28 | fp32 | 6.50 | 34.800 | 186.9 |
| 48 → 48 | fp32 | 19.11 | **rejected** | — |
| 16 → 16 | fp16 | 2.12 | 8.585 | 247.3 |
| 28 → 28 | fp16 | 6.50 | 26.411 | 246.2 |
| 48 → 48 | fp16 | 19.11 | 77.070 | 248.0 |
| 52 → 52 | fp16 | 22.43 | 90.964 | 246.6 |

**48→48 fp32 at 720p is not slow, it is impossible on this device as
configured.** One activation tensor is 176,947,200 bytes against a 128 MiB
`maxStorageBufferBindingSize`, so the bind group is rejected. Dawn's message
notes the *adapter* supports up to 4,294,967,292 bytes and the higher limit can
be requested in `requiredLimits` at device creation — this is a Chrome default,
not a hardware ceiling. fp16 halves the tensor and fits.

Tuning sweep, 16→16 at 720p:

| Configuration | Precision | median (ms) | GMAC/s |
|---|---|---:|---:|
| `blockX=1`, 8x8 | fp32 | 13.763 | 154.3 |
| `blockX=2`, 8x8 | fp32 | 12.321 | 172.3 |
| `blockX=4`, 8x8 | fp32 | 11.403 | 186.2 |
| `blockX=8`, 8x8 | fp32 | 12.911 | 164.5 |
| `blockX=4`, 16x16 | fp32 | 10.945 | 194.0 |
| `blockX=4`, 32x2 | fp32 | **10.224** | **207.7** |
| `blockX=8`, 8x8 | fp16 | 10.027 | 211.8 |
| `blockX=4`, 16x16 | fp16 | **8.585** | **247.3** |

Best measured: **207.7 GMAC/s fp32, 247.3 GMAC/s fp16** — fp16 is worth about
1.3x. Tuning within this kernel family moves the result by only ~1.3x from
worst to best, so the family itself is the limit, not the parameters.

**Why it is slow.** The reported `GB/s` column in the raw results counts each
activation element once and is therefore a floor. The traffic the kernel
actually issues is 14.7M outputs x 144 taps x 4 B ≈ 8.5 GB per dispatch, which
at 11.4 ms is ≈745 GB/s of load requests. The kernel is bound on redundant
global loads: it has no shared-memory tiling and no cooperative loading, and
relies entirely on cache for reuse.

### ONNX Runtime Web, native WebGPU execution provider

`onnxruntime-web` 1.29.0, `/webgpu` entry point (the native EP, not JSEP).
Model is a single `Conv` 16→16 3x3 pad 1 with bias plus `Relu` at 1280x720 —
deliberately the same arithmetic as the 16→16 row above. 20 iterations,
ORT-owned output tensors disposed each iteration.

| Output location | session create (ms) | first inference (ms) | steady median (ms) | mean | min | max | What the timing covers |
|---|---:|---:|---:|---:|---:|---:|---|
| `cpu` | 233.3 | 95.9 | 34.70 | 35.44 | 32.3 | 49.4 | End-to-end; GPU completion forced by the output download |
| `gpu-buffer`, no fence | 5.5 (warm) | 14.0 | 13.20 | 13.26 | 12.2 | 15.2 | Submission latency only — **not** inference time |
| `gpu-buffer`, fenced | 225.0 | 77.9 | **20.10** | 20.02 | 18.8 | 25.1 | Queue-completion latency; first run fenced on the same terms |

The middle row is retained deliberately as a caution. Timing `await
session.run()` with a GPU-resident output measures submission, because ORT's
native EP ends a run by flushing to the queue and returning; nothing waits.
Awaiting `queue.onSubmittedWorkDone()` on ORT's own device inside the timed
interval adds 6.5 ms of previously invisible GPU work. Reporting 13.2 ms as an
inference cost would have understated it by a third.

Remaining scope caveats on the 20.1 ms figure:

1. **It still includes a CPU→GPU upload of the 56.3 MB input tensor on every
   iteration.** Making the input GPU-resident needs `Tensor.fromGpuBuffer`,
   which this spike did not implement.
2. It is a *queue*-completion latency: everything submitted to that queue, not
   provably only this inference. On an idle single-session page that is the
   inference plus its upload, but the bound is not tight.
3. It is still not directly comparable to the 8.585 ms WGSL figure, which is
   GPU pass time from `timestamp-query` with the input already resident.

**What remains unmeasured.** ORT's *compute-only* cost on this device is not
known. The 20.1 ms figure and our 8.585 ms WGSL figure have different scopes —
one is queue-completion including a 56.3 MB upload, the other is GPU pass time
with the input already resident — and subtracting an estimated upload to force
them onto a common scale would be inventing a number. **No performance ranking
between ORT and hand-written WGSL is drawn here.** Settling it requires
`Tensor.fromGpuBuffer` input so that both sides measure the same work; that is
Milestone 3's experiment, not this one's conclusion.

**Execution-provider placement, measured.** With `logSeverityLevel: 0` the
probe captures ORT's verbose placement output, which reports:

```
[session_state.cc VerifyEachNodeIsAssignedToAnEp]
  All nodes placed on [WebGpuExecutionProvider]. Number of nodes: 3
```

So this graph ran entirely on the WebGPU EP with no silent CPU fallback. That
matters beyond this model: the fallback risk is real — ORT adds a default CPU
provider and any unclaimed node lands there, inserting GPU→CPU→GPU transfers
mid-graph — and there is no structured API to query placement. Parsing verbose
console output is the only mechanism available, and it does work. Any future
adoption must assert on this line in CI rather than assume.

What the run does establish: the native WebGPU EP loads and executes correctly
on this device; session creation is ~225 ms cold; and with both runs fenced
identically, the first inference costs 77.9 ms against 20.1 ms steady — **3.9x**
— so shader compilation and allocation must be warmed before any frame-rate
claim. An earlier unfenced first-run figure of 11.8 ms made that ratio look
inverted, which is what prompted fencing both.

### Image quality

Generated 2560x1440 reference, exact integer 2x box downsample to 1280x720,
upscaled by the real GPU scalers, compared against the reference.

| Upscaler | PSNR-Y (dB) | PSNR-RGB (dB) | SSIM (luma) |
|---|---:|---:|---:|
| Nearest neighbour (control) | 16.924 | 17.084 | 0.87956 |
| Bilinear | 17.507 | 17.667 | 0.86200 |
| Catmull-Rom 9-tap | **19.448** | **19.607** | **0.92522** |

Catmull-Rom leads on every metric, by 1.94 dB PSNR-Y over bilinear.

Two honest caveats. First, absolute values are low because the reference is
deliberately adversarial — a zone plate sweeping to Nyquist, which no 2x scaler
can reconstruct. These numbers rank scalers on one fixed image; they are not
comparable with PSNR figures from the SR literature, which use natural-image
sets. Second, **nearest neighbour scores higher SSIM than bilinear** (0.880 vs
0.862) while scoring lower PSNR. That is expected rather than a bug: SSIM
rewards preserved local variance, and on near-Nyquist content blurring
suppresses variance more than blocking does. It is a useful warning that SSIM
alone would mis-rank scalers on this kind of content.

## Milestone 2 budget implication

A SPAN-Lite C16-class model (four SPAB blocks, 16 channels) is **≈30.5 GMAC
per 720p frame** — that figure is arithmetic derived from the published SPAN
architecture by our research pass, **not measured here and not ours**; see
`DECISIONS.md` ADR-0010 for the source and its licence. At the best measured convolution
throughput on this machine (247 GMAC/s, fp16) that is **≈123 ms per frame** —
against a 16.67 ms total budget of which the upscale stage should use a
fraction. Reaching ~8 ms would require roughly **15x** the measured throughput.

That gap, not the runtime choice and not the ingest cost, is the finding that
governs Milestone 3.

**Scope of that claim.** It covers one workload — a C16-class network at full
720p — measured against *our current naive kernel*, which has no shared-memory
tiling and is bound on redundant global loads. It is not a statement about all
lightweight architectures, and not a statement about what this GPU can do. Both
the model and the kernel are variables Milestone 3 changes.

## Milestone 3 — Convolution optimization and feasibility mapping

Same machine and browser as the Milestone 2 section above (Apple M5 base, 24 GB,
macOS 26.6.2, Chrome for Testing 152.0.7977.42). Every figure is a median of 40
GPU-timestamped iterations unless stated otherwise. No CPU pixel readback occurs
in any timed convolution path.

**Every kernel in this section was verified against a CPU reference before it
was timed**, at the geometry it was timed at, including odd widths and heights
that exercise tail handling. A faster kernel that is wrong is a failed
experiment, not a result — see ADR-0014.

### Measurement methodology correction

Milestone 2's harness warmed up for a fixed 8 dispatches. Building the
feasibility map below produced an impossible row — C4 at 854x480 measuring
*faster* than C4 at 640x360 with 1.8x the pixels — and repeating each cell four
times located the cause: only the first pass of a session was wrong, and only
for small workloads.

| Workload | First pass | Steady | Error |
| --- | ---: | ---: | ---: |
| 640x360 C4 | 0.135 ms | 0.031 ms | 4.3x |
| 1280x720 C16 | 1.087 ms | 1.090 ms | none |

Eight dispatches of a 0.03 ms kernel is 0.25 ms of work, nowhere near enough to
bring the GPU off its idle clock. Milestone 2 never saw it because every kernel
it measured took milliseconds and ramped the clock itself. Warm-up is now
duration-based (60 ms minimum); after the fix the first measurement of a session
is already correct, with <=1% spread across four repeats.

**Milestone 2's published numbers are not invalidated** — they are all
millisecond-scale workloads in the regime where the two warm-up strategies agree,
and the re-measured baseline below reproduces them within run-to-run variance.

### MAC accounting correction

`convMacCount` is the denominator of every GMAC/s figure this project
publishes. Through Milestone 2 it rounded width up to a multiple of `blockX`
and used height unrounded, which was right for the naive kernel: that one
returns *before* accumulating when an invocation falls outside the image.

Every kernel added in Milestone 3 guards at the **store** instead and
accumulates its whole spatial block regardless, so a dispatch that overhangs
the image really does pay for the overhang — vertically as well as
horizontally, once `blockY` exists. The function had no `blockY` parameter at
all.

It now takes the issued extent directly, derived by the caller from the same
numbers it passes to `dispatchWorkgroups`.

The effect is small and was in the conservative direction — understating issued
work understates throughput — but it was wrong. It touched only cells whose
dimensions do not divide the dispatch grid: 854x480 C16 moves from 1894 to 1917
GMAC/s, 640x360 C12 from 1724 to 1757. **The headline configuration is
unaffected**: 1280x720 with an 8x4 workgroup and 2x2 blocking divides exactly,
so its 2.1234 GMAC stands and the ladder above is unchanged by the correction.

Every throughput figure in this section was re-measured after the fix — the
ladder, the feasibility map, the raised-limit rows and the subgroup-matrix
comparison. Timings in milliseconds were unaffected by the correction in any
case, since only the denominator changed.

### Baseline reference record

The point every Milestone 3 optimisation is measured against, recorded in full
so the comparison can be reconstructed without reading back through Milestone 2.
Optimisations are only meaningful relative to a reference whose configuration
*and* correctness are both known, so both are here.

| Property | Value |
| --- | --- |
| Kernel | `naive` — Milestone 2 reference, every tap read from global storage |
| Source | `src/bench/conv.wgsl.ts`, unchanged by Milestone 3 |
| Input | 1280x720, 16 channels, planar `[c][y][x]` |
| Output | 1280x720, 16 channels, planar |
| Kernel shape | 3x3, zero padding |
| Activation | relu |
| Residual | none |
| Workgroup | 16 x 16 invocations |
| Spatial blocking | blockX 4, no vertical blocking |
| Workgroup storage | 0 B — this kernel stages nothing |
| Issued MACs | 2.1234 GMAC (1280 x 720 x 16 x 16 x 9; the grid divides exactly, so issued equals useful) |
| Timing method | median of 40 GPU timestamp spans, duration-based warm-up |
| Machine | MacBook Pro, Apple M5 (base), 24 GB unified memory, macOS 26.6.2 |
| Browser | Chrome for Testing 152.0.7977.42, `--enable-unsafe-webgpu` |
| Adapter | `apple` / `metal-3`, `shader-f16` and `timestamp-query` present |

**Measured correctness of the baseline itself**, against the CPU reference at
the geometry it is timed at, including a tail case that divides evenly in
neither axis:

| Precision | Geometry | Max abs error | Mean abs error | Reference range |
| --- | --- | ---: | ---: | --- |
| fp32 | 128x96 | 2.83e-7 | 1.70e-8 | 0 .. 0.451 |
| fp32 | 127x95 | 5.96e-7 | 1.83e-8 | 0 .. 1.723 |
| fp16 | 128x96 | 2.14e-3 | 1.54e-4 | — |
| fp16 | 127x95 | 6.84e-3 | 1.72e-4 | — |

**Measured baseline performance**, both precisions, four interleaved repeats of
a median-of-40 in a single session:

| Precision | GPU ms (mean) | Spread | GMAC/s |
| --- | ---: | ---: | ---: |
| fp16 | 8.811 | 8.704 - 8.872 | 241 |
| fp32 | 11.058 | 11.031 - 11.089 | 192 |

**A note on the fp32 figure.** Milestone 3 originally recorded a 10.295 ms fp32
baseline, measured in an early session. It does not reproduce: seven
measurements taken later, across two Chrome instances, all land at 11.03-11.09
ms with 0.5% spread. The fp16 baseline from the same early session (8.868 ms)
*does* reproduce (8.811 ms here). Rather than pick whichever is flattering, the
fp32 speedup below is now quoted from a baseline and an optimum measured
**interleaved in one session**, which is the only ratio that is defensible.
This is exactly the failure mode interleaving exists to prevent, and it is
recorded rather than quietly corrected.

### Optimization ladder — 1280x720, C16 -> C16, relu, fp16

Each step is cumulative and was verified and measured separately.

Each row is the mean of three interleaved repeats of a median-of-40, measured
in one session after the MAC-accounting correction described below.

| Step | Correct? | GPU ms | GMAC/s | vs previous | vs original |
| --- | --- | ---: | ---: | ---: | ---: |
| M2 baseline — naive, blk4 tile16x16 | yes | 8.846 | 240 | — | 1.00x |
| + workgroup tiling with halo | yes | 6.697 | 317 | +32.1% | 1.32x |
| + vec4 input-channel packing | yes | 3.936 | 539 | +70.1% | 2.25x |
| + 8 output channels per invocation | yes | 1.213 | 1751 | +224.5% | 7.29x |
| + 2D spatial blocking (b4x2) | yes | 1.141 | 1861 | +6.3% | 7.75x |
| + tap-major weight layout | yes | 1.086 | 1955 | +5.1% | 8.15x |
| + occupancy tuning (t8x4 b2x2 ob16) | yes | 1.067 | 1990 | +1.8% | 8.29x |

The `packed` step is the least stable of the seven — its three repeats spanned
3.837 to 4.012 ms (4.5%), against <=0.5% for every step from `blocked` onward.
Its step size should be read as approximate; the endpoints are not.

fp32 has a different optimum, t8x8 b4x1 ob8. Measured interleaved against the
fp32 baseline in a single session: **11.058 ms -> 1.930 ms / 1100 GMAC/s, a
5.73x improvement**. The same session reproduces the fp16 ladder endpoints at
8.811 -> 1.069 ms, 8.24x, against the 8.29x in the table above — a 0.6%
difference, which is the run-to-run variance of the baseline row.

Two steps are worth reading for their shape rather than their size. Workgroup
tiling cut *issued* global loads about sevenfold and bought only 32%, which says
the cache was already absorbing most of the redundancy. Output-channel blocking
was the large win, and it is the one that reduces how many times the input is
staged at all.

### Fastest verified portable configuration

| Property | Value |
| --- | --- |
| Variant | `blocked` — tiled, vec4-packed, output-channel blocked |
| Precision | fp16 (`shader-f16`) |
| Workgroup | 8 x 4 invocations |
| Spatial blocking | blockX 2, blockY 2 |
| Output channels per invocation | 16 |
| Weight layout | tap-major `[ic/4][k][oc]` |
| Workgroup storage | 1 440 B — inside the 16 384 B guaranteed floor (machine-checked, see below) |
| GPU time | **1.067 ms** (mean of 3 runs of median-of-40; runs 1.0674 / 1.0688 / 1.0663) |
| Throughput | **1990 GMAC/s** |
| Numerical error vs CPU reference | 2.4e-7 (fp32 build of same config), 2.3e-3 (fp16) |

Uses no extension beyond `shader-f16` and no raised limit. The nine best
configurations span 2.6%, so this is a plateau, not a knife-edge.

"Portable" here is checked by the harness, not asserted by hand: every result
carries `sharedBytes` and a `requiresRaisedLimit` flag set when a configuration
fits only because this adapter granted more than the WebGPU-guaranteed 16 384 B.
The configuration above reports 1 440 B and `requiresRaisedLimit: false`.

### Workgroup storage above the guaranteed floor — negative result

Dawn reports this adapter supports `maxComputeWorkgroupStorageSize` of 32 768
against the 16 384 the WebGPU spec guarantees. With the larger limit granted,
the best newly-legal configuration is t16x16 b4x2 ob8 (17 952 B) at **1.168 ms
/ 1858 GMAC/s** — slower than the 1.067 ms configuration that fits inside the
floor. Every larger tile is slower:

| Configuration | Workgroup storage | GPU ms | GMAC/s |
| --- | ---: | ---: | ---: |
| t8x4 b2x2 ob16 (shipped, portable) | 1 440 B | 1.067 | 1989 |
| t16x16 b4x2 ob8 | 17 952 B | 1.168 | 1858 |
| t32x4 b8x2 ob8 | 20 640 B | 1.667 | 1274 |
| t16x8 b4x4 ob8 | 17 952 B | 1.625 | 1336 |
| t16x8 b8x2 ob8 | 18 720 B | 1.719 | 1235 |

AetherVSR does not need a raised limit. Note the raised-limit rows have their
own MAC counts (2.1706 GMAC for a 32-row dispatch grid against 2.1234 for the
shipped one) because their dispatch grids overhang 720 rows differently; the
throughput column already accounts for that.

### Subgroup-matrix — experimental, rejected

`chromium-experimental-subgroup-matrix` implemented as an implicit GEMM
(im2col is not viable: the 9x expansion is 265 MB in f16 at C16/720p, past the
128 MiB default storage binding limit).

| Path | GPU ms | GMAC/s |
| --- | ---: | ---: |
| Portable `blocked` fp16 (shipped) | 1.067 | 1990 |
| Subgroup-matrix fp16 | 8.664 | 245 |
| Subgroup-matrix fp32 | 8.851 | 240 |

Mean of four repeats each; the matrix rows are the least reproducible figures in
this document, spanning 8.548-8.775 ms (2.6%) against 0.5% for the portable row.

**8.1x slower**, and `rowsPerGroup` from 1 to 16 barely moves it. The cause is
structural: Dawn on Metal exposes exactly two configurations, both 8x8x8
(f32->f32 and f16->f16). An 8x8x8 tile performs 512 MACs against 64 staged
activations — 8 MACs per staged value, plus two barriers per K-slice — where the
`blocked` kernel reaches 64. The matrix path is bound by staging before its
arithmetic units matter.

This is **not** evidence that the M5's matrix hardware is slow. It is evidence
that an 8x8 tile cannot amortise a gather for a 3x3 convolution at 16 channels.
The variant declares only 256 B of workgroup storage, so it is not competing for
occupancy either.

Independently of speed, the feature is unusable in production: it requires
`--enable-unsafe-webgpu` (measured — it is absent from `adapter.features`
without it), is absent from Chrome 152 release notes, and the W3C draft has
already renamed the extension and changed the load/store signature.

### ONNX Runtime Web — GPU-resident comparison attempted, not achieved

ORT 1.29.0, native WebGPU EP, same 16->16 3x3 convolution at 720p, all three
nodes confirmed on `[WebGpuExecutionProvider]`.

| Configuration | Steady median | Upload per run | Fenced |
| --- | ---: | ---: | --- |
| CPU input, GPU output | 20.1 ms (min 18.7, max 22.1) | 59.0 MB | yes |
| CPU input, CPU output | 35.3 ms | 59.0 MB | no |
| **GPU input, GPU output** | **could not create session** | 0 | — |
| AetherVSR WGSL, fully GPU-resident | 1.067 ms | 0 | n/a |

The GPU-resident path is implemented — shared `GPUDevice` on the EP option,
input buffer allocated on it and filled once outside the timed loop, 16-byte
size rounding, `preferredOutputLocation: 'gpu-buffer'`, explicit
`queue.onSubmittedWorkDone()` fence — and session creation fails with
`Failed to wait for the operation:3`. Four configurations were tried before
concluding this is a runtime limitation: supplying `env.webgpu.adapter`
alongside the device; the plain and `.jsep` artefacts (neither exports
`webgpuInit`, so they cannot host this entry point at all); and the `.jspi`
build, whose native stack switching is exactly the mechanism a blocking Dawn
future wait would need.

**The scopes are not comparable and no ranking is drawn from the timings.** Both
ORT rows include a 59 MB host-to-device upload per run; ours includes none. That
upload measures **8.3 ms** standalone on this device. It is reported alongside,
never subtracted — the remainder of a subtraction is not a measurement. It does
support one bound: crediting ORT the entire upload for free still leaves it
around 11x slower on this workload.

The decisive fact is not the timing. ORT 1.29.0 cannot accept our device, so it
cannot consume a decoded video frame without a round trip through host memory,
which is the one thing this architecture exists to avoid.

**Reproducing these rows requires one configuration per page load.**
`onnxruntime-web/webgpu` is an ES-module singleton whose WebAssembly runtime is
instantiated on first use, and a failed session leaves it initialised but
unusable — a later probe then fails with an opaque wasm abort code that has
nothing to do with its own configuration. The harness now detects this and
refuses with an explanatory error instead of returning a misleading result.
Every figure above, and each of the four failing configurations, was measured as
the first probe on a freshly loaded page.

### Feasibility map — measured convolution cost per layer

Best configuration per cell, fp16, relu, `inChannels == outChannels`. Each cell
is the fastest of 15-25 configurations.

| Resolution | C4 | C8 | C12 | C16 |
| --- | ---: | ---: | ---: | ---: |
| 640x360 | 0.0312 ms | 0.0835 ms | 0.1737 ms | 0.2823 ms |
| 854x480 | 0.0495 ms | 0.1399 ms | 0.3057 ms | 0.4985 ms |
| 960x540 | 0.0614 ms | 0.1769 ms | 0.3832 ms | 0.6245 ms |
| 1280x720 | 0.1115 ms | 0.3051 ms | 0.6639 ms | 1.0781 ms |

Achieved throughput, same cells:

| Resolution | C4 | C8 | C12 | C16 |
| --- | ---: | ---: | ---: | ---: |
| 640x360 | 1085 | 1590 | 1757 | 1881 |
| 854x480 | 1206 | 1708 | 1758 | 1917 |
| 960x540 | 1225 | 1700 | 1766 | 1927 |
| 1280x720 | 1190 | 1740 | 1799 | 1970 |

No cell was invalid: every resolution/channel combination fit in memory.

**Scaling with pixel count is close to linear but slightly sublinear** — C16 from
640x360 to 1280x720 is 4.0x the pixels for 3.82x the time — because fixed
per-dispatch cost amortises. Narrow layers are markedly less efficient: C4
reaches only ~55-60% of the throughput C16 does, so halving channel width does
not halve cost.

### Layer budget — upper bounds, not model predictions

Layers of the given shape that fit in a budget, from the measured costs above.

| Configuration | 4 ms | 8 ms | 12 ms | 16.67 ms |
| --- | ---: | ---: | ---: | ---: |
| 1280x720 C16 | 3.7 | 7.4 | 11.1 | 15.5 |
| 1280x720 C12 | 6.0 | 12.0 | 18.1 | 25.1 |
| 1280x720 C8 | 13.1 | 26.2 | 39.3 | 54.6 |
| 960x540 C16 | 6.4 | 12.8 | 19.2 | 26.7 |
| 854x480 C16 | 8.0 | 16.0 | 24.1 | 33.4 |
| 640x360 C16 | 14.2 | 28.3 | 42.5 | 59.1 |

**These are upper bounds and nothing more.** A real network also contains
activations, pixel shuffle or other resampling, input/output format conversion,
residual adds, and per-layer dispatch overhead. Division is not a model.

### Temporal baseline — before any neural model exists

Establishes how the existing non-neural upscalers behave under motion, so a
future model cannot look excellent in still-frame PSNR while shimmering.
Deterministic procedurally generated sequences, 24 frames, 1280x720 -> 2560x1440
exact 2x, BT.601 luma in 8-bit output code values (LSB). Frames are read back to
compute metrics: a benchmark-only readback, absent from the production path.

| Sequence | Filter | Frame-to-frame MAD | Frame-to-frame RMS | Motion-comp. residual MAD | Motion-comp. variance (LSB^2) |
| --- | --- | ---: | ---: | ---: | ---: |
| static | bilinear | 0 | 0 | n/a | n/a |
| static | catmull-rom | 0 | 0 | n/a | n/a |
| translating | bilinear | 5.003 | 9.124 | 2.837 | 9.06 |
| translating | catmull-rom | 5.438 | 10.647 | 3.819 | 17.24 |
| camera-motion | bilinear | 12.532 | 21.224 | n/a | n/a |
| camera-motion | catmull-rom | 13.088 | 22.675 | n/a | n/a |

**The static control is exactly zero for both filters**, which is what makes the
rest trustworthy: the harness and the GPU are deterministic, and neither filter
flickers on unchanging input.

**What the motion compensation does and does not remove.** It cancels the
*integer output-pixel* component of the motion and nothing else. An integer-pan
control makes that concrete — the same harness at `panPxPerFrame` 1.0, an exact
whole LR pixel per frame, so consecutive frames are identical content translated
with no change of resampling phase:

| Pan (LR px/frame) | Filter | Motion-comp. residual MAD | Motion-comp. variance (LSB^2) |
| --- | --- | ---: | ---: |
| 1.0 (integer LR pixel) | bilinear | 0.0040 | 0.0019 |
| 1.0 (integer LR pixel) | catmull-rom | 0.0048 | 0.0013 |
| 0.5 (half LR pixel) | bilinear | 2.8291 | 9.0852 |
| 0.5 (half LR pixel) | catmull-rom | 3.8101 | 17.2957 |
| 0.25 (published, stride 2) | bilinear | 2.8373 | 9.0618 |
| 0.25 (published, stride 2) | catmull-rom | 3.8187 | 17.2357 |

At an integer LR shift the residual collapses to ~0.004 LSB for both filters and
the separation vanishes entirely — Catmull-Rom is in fact marginally *lower* in
variance. **Both filters are exactly shift-invariant at integer input shifts, so
neither introduces flicker in the usual sense.** Pan 0.5 and pan 0.25 give
essentially identical compensated figures, which shows what survives
compensation is the half-LR-pixel change in resampling phase between input
frames.

**So the 1.9x is sensitivity to sub-pixel motion, not temporal instability.** It
is a real and relevant property — real video moves by sub-pixel amounts
constantly, and a filter whose response varies with phase will pulse where a
flatter one does not — but it is the filter reconstructing genuinely different
content, not the filter being unstable on identical content. An earlier draft of
this section claimed compensation "leaves only 'it changed'"; the control above
shows that overstated it, and the claim has been corrected rather than removed.

Read next to the still-frame scores (Catmull-Rom 19.45 dB / 0.925 SSIM against
bilinear 17.51 dB / 0.862), the trade is: Catmull-Rom reconstructs more detail
and responds ~1.9x more strongly to sub-pixel motion. **The value of this
baseline for Milestone 4 is the number a neural model must be held against**,
and the integer-pan control is the check that would catch a model which is *not*
shift-invariant — something neither of these filters fails, and a learned model
easily could.

Translation at 0.25 LR px/frame is 0.5 output px, not an integer, so the
published row compares frames two apart where the shift accumulates to exactly
-1 output pixel. **Camera-motion has no motion-compensated row**: a spatially
varying zoom has no single integer shift that aligns two frames, so those raw
figures are an uninterpreted upper bound and no stability conclusion is drawn
from them.

### Bottleneck characterization

Both endpoints measured on this device, with kernels that do nothing else:

| Probe | f16 | f32 |
| --- | ---: | ---: |
| Streaming copy (64 MiB each way) | 126 GB/s | 120 GB/s |
| FMA chain, 16 independent accumulators | 7306 GFLOP/s | 3955 GFLOP/s |

Neither is a hardware ceiling; both are what this harness can extract. Three
experiments then locate the convolution.

*Arithmetic headroom.* Adding `tanh` to all 14.7M outputs — a transcendental per
output, zero extra traffic — costs 3.2% (1.076 -> 1.110 ms).

*Bandwidth.* Varying `outBlock` changes staging passes at a constant MAC count:

| outBlock | Modelled traffic | GPU ms | Effective GB/s |
| ---: | ---: | ---: | ---: |
| 1 | 593 MB | 4.081 | 145 |
| 2 | 311 MB | 2.172 | 143 |
| 4 | 170 MB | 1.340 | 127 |
| 8 | 100 MB | 1.085 | 92 |
| 16 | 65 MB | 1.265 | 51 |

At ob1-ob4 the kernel is at or above the measured streaming ceiling — above
because the model counts issued loads and the cache absorbs part of them — so it
is bandwidth-saturated there.

*Occupancy.* Holding traffic fixed at ob16 and varying only accumulator count:

| Accumulators | GPU ms |
| ---: | ---: |
| 16 | 1.605 |
| 32 | 1.215 |
| 64 | 1.068 |
| 128 | 1.266 |

A clean U, isolated from bandwidth.

**Conclusion.** The optimum is a trough between two different walls: reduce
traffic further and register pressure bites, increase reuse and bandwidth binds.

Locating the *shipped* configuration on those axes needs care, because the two
percentages come from different rows. At `outBlock` 8 the kernel reaches 92 GB/s,
**73% of measured streaming bandwidth** — that is the row in the table above,
not the best configuration. The best configuration is t8x4 b2x2 ob16: a single
staging pass with a 1.41 halo factor gives 41.5 MB read plus 29.5 MB written,
71 MB in 1.067 ms, so **~67 GB/s or ~53% of measured streaming bandwidth**. Its
arithmetic side is 1990 GMAC/s = 3980 GFLOP/s, **~54% of the measured 7306
GFLOP/s FMA probe**.

So the shipped operating point sits at roughly half of each measured endpoint —
further from the bandwidth wall than the `outBlock` 8 row, which is precisely
why it is faster.

**Hardware saturation was not established.** Neither probe is a hardware ceiling,
and the convolution sits below both of them. The limiting behaviour is the
interaction of memory traffic and register pressure in this implementation, not
a demonstrated property of the M5.

## Milestone 4 — First neural upscaler

> **On the reconstruction head.** Sub-pixel convolution was rejected during
> architecture review over EP3259916B1 (ADR-0022); the head here is a resize
> convolution, which is a different technique with independent prior art.
> Publication was authorised by the project owner on accepted risk, not on legal
> advice — see ADR-0027. Nothing in this section is a legal clearance; it is
> measurement only.

Apple M5 base, 24 GB, macOS 26.6.2, Chrome for Testing 152.0.7977.42, adapter
`apple / metal-3`, `shader-f16` and `timestamp-query` granted. All GPU figures
are timestamp-query spans; nothing is inferred by subtraction.

**These figures describe model `aethersr-c16d2.json` trained on the CC0-only
corpus of 495 images.** An earlier model trained on a 500-image corpus that
included five generically "public domain" files scored differently; those
numbers were withdrawn rather than kept, because the model they described is no
longer in the repository. Where the retrained model is *worse*, it is recorded
as worse — see the temporal section.

### Chainability — the assumption Milestone 3 left untested

Milestone 3's 1.067 ms convolution was an isolated dispatch whose input layout
was reset externally: it read packed `vec4` activations and wrote scalar planar
output, so layers could not actually be connected. Two ways to close that, both
measured at 1280x720 C16 fp16 with preallocated ping-pong buffers:

| Layers | packed output | scalar output + repack pass |
| ---: | ---: | ---: |
| 1 | 1.046 ms | 1.557 ms |
| 3 | 3.143 ms | 4.708 ms |
| 5 | 5.518 ms | 8.213 ms |
| 7 | 7.683 ms | 11.525 ms |

Writing the packed layout directly wins outright, and is marginally *faster*
than the scalar kernel it replaces because a whole-`vec4` store beats four
scalar stores. **Chaining costs about 3%**: the mean incremental cost across
1..8 layers is **1.102 ms** against 1.067 ms isolated, and layers 1-4 are linear
at 1.048 ms.

### GPU warm-state effect

The stem measures 0.310 ms in a tight loop and 1.306 ms in a 60 fps pipeline.
Encoding it n times per frame resolves the difference:

| Dispatches per frame | Stage time | Per dispatch |
| ---: | ---: | ---: |
| 1 | 1.303 ms | 1.303 ms |
| 2 | 2.600 | 1.300 |
| 4 | 3.867 | 0.967 |
| 8 | 4.817 | 0.602 |
| 16 | 5.530 | 0.346 |

Per-dispatch cost falls monotonically toward the tight-loop figure, and the
*ingest* pass speeds up too — 0.244 -> 0.140 ms — despite running **before** the
added work, so it can only be benefiting from something the previous frame left
behind. Independent review reproduced the effect (1.309 -> 0.353 ms per
dispatch, ingest 0.243 -> 0.108 ms).

**Clock ramp is the hypothesis, not a measurement.** No frequency counter was
read. Power-gate wake, command scheduling and cache residency also persist
across frames and would produce the same signature. What is established is that
an inter-frame warm-state effect exists and is large; its mechanism is not.

The consequence is the useful part: a small stage pays a large relative penalty,
while a stage doing enough work per frame runs close to tight-loop efficiency.
The whole-stage measurement below bears that out — assembled prediction 4.92 ms,
measured 5.34 ms.

### Whole neural stage, 720p60 production run

`?upscaler=neural`, 31 s after warm-up, window foregrounded, output 2560x1440.

| Metric | Value |
| --- | ---: |
| Presented FPS | 59.7 mean |
| **Whole stage** | **5.45 ms avg, p50 5.34, p95 6.64, max 7.38 (n=240)** |
| Share of 16.67 ms | 32.7% |
| CPU per frame | 0.11 ms avg |

Per-pass, each a 240-sample window, measured separately and **never summed into
the whole-stage figure**:

| Pass | mean | p50 | p95 | n |
| --- | ---: | ---: | ---: | ---: |
| stem 5x5 3->16 | 0.835 ms | 0.779 | 1.172 | 240 |
| body 2 x 3x3 16->16 | 2.370 | 2.238 | 3.024 | 240 |
| resize-conv head 16->RGB | 1.997 | 1.918 | 2.586 | 240 |

The passes sum to 4.94 ms p50 against a 5.34 ms whole-stage span. The gap is
ingest plus the intervals between passes, and it is exactly why the whole-stage
span is the published number.

#### Dropped frames, and a control that explains them

Late in the session both stages began dropping frames heavily. Running the
baseline as a control in the same session:

| Stage | Presented | Rendered | Decoder drops | GPU p50 |
| --- | ---: | ---: | ---: | ---: |
| Catmull-Rom (control) | 59.7 | 56.9 | 87 / 1850 | 3.54 ms |
| neural | 59.7 | 56.3 | 105 / 1851 | 5.40 ms |

Earlier in the same session, on the same clip and build, the neural stage
dropped **5 of 1853**. Decode latency is ~100 ms in every run. Because the
non-neural control drops essentially as much, **the drops are a decoder/machine
condition rather than a property of the neural stage**, and GPU time is
unaffected. Both figures are reported instead of only the favourable one.

#### Precision fallback, and cross-session variance

`shader-f16` is optional, so an adapter that withholds it runs the fp32 graph.
On hardware that grants f16 that branch is unreachable, which is how it once
shipped a silent 2x regression - so `?withhold=shader-f16` drops the feature
from the device request. The device is then created genuinely without it and
`device.features.has('shader-f16')` really returns false, which exercises the
detection path every f16-less adapter takes rather than short-circuiting it.

Both rows measured back to back in one session, on an adapter that *does* offer
`shader-f16`:

| Device | Whole stage p50 | Share of budget | Activation buffer | Total GPU | Presented | Record says |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| f16 granted | 6.35 ms | 38.9% | 29.49 MB | 77.43 MB | 60.6 fps | `f16` |
| f16 withheld | 8.87 ms | 53.7% | 58.98 MB | 136.42 MB | 60.7 fps | `fp32` |

The activation buffer doubling exactly is the check that the fallback is real
rather than a flag that changes nothing. **fp32 costs 1.40x and still holds
60 fps**, and at 8.87 ms p50 it sits below the guard's 10 ms threshold, so an
adapter without f16 keeps the neural stage rather than dropping to the baseline.
Its p95 of 10.20 ms does cross that line, so on a slower f16-less device this is
the configuration that would fall back first.

The exported record carries `pipeline.neuralPrecision`, because `upscalerId` is
identical in both rows and `environment.adapterFeatures` describes the adapter -
which still lists `shader-f16` on the withheld run - so without it an fp32
record is indistinguishable from an f16 one at 1.4x the cost.

**That f16 figure is 6.35 ms against the 5.34 ms published above.** Same
machine, same build, same clip, a different browser session - a 19% spread. The
5.34 ms row stands as measured and this one is reported beside it rather than
quietly replacing it, because the honest reading is that whole-stage figures on
this machine carry session-to-session variance of that order. Comparisons within
a session (f16 against fp32 here, neural against the baseline control above) are
sound; comparisons across sessions are not, which is the trap Milestone 3
recorded when an fp32 baseline was quoted from one session into another.

#### The bug worth recording

The first in-pipeline run showed 9.30 ms and 25 fps. The activation buffers were
59 MB where fp16 needs 29.5: the device had never been asked for `shader-f16`,
because features must be requested at device creation and that happens before
any upscaler exists. The network ran in fp32 — correct output, twice the memory,
roughly twice the convolution time, and no error anywhere. See ADR-0023.

### Persistent GPU memory, 1280x720 source

| Resource | Bytes |
| --- | ---: |
| Weights | 12 kB |
| Activation ping | 29.49 MB |
| Activation pong | 29.49 MB |
| Ingest texture | 3.69 MB |
| Output texture | 14.75 MB |
| Uniforms | 64 B |
| **Total** | **77.43 MB** |

Nothing is allocated per frame. The only bind group rebuilt during playback is
the one referencing the external-texture-derived ingest view, and only when that
view changes.

### Numerical correctness against the reference implementation

`tools/aethersr.py` is the trusted definition; the WGSL graph is checked against
it stage by stage, so a mismatch names the layer that diverged and two errors
cannot cancel. 24x16 input, all borders exercised:

| Stage | fp32 max | fp16 max | elements |
| --- | ---: | ---: | ---: |
| stem | 4.77e-7 | 1.69e-3 | 6144 |
| body.0 | 3.43e-7 | 1.61e-3 | 6144 |
| body.1 | 3.28e-7 | 1.65e-3 | 6144 |
| output | 1.96e-3 | 2.45e-3 | 4608 |

Tolerances are 1e-3 (fp32) and 5e-2 (fp16); the output's is 8-bit
storage-texture quantisation, and anything tighter would be measuring the
texture format. The comparator fails a stage whose reference is constant, whose
lengths disagree, or which contains any non-finite value — a NaN activation used
to score a flawless match, because `NaN > max` is false.

Component operators were verified independently before assembly: the packed
convolution across tail dimensions, residual and both precisions; the 5x5 stem
including a 3x3 image *smaller than its kernel*; the chained graph against a CPU
reference running the same layers with distinct per-layer weights; and the
resize-convolution head against a reference plus a structural check that the
four sub-pixel positions in each 2x2 block differ.

### Image quality

Deterministic generated reference at 2560x1440 — the project's regression
benchmark, identical on every machine:

| Stage | PSNR (luma) | SSIM |
| --- | ---: | ---: |
| control-nearest | 16.924 dB | 0.8796 |
| bilinear | 17.507 | 0.8620 |
| Catmull-Rom | 19.448 | 0.9252 |
| **neural C16D2** | **20.555** | **0.9525** |

**+1.11 dB and +0.027 SSIM over Catmull-Rom.**

Natural images, eight 512x512 CC0 crops, mean:

| Stage | PSNR (luma) | SSIM |
| --- | ---: | ---: |
| bilinear | 28.429 dB | 0.7557 |
| control-nearest | 28.577 | 0.8005 |
| Catmull-Rom | 29.143 | 0.7935 |
| **neural C16D2** | **29.489** | **0.8206** |

+0.35 dB and +0.027 SSIM, winning 7 of 8 images. The exception is a nearly flat
image where every stage scores about 53 dB and the comparison has no signal.

**This natural set is not independent.** The photographs come from the CC0
training corpus and only the crops differ. It is reported alongside the
synthetic reference, never instead of it. The crops themselves are committed
(3.4 MB, all CC0) so the benchmark can be re-run from a clean checkout.

### Temporal behaviour

| Sequence | Stage | Frame-to-frame MAD | Motion-comp. MAD | Motion-comp. variance |
| --- | --- | ---: | ---: | ---: |
| static | bilinear | 0 | — | — |
| static | Catmull-Rom | 0 | — | — |
| static | **neural** | **0** | — | — |
| integer pan | bilinear | 19.747 | 0.0040 | 0.0019 |
| integer pan | Catmull-Rom | 21.450 | 0.0048 | 0.0013 |
| integer pan | **neural** | 23.556 | **0.0069** | 0.0017 |
| sub-pixel | bilinear | 5.003 | 2.837 | 9.062 |
| sub-pixel | Catmull-Rom | 5.438 | 3.819 | 17.236 |
| sub-pixel | **neural** | 5.979 | 6.631 | 56.051 |

**Static control is exactly zero** — the network introduces no flicker of its
own on unchanging input.

**The shift-invariance gate passes.** 0.0069 code values out of 255 is 0.003% of
full scale, comfortably inside the "no obvious instability" criterion and closer
to the baselines than the withdrawn model's 0.0129.

**Sub-pixel response is 3.25x Catmull-Rom's, and this is worse than the model it
replaced.** Read as a ratio of quality bought per unit of added response:

| Comparison | Quality gain | Variance cost |
| --- | ---: | ---: |
| Catmull-Rom over bilinear | +1.94 dB | 1.90x |
| neural over Catmull-Rom | +1.11 dB | 3.25x |
| *(withdrawn 500-image model)* | *+2.20 dB* | *1.76x* |

The current model buys less still-frame quality for more sub-pixel response than
Catmull-Rom buys over bilinear — the opposite of the withdrawn model's result.
A 1% change in corpus composition should not move the synthetic reference by
1.1 dB, so **run-to-run training variance, not the five removed images, is the
likely cause — and that variance is itself unquantified**, because only one seed
was trained per corpus. Milestone 4's criterion is that still-image quality beat
Catmull-Rom and that temporal behaviour be reported; both hold. But the trade is
presently unfavourable, and a multi-seed study is owed before anyone claims this
architecture is well tuned.

### Budget fallback

Exercised on the live 720p60 clip rather than asserted:

| Step | Stage | GPU p50 | Guard state |
| --- | --- | ---: | --- |
| running | neural | 5.60 ms | neural, within budget |
| forced over budget | Catmull-Rom | 3.28 ms | fallback |
| 900 ms after release | Catmull-Rom | — | fallback, "next probe in 0.8 s" |
| after probe | neural | 5.45 ms | neural, within budget |

Playback held ~59.5 fps across every switch. Fall back above 10 ms, recover
below 7, on a 30-sample median of **raw per-frame** whole-stage times with a
3-evaluation dwell. Recovery is judged only from neural samples gathered during
a probe; each failed probe doubles the backoff to a 30 s ceiling. See ADR-0024.

## Milestone 4.5 — Generalization and real-world video validation

Milestone 4 answered an engineering question. This one asks whether the quality
result generalizes, and the answer is **conditional**: yes on unseen still
photographs, yes on compressed still photographs when trained for them, and
**not established on video**.

Every number here was produced on the `corpus-v3` cluster split, on CPU, over
five seeds. Nothing measured earlier in this milestone survived — three separate
methodology defects were found and every affected result was regenerated.

### Defects found, and what each invalidated

| Defect | What it did | Found by |
| --- | --- | --- |
| Patch-level split | 100% of val patches came from photographs also in train (231/495 images in both) | external review of M4 |
| Same-corpus natural set | the 8-image set overlaps training; relabelled REGRESSION | external review of M4 |
| Wrong baseline kernel | evaluators used Keys a=−0.75; production ships a=−0.5, differing by 17.6/255 | me, during 4.5 |
| Perceptual leakage, dHash | 36 cross-split near-duplicate pairs at dHash ≤ 10 | me, during 4.5 |
| Perceptual leakage, pHash | 7 more pairs at DCT-pHash ≤ 10 that dHash missed | independent review |
| Inert title signal | Met photo-id suffix meant same-artwork titles never matched | independent review |
| Split degraded silently | without the gitignored corpus it emitted a different, leaking split and exited 0 | independent review |
| **MPS non-determinism** | identical model-free computations differed by up to 2.5 dB per image | independent review |
| Unsupportable statistics | "8.9σ" from n=5; the real floor is p=0.0079 | independent review |
| VMAF invalid here | ranks nearest-neighbour above Lanczos in 20 of 25 cells | independent review |

The MPS finding is the one worth internalising. Repeating a computation with no
model in it at all — box downsample, then bilinear/Catmull-Rom/nearest — did not
return the same answer twice:

```
mps   catmull 33.392189304   bilinear 32.474682053
mps   catmull 33.392189304   bilinear 32.479516228
cpu   catmull 33.392189225   bilinear 32.479516387
cpu   catmull 33.392189225   bilinear 32.479516387
```

It had already left a corrupted row in a committed result file. All scoring is
pinned to CPU.

### Three evidentiary categories, never mixed

| Category | What it is | What it can support |
| --- | --- | --- |
| **REGRESSION** | the synthetic reference; the eight-image natural set | detecting change between builds |
| **SOURCE-DISJOINT** | `val` and `test` clusters of the training corpus | no scene shared with training; same corpus and curation |
| **HELD-OUT INDEPENDENT** | 60 CC0 Met images, three overlap checks | the generalisation question |

These are never averaged together, and this milestone produced a clean
demonstration of why. On the synthetic reference the realistic-trained models
score **0.58 dB higher** than the clean-trained ones (21.045 ± 0.063 against
20.462 ± 0.071, Catmull-Rom 19.448). On genuinely unseen photographs under the
*same* clean box degradation the ordering **reverses**: realistic +0.054 dB
against box +0.383 dB.

The two disagree about which model is better on clean input. The independent
corpus is the one that answers the generalisation question; the synthetic
reference detects change without measuring generalisation. Had only the
synthetic number been reported, this milestone would have concluded the opposite
of what it concludes.

### Dataset

Split unit is the **perceptual cluster**, not the image: union-find over dHash,
DCT pHash and normalised source title, so two photographs of one scene cannot
land on opposite sides.

| | dHash pairs ≤10 | pHash pairs ≤10 | clusters | train/val/test |
| --- | ---: | ---: | ---: | --- |
| per-image split | 36 | — | — | 326/88/81 |
| v2, dHash only | 0 | 7 | 401 | 335/85/75 |
| **v3, both hashes** | **0** | **0** | **277** | **329/94/72** |

### Still images — the claim that holds

Five clean-trained seeds, against the production Catmull-Rom:

| Set | neural | Catmull-Rom | Δ dB | Δ SSIM |
| --- | ---: | ---: | ---: | ---: |
| val (source-disjoint) | 29.450 ± 0.018 | 29.031 | **+0.419 ± 0.018** | +0.0209 |
| test (source-disjoint) | 28.567 ± 0.023 | 28.122 | **+0.445 ± 0.023** | +0.0225 |
| **independent (Met)** | 33.779 ± 0.034 | 33.392 | **+0.387 ± 0.034** | +0.0111 |

Seed standard deviation is 0.018–0.034 dB. It was 0.05–0.07 before CPU pinning,
so roughly half of what Milestone 4.5 first called "seed variance" was evaluator
corruption. Milestone 4's attribution of a 1.1 dB swing to seed noise was wrong
by more than an order of magnitude either way.

### Cross-degradation — it was the data, not the architecture

Identical architecture, split, seeds and budget; only training degradation
differs. Independent corpus, 30 images, five seeds per row.

| train \ eval | box | bicubic | lanczos | h264_high | h264_typical | h264_poor |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **box** | +0.383±0.041 | +0.566±0.045 | +0.301±0.045 | +0.253±0.026 | +0.149±0.022 | +0.022±0.015 |
| **realistic** | +0.054±0.022 | +0.472±0.037 | +0.201±0.026 | **+0.514±0.048** | **+0.343±0.042** | +0.111±0.034 |

Statistics, exact permutation over all 252 relabellings:

| Condition | box | realistic | difference | Welch p | permutation p |
| --- | ---: | ---: | ---: | ---: | ---: |
| box | +0.383 | +0.054 | −0.329 | 0.0000 | **0.0079** |
| h264_high | +0.253 | +0.514 | +0.261 | 0.0000 | **0.0079** |
| h264_typical | +0.149 | +0.343 | +0.194 | 0.0001 | **0.0079** |
| h264_poor | +0.022 | +0.111 | +0.089 | 0.0022 | **0.0079** |

**0.0079 is the floor**: with five against five, 2/252 is the smallest two-sided
p obtainable, so these differences are as significant as this sample size can
demonstrate and no stronger claim is available. The earlier "8.9σ" was an
artefact of dividing by a standard deviation estimated from five points.

The network was never too small to help on compressed video. It had been trained
to invert a degradation compressed video does not have.

### Ground-truth video — where the claim fails

**The footage is procedurally generated, not captured.** Independent review
verified the corpus is correctly aligned (exact 2×2 box relationship, no
frame-order error, no range or chroma-siting mismatch) but also identified two
of the five categories as adversarial by construction: `texture` is a
near-Nyquist zone plate, and `text` is hard-edged glyphs with no anti-aliasing
that no decoded video contains.

Δ dB against production Catmull-Rom, mean over five seeds and five codec tiers:

| Category | box-trained | realistic-trained |
| --- | ---: | ---: |
| natural | −0.087 | −0.116 |
| motion | −0.059 | −0.088 |
| animation | −0.294 | −0.055 |
| text | +0.296 | +0.210 |
| texture | −0.840 | +0.464 |

Scope sensitivity, and the reason this section does not claim a video win:

| Scope | box | realistic |
| --- | ---: | ---: |
| all five categories | −0.197 | **+0.083** |
| excluding `texture` | −0.036 | −0.012 |
| excluding `texture` and `text` | −0.147 | −0.086 |

The realistic model's positive overall figure rests entirely on the zone plate.
Remove it and both conditions are neutral; remove synthetic text too and both
are negative. **No video improvement is established on content resembling real
capture**, and the benchmark cannot establish one because it contains no real
capture.

VMAF is recorded but **DIAGNOSTIC ONLY**: it ranks nearest-neighbour above
bicubic or Lanczos in 20 of 25 cells. No conclusion rests on it.

### Temporal

Static control is exactly **0** for all ten models. The integer-pan shift gate
passes for all ten.

| Condition | sub-pixel variance ratio |
| --- | ---: |
| box-trained | 3.125 ± 0.052× |
| realistic-trained | 2.969 ± 0.075× |

Exact permutation p = 0.0238 — suggestive, but one of several comparisons in
this milestone and not surviving correction for that multiplicity. Both remain
about 3× Catmull-Rom's sub-pixel response, so this is a small shift rather than
a qualitative change. The elevated response Milestone 4 reported at 3.25× is
confirmed as a **stable architectural property**: across ten models it never
leaves 2.90–3.17×.

### Selected model and production runtime

`public/models/aethersr-c16d2-realistic.json` — realistic seed 5, chosen on
**validation alone** (25.598 dB, best of five) before any test or video number
was consulted. Every seed's results are published, not only the selected one.

| Metric | Value |
| --- | ---: |
| Whole stage | 5.53 ms avg · **p50 5.46** · p95 6.56 · max 7.81 (n=240) |
| Share of 16.67 ms | 33.2% |
| Presented FPS | 59.5 mean |
| Parameters | 6,291 |
| Persistent GPU memory | 77.43 MB (activations 2 × 29.49 MB, fp16) |

Unchanged footprint, as expected for identical architecture.

## Milestone 5 — Captured-footage validation

Milestone 4.5 established gains on unseen still photographs and **failed to
establish any video gain**: its benchmark was procedurally generated, and the
only positive result came from a near-Nyquist zone plate that is adversarial by
construction. This milestone replaces synthetic proxies with genuinely captured
camera footage.

### Corpus

10 clips from Wikimedia Commons video, 10 independent creators, all CC0 /
CC BY / CC BY-SA / public domain **verified against the Commons API at fetch
time** rather than trusted from a hand-written manifest.

| Category | Clips |
| --- | ---: |
| motion | 3 |
| nature | 2 |
| texture | 2 |
| urban | 2 |
| lowlight | 1 |

Sources are never redistributed: 2.4 GB, gitignored, refetched from pinned URLs
with SHA-256 enforced. Independence from the training corpus and the Milestone
4.5 still set is exact — zero hash collisions, and the medium differs entirely.

**What this corpus cannot support.** Seven of ten clips are aerial or airborne.
Several are Commons VP9 transcodes of YouTube deliveries, so already
twice-compressed rather than camera originals. `lowlight` is n=1 and `texture`
n=2. Two clips carry very little motion. **There is no faces category at all** —
see the exclusions below. This supports a claim about predominantly aerial,
web-sourced 4K footage, not about captured video in general.

### Clips excluded, and why

Removed for documented defects, never for their scores. Every removal is
recorded in the manifest and the sensitivity is published.

| Clip | Reason |
| --- | --- |
| Peninsula State Park | Burned-in telemetry HUD and a rendered OpenStreetMap inset. Masking 11.5% of frame area collapsed its advantage by 77% / 95% / 99% — the Milestone 4.5 zone-plate failure recurring. |
| Charlotte aerial | Growing chroma-smeared decode corruption reaching ~38% of frame 18, reproduced from the pinned source, plus a burned-in channel logo. |
| 3 × faces (one series) | 9:16 vertical, active picture 1214 px wide. A 2560×1440 master needs a 2.11× upscale, so the reference is interpolated rather than captured. |

The faces removal is the one that changed the headline, so both versions are on
the record in `results/captured-faces-sensitivity.json`:

| | h264_high | h264_typical | h264_poor |
| --- | ---: | ---: | ---: |
| with faces (13 clips) | +0.269 (p=0.31) | +0.129 (p=0.37) | −0.021 (p=0.70) |
| without faces (10 clips) | +0.721 (p=0.004) | +0.363 (p=0.006) | +0.055 (p=0.22) |

Those three clips were measuring a 2.11× stretch, which is why they read −1.24 dB.
**Faces are unmeasured by this milestone, not shown to be fine.**

### Alignment

A one-frame or one-pixel error would dominate PSNR and could manufacture either
result. Four checks, all 10 clips passing:

| Check | Result |
| --- | --- |
| frame correspondence | decoded[i] beats master[i±1] by +1.31 … +24.27 dB |
| luma slope | 0.9946 … 1.0008 — no limited/full range error |
| luma intercept | within ±0.0016 — no black-level error |
| shuffle control | reversing frame order costs 7.86 … 37.47 dB |

The shuffle control is what gives the correspondence check teeth: if misaligning
the sequence did not hurt, the benchmark would not be measuring correspondence
at all.

Reference frames are deduplicated by hash. Rate conversion had duplicated the
first frame on 4 of 15 clips, which silently disabled the off-by-one check at
that index by comparing a decoded frame against two identical references.

### Metric sanity, run before any model number

Control: on real footage `nearest ≤ bilinear ≤ Catmull-Rom ≤ Lanczos` is not in
dispute.

| Metric | Clips respecting the order | Verdict |
| --- | ---: | --- |
| PSNR-Y | 10/10 | **usable — carries the conclusions** |
| SSIM | 6/10 | diagnostic only |
| VMAF | 0/10 | diagnostic only |

VMAF fails the control on all 10 clips, but the failure is specific and worth
stating precisely rather than repeating Milestone 4.5's phrasing:

| Pair | Inverted on |
| --- | ---: |
| nearest > bilinear | **10/10** |
| bilinear > Catmull-Rom | 0/10 |
| Catmull-Rom > Lanczos | 0/10 |
| nearest > Lanczos | 0/10 |

VMAF ranks the three reconstruction filters correctly and places nearest below
Lanczos. Its single failure is that it penalises **bilinear** below
nearest-neighbour on every clip — plausibly because its detail-loss features
punish blur hard enough that an aliased-but-sharp result scores above a smooth
one. That is a different pathology from the synthetic corpus, where nearest
outranked Lanczos outright.

**Cause, isolated rather than guessed.** VMAF's ordering tracks *sharpness*,
not fidelity. Measuring gradient energy on one clip's four upscales:

| Method | sharpness | PSNR | VMAF |
| --- | ---: | ---: | ---: |
| nearest | 5.981 | 24.987 | 69.63 |
| bilinear | 4.967 | 25.552 | 57.95 |
| Catmull-Rom | 5.897 | 26.324 | 70.92 |
| Lanczos | 6.357 | 26.621 | 74.59 |
| *reference* | *9.160* | | |

```
by sharpness:  bilinear < catmull_rom < nearest  < lanczos
by VMAF:       bilinear < nearest     < catmull_rom < lanczos
by PSNR:       nearest  < bilinear    < catmull_rom < lanczos
```

VMAF follows the sharpness ordering, not the fidelity one. Bilinear is the
blurriest option by a clear margin and VMAF buries it 12 points below
nearest-neighbour, whose aliasing registers as retained detail. That is its
detail-loss feature behaving as designed on a control that happens to include
the blurriest possible reconstruction — not an inversion, and not a defect in
the model.

**It is not, therefore, evidence against the verdict.** Asked the question the
milestone actually rests on — is the neural output better than Catmull-Rom —
VMAF agrees with PSNR on the sign for **6 of 6 clips tested**, by +4.51 to
+11.71 points:

| Clip | PSNR Δ | VMAF Δ |
| --- | ---: | ---: |
| maplefest | +0.519 | +8.04 |
| rogla POV | +0.399 | +7.03 |
| train chase | +0.165 | +11.71 |
| Funchal | +0.527 | +10.19 |
| New Orleans | +0.533 | +8.38 |
| blue river | +0.007 | +4.51 |

So VMAF corroborates the result while failing the four-filter control. It stays
diagnostic-only — a metric that cannot rank four conventional filters should not
be used to *select* a model — but it does not contradict anything reported here,
and saying only "VMAF failed" would have left a misleading impression.

### Result

Paired at clip level. Frames within a clip are averaged first, because 24 frames
of one drone shot are one scene sampled repeatedly and not 24 independent
observations.

| Condition | Δ dB | CI95 | wins | permutation p |
| --- | ---: | --- | ---: | ---: |
| **h264_high** | **+0.7214** | [+0.457, +0.972] | 9/10 | **0.0039** |
| **h264_typical** | **+0.3627** | [+0.192, +0.525] | 9/10 | **0.0059** |
| h264_poor | +0.0545 | [−0.017, +0.135] | 7/10 | 0.2188 |

Leave-one-out at typical moves the mean only between +0.316 and +0.416, so no
single clip carries the result.

Baseline ladder at typical quality, corpus mean PSNR:

```
nearest 30.926 < bilinear 31.667 < Catmull-Rom 32.268 < Lanczos 32.486 < neural 32.566
```

The model beats offline Lanczos at high and typical and loses to it at poor.
Lanczos is not implementable at the browser's per-frame budget, so that is a
bound on what conventional filtering could contribute, not an alternative.

### Where the gains are

| Category | n | h264_high | h264_typical | h264_poor |
| --- | ---: | ---: | ---: | ---: |
| lowlight | 1 | +1.056 | +0.781 | +0.348 |
| urban | 2 | +0.979 | +0.516 | +0.083 |
| motion | 3 | +0.700 | +0.319 | +0.045 |
| texture | 2 | +0.572 | +0.253 | −0.022 |
| nature | 2 | +0.478 | +0.175 | −0.029 |

**The gain is strongly compression-dependent** and falls monotonically from high
to poor quality in every category. At CRF 34 the model contributes essentially
nothing: heavy compression removes the information a 6,291-parameter network
would need.

### Temporal behaviour on captured motion

| | |
| --- | ---: |
| neural / Catmull-Rom motion-compensated residual | **1.243** |
| clips where neural is less stable | **10/10** |
| purchasable by blurring the reference (σ=0.5) | 0.851 |

The direction is unambiguous — the neural stage is less temporally stable than
Catmull-Rom on every captured clip. The magnitude is not cleanly interpretable:
blurring the reference, which cannot change the footage's real stability, buys a
14.9% residual reduction against the neural's 24.3% excess, so a substantial
part of that excess is the metric responding to sharpness rather than to
invented shimmer.

Two corrections were needed to get here. The warp direction was inverted, making
the "motion compensation" score worse than no compensation at all; and the
original claim that flow error affects all methods equally was false in the
direction that mattered. Both were found by independent review.

The synthetic harness's ~3× sub-pixel figure does **not** transfer: on real
motion it is 1.24×.

### Production runtime on captured clips

| Condition | GPU p50 | p95 | budget | drops | skips | fallback |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| h264_typical | 6.30 ms | 8.67 | 38.6% | 0/623 | 0 | neural |
| h264_poor | 6.13 ms | 8.49 | 38.0% | 0/624 | 0 | neural |

Zero drops, zero skipped callbacks, guard never leaves the neural state, memory
unchanged at 77.43 MB, precision f16. Presented FPS reads 24 because the sources
are 24 fps, not because of a throughput limit.

### Box-trained vs realistic-trained

| Condition | box | realistic | difference | perm p |
| --- | ---: | ---: | ---: | ---: |
| h264_high | +0.5151 | +0.6439 | +0.1288 | 0.081 |
| h264_typical | +0.2214 | +0.2978 | +0.0764 | 0.099 |
| h264_poor | +0.0229 | +0.0464 | +0.0235 | 0.303 |

*(measured on the 15-clip corpus before the purity exclusions)*

Realistic training is ahead in all three conditions and on 11 of 15 clips in
each, but none reaches p < 0.05, and with one seed per arm the smaller gaps are
the same order as the 0.018–0.034 dB seed variance measured on stills. The
box-trained model beats Catmull-Rom on captured footage on its own, so realistic
training **improves** the captured-video gain rather than creating it.

### Verdict

**PARTIALLY.** On independently sourced, realistically degraded captured 720p
video, the shipped model improves on production Catmull-Rom by +0.72 dB at high
quality and +0.36 dB at typical quality, winning 9 of 10 clips in both, with
confidence intervals excluding zero. At poor quality it does not improve
anything measurable. Every category gains at high and typical quality.

The claim is bounded by what the corpus is: predominantly aerial, web-sourced
4K footage with no faces, no low-light beyond a single clip, and a consistent
temporal cost of roughly 1.24× Catmull-Rom's motion-compensated residual.


## Milestone 5.5 — Heavy compression and GOP-aware degradation

Milestone 5 left the model with no measurable advantage at CRF 34: +0.055 dB,
7/10 clips, not significant. The milestone's rule was to test whether the
training compression process was teaching the wrong problem before making the
network larger. It was, but not in the way expected, and the fix was not the
one proposed.

Environment: Apple M5 base, macOS 26.6.2, Chrome for Testing 152.0.7977.42,
adapter `apple / metal-3`. Training on MPS, evaluation on CPU (MPS is not
bit-reproducible; see ADR-0029).

### The diagnosis: all-I against GOP

`tools/gop-diagnostic.py`. Same source, kernel, colour, range, preset, CRF and
decoder; only `-x264-params` differs. Frame types confirm the structures really
differ (24 I against 1 I / 6 P / 17 B at CRF 26).

| CRF | all-I delta | GOP delta | all-I input dB | GOP input dB |
|---|---|---|---|---|
| 18 | +0.3582 | +0.7214 | 30.33 | 30.71 |
| 22 | +0.1348 | +0.5608 | 29.57 | 30.29 |
| 26 | -0.0143 | +0.3627 | 28.48 | 29.67 |
| 30 | -0.0644 | +0.1781 | 27.23 | 28.81 |
| 34 | -0.0648 | +0.0545 | 25.96 | 27.75 |
| 38 | -0.0443 | -0.0019 | 24.79 | 26.58 |

The model does **better** on GOP input at every CRF, so the I-frame
approximation is not what breaks it — it is the harder of the two conditions.
At equal CRF the arms do not deliver equal input quality (up to 1.8 dB apart),
so the comparison is repeated at matched delivered input PSNR
(`results/gop-matched-quality.json`):

| input dB | all-I | GOP | GOP − all-I |
|---|---|---|---|
| 27.23 | -0.0644 | +0.0293 | +0.0937 |
| 28.48 | -0.0143 | +0.1402 | +0.1545 |
| 29.57 | +0.1348 | +0.3414 | +0.2066 |
| 30.33 | +0.3582 | +0.5759 | +0.2178 |

GOP is easier at 4/4 points inside the measured overlap.
2 all-I points fall below the GOP curve's measured floor and are
excluded rather than extrapolated — an earlier version clamped them, and
extrapolating linearly instead flips the sign at the lowest point.

**Caveat.** `-x264-params` changes more than GOP structure. libx264 reports
`mbtree=0`, no `rc_lookahead`, `weightp=0`, `ref=1` for the all-I arm against
`mbtree=1`, `rc_lookahead=40`, `weightp=2`, `ref=3` for GOP. mb-tree is rate
control, so equal CRF is not an equal quality target — which is why the
conclusion rests on the matched-quality analysis and not on equal CRF.

### The 2×2, architecture fixed at 6,291 parameters

Four degradation conditions, three seeds each, scored on one common fixed-CRF
GOP validation set built from the three held-out videos every condition shares.
Deltas are against production Catmull-Rom.

| condition | CRF 18 | CRF 26 | CRF 34 |
|---|---|---|---|
| `all_i_uniform` | +0.8555 | +0.5616 | +0.2346 |
| `all_i_poor` | +0.4414 | +0.3647 | +0.2077 |
| `gop_uniform` | +1.3527 | +0.7424 | +0.2107 |
| `gop_poor` | +1.1938 | +0.7211 | +0.2452 |

Main effects, and — after review — the interaction, which the first analysis
averaged over and should not have:

| term | CRF 18 | CRF 26 | CRF 34 |
|---|---|---|---|
| GOP-aware | +0.6248 | +0.2686 | +0.0068 |
| heavy-CRF | -0.2865 | -0.1091 | +0.0038 |
| interaction | -0.2552 | -0.1757 | -0.0613 |

**GOP-aware degradation is a large win — at high and typical quality.** +0.62 dB
at CRF 18 and +0.27 at CRF 26, consistent across all three validation videos.
At CRF 34 it is +0.007, negligible in magnitude and unresolvable across three
videos (the per-video values are +0.017, +0.014, −0.011).

**Heavy-CRF weighting is not rejected outright — that verdict was wrong.** The
interaction at CRF 34 is −0.061, about nine times either main effect, so
averaging over it hides the answer. Inside the GOP arm the heavy distribution
is worth +0.034 dB at CRF 34, making `gop_poor` the best CRF-34 cell in the
experiment. Inside the all-I arm it costs 0.027. The correct verdict is that
the heavy distribution helps **only in a realistic compression context**, and
even there by an amount six times below the pre-registered 0.20 dB materiality
floor while costing 0.16 dB at CRF 18.

**Neither factor is what moved CRF 34.** Isolating the corpus by running video
HR patches through the completely unchanged M5 `realistic` degradation
(`--pairs-hr-only`, three seeds) separates it from the pipeline:

| effect on | CRF 18 | CRF 26 | CRF 34 |
|---|---|---|---|
| corpus alone (video vs stills, pipeline held identical) | +0.2950 | +0.2048 | +0.0944 |
| previously attributed to corpus (five-way confounded) | -0.0809 | +0.1579 | +0.1823 |

The corpus is real but worth about half what was first attributed to it at
CRF 34; the remainder belongs to the other pipeline differences (kernel mixture,
blur augmentation, mosaic-versus-full-frame encoding, per-batch redraw, learning
rate). One confound survives: the common validation set is drawn from the same
4K pool as the video corpus, so video-trained models match its target statistics
and still-trained ones do not. The frozen test does not share that property.

### Frozen captured test — the headline

Ten independently sourced captured clips, frozen with hashes before any 5.5
model trained (`data/captured/FROZEN.json`, CI-enforced). Read once per frozen
candidate, after selection closed on validation. Paired at clip level against
the production Catmull-Rom the project ships.

| condition | production | gop-video candidate |
|---|---|---|
| CRF 18 high | +0.7214, 9/10, p=0.0039 | **+0.9089**, 10/10, p=0.0020 |
| CRF 26 typical | +0.3627, 9/10, p=0.0059 | **+0.5961**, 10/10, p=0.0020 |
| CRF 34 poor | +0.0545, 7/10, p=0.2188 | **+0.2306**, 10/10, p=0.0020 |

At CRF 34 the candidate scores **+0.2306 dB, CI [+0.1307, +0.3397], 10/10 clips**,
permutation p = 0.0020 (the attainable floor at n=10). Every criterion
pre-registered before any candidate existed is met. The CI lower bound is +0.13,
so the data are also consistent with a true effect below the 0.20 dB target; the
criterion was keyed to the point estimate, and *at least +0.20 dB* is not a claim
this evidence supports.

The statistical unit is the clip: 24 frames are averaged within a clip, then all
inference is across the ten clips. The Catmull-Rom baseline is bit-identical
between runs, so the comparison is on the same decoded frames.

**Creator independence.** The corpora are disjoint by content hash, clip id and
upload, but not by creator: one photographer contributes two training clips and
one test clip (different event, season, time of day). Dropping that test clip:

| condition | all ten | shared-creator clip removed |
|---|---|---|
| CRF 18 | +0.9089 (10/10) | +0.8827 (9/9, p=0.0039) |
| CRF 26 | +0.5961 (10/10) | +0.5584 (9/9, p=0.0039) |
| CRF 34 | +0.2306 (10/10) | +0.1997 (9/9, p=0.0039) |

The headline is not carried by that clip.

### Second candidate, and why the default did not change

Review showed `gop_poor` is the validation-best cell at CRF 34, so it was frozen
and read as a second declared candidate. Compared **paired against the first**,
so Catmull-Rom cancels exactly:

| condition | gop_poor − gop_uniform | wins | p |
|---|---|---|---|
| CRF 18 | -0.1229 [-0.1536, -0.0826] | 1/10 | 0.0039 |
| CRF 26 | -0.0408 [-0.0632, -0.0176] | 1/10 | 0.0156 |
| CRF 34 | +0.0148 [+0.0070, +0.0226] | 9/10 | 0.0078 |

At the primary endpoint `gop_poor` is +0.0148 dB — thirteen times below the
0.20 dB displacement margin — while losing 0.12 dB at CRF 18. **The default is
not displaced.** The test reproduced what validation already showed, which is the
point: the decision was determined before the read.

### Dense CRF curve

| CRF | production | candidate | input dB |
|---|---|---|---|
| 18 | +0.7214 | +0.9089 | 30.71 |
| 22 | +0.5608 | +0.7835 | 30.29 |
| 26 | +0.3627 | +0.5961 | 29.67 |
| 30 | +0.1781 | +0.3966 | 28.81 |
| 32 | — | +0.3004 | 28.30 |
| 34 | +0.0545 | +0.2306 | 27.75 |
| 36 | — | +0.1751 | 27.18 |

Production fell to zero by CRF 34. The candidate decays gradually and is still
+0.175 dB at CRF 36.

### Temporal — no improvement established

| model | residual ratio | output sharpness | excess-residual / excess-sharpness |
|---|---|---|---|
| production | 1.2427 | 0.01480 | 0.9346 |
| candidate | 1.1624 | 0.01369 | 1.0440 |

The ratio moved 6.5%, but the candidate is also 7.5% softer, and the tool's own
blur control shows 14.9% is purchasable at sigma 0.5 by softness alone.
**The neural stage remains less temporally stable than Catmull-Rom under both
models and no temporal improvement is established.** An earlier draft reported
this as an improvement; that was the metric responding to spatial frequency.

### Runtime

Whole neural stage p50 6.34 ms against production's 6.43, p95 7.40 against
7.44, 38.9% of a 60 Hz budget in both arms, 59.7 presented fps, no budget
fallback in either. The graph is byte-identical and only weights differ, so this
measures that nothing regressed rather than which is faster. One 20-second run
per arm, unreplicated: the 10-versus-0 decoder-drop difference is session noise
and is not attributed to the model.

### Faces — a separate set, reported separately

Milestone 5 could not measure faces: the candidate clips were 9:16 vertical
sources whose active picture was 1214 px wide, so reaching a 2560x1440 master
required a 2.11x synthetic upscale and the "ground truth" was interpolated.
This milestone sourced eight landscape clips whose active picture is genuinely
larger than the master, verified by `cropdetect` and by inspecting extracted
frames. The four letterboxed sources crop to 3840x1608 and are then
*downscaled* 0.90x to 1440 height — a real downscale on both axes, never an
upscale. Alignment passes on all eight.

**This set never enters the ten-clip headline** and selected nothing.

| condition | production | gop-video |
|---|---|---|
| CRF 18 | +0.5615, 8/8, p=0.0078 | **+1.4341**, 8/8, p=0.0078 |
| CRF 26 | +0.3177, 8/8, p=0.0078 | **+0.9457**, 8/8, p=0.0078 |
| CRF 34 | +0.1001, 5/8, p=0.1172 | **+0.4462**, 8/8, p=0.0078 |

The gains are larger here than on the aerial corpus, and CRF 34 moves from not
significant to 8/8. **How narrow this claim must be:** eight clips, one
institution, largely one event series, press and studio lighting, mostly static
talking heads — the alignment check itself flags several as near-static. The
honest reading is *on eight NASA Artemis-II press and portrait clips, faces are
now measurable against a genuine optical-downscale reference and the model
improves them at every compression level.* It is not a general claim about
faces, and the corpus cannot support one.

### Capacity probe (Part E) — is the information there?

The milestone asked for an offline diagnostic oracle: is there recoverable
information at CRF 34 that a 6,291-parameter model fails to exploit, or is it
destroyed? Two attempts, one useful.

**Real-ESRGAN x2plus (16.7M parameters, BSD-3) is the wrong instrument.** It
loses 1.05 dB to Catmull-Rom on 10/10 clips at CRF 34. That is not a defect in
the model: it is adversarially trained for perceptual quality and trades PSNR
for hallucinated texture, so it cannot answer a fidelity-headroom question. A
distortion-oriented oracle was needed instead.

**C64D8 — the same architecture family, 302,019 parameters, 48x the shipped
model — trained on the same data with the same L1 loss.** This is a capacity
probe, not a production candidate; runtime was never considered and it is far
too slow for the frame budget. Diagnostic only, and it selected nothing.

| condition | oracle vs Catmull-Rom | shipped vs Catmull-Rom | headroom |
|---|---|---|---|
| CRF 26 typical | +0.8781 (10/10) | +0.5961 | **+0.2819** |
| CRF 34 poor | +0.4113 (10/10) | +0.2306 | **+0.1806** |

**Verdict: MODEST HEADROOM.** The information at CRF 34 is not destroyed —
48x the parameters recovers a further +0.18 dB, comparable to the whole gain
the shipped model achieves there. But the trade is poor: that model cannot run
in a 16.67 ms budget, and the same +0.18 dB at CRF 34 was obtained this
milestone by changing the training corpus at **zero** runtime cost. On its own
validation set the 48x model is only +0.32 dB better, so capacity is giving
sharply diminishing returns at this corpus size.

A first attempt at this probe diverged at the default learning rate and
produced ~10 dB output. It is mentioned because an undertrained oracle bounds
nothing, and reporting one as evidence would have been worse than reporting
none.

### Quality signal (diagnostic, Part U)

| signal | pooled r | within-clip r | clip-centred r |
|---|---|---|---|
| `gradientEnergy` | +0.052 | +0.940 (+0.87..+0.99) | +0.799 |
| `highFreqEnergy` | +0.106 | +0.950 (+0.89..+1.00) | +0.810 |
| `blockiness` | +0.050 | -0.880 (-0.98..-0.77) | -0.451 |
| `lumaVariance` | -0.104 | +0.929 (+0.87..+0.99) | +0.830 |

An earlier draft read the pooled column and concluded no signal predicts the
gain. That was Simpson's paradox: the gain falls steadily with compression inside
a clip, but the spread between clips at one CRF dwarfs that trend. Within a
stream these signals track the gain almost perfectly; across streams they carry no
calibration. A fixed global threshold cannot work — a per-stream adaptive one
might. `lumaVariance`, a pure content control, correlates as strongly as the
sharpness signals, which warns that within a clip they largely measure the same
thing.

## Milestone 6 — Training-data scale and diversity

Milestone 5.5 showed the bottleneck was data, not architecture. This milestone
asked how far the existing 6,291-parameter network goes on a much larger and
more varied captured-video corpus. The short answer: **the model improves
substantially, but very little of that improvement comes from corpus size.**

Environment: Apple M5 base, macOS 26.6.2, Chrome for Testing 152.0.7977.42,
adapter `apple / metal-3`. Training on MPS, evaluation on CPU.

### Corpus

| | v1 (M5.5) | v2 (this milestone) |
|---|---|---|
| clips | 12 | **151** |
| creators | 8 | **108** |
| shoots | 10 | **146** |
| categories | 0 (unlabelled) | **8** |
| duration | — | **315 min** |
| effective creators (1/HHI) | 6.5 | **84.8** |
| largest creator share | 25% | **2.0%** |

Nothing is downloaded: ffmpeg seeks into each source over HTTP and decodes only
the ~3 seconds it contributes, which turned 52 GB of transfers into a rounding
error. Identity is pinned by the Commons SHA-1, a 2 MiB prefix SHA-256 and the
exact byte length. That is weaker than a whole-file hash and is labelled as
such: it detects replacement behind a stable URL, not a re-encode preserving
the header.

Validation (16 clips) and confirmation (17 clips) are creator-disjoint from
training **by construction** — whole creators are assigned to one role before
any clip is chosen.

### Data-scaling curve, architecture fixed

Equal-step: 16,200 optimizer updates at every scale, with the cosine schedule
and checkpoint cadence both running on **updates**, so all scales execute the
same schedule shape and get the same 60 validation opportunities. Three seeds.

| scale | clips | mean dB | seed sd | CRF 18 | CRF 26 | CRF 34 |
|---|---|---|---|---|---|---|
| `N12` | 12 | +0.5214 | 0.0172 | +0.947 | +0.491 | +0.126 |
| `N24` | 24 | +0.5980 | 0.0087 | +1.067 | +0.568 | +0.159 |
| `N48` | 48 | +0.5707 | 0.0188 | +1.048 | +0.530 | +0.134 |
| `N96` | 96 | +0.5978 | 0.0216 | +1.095 | +0.557 | +0.142 |
| `N151` | 151 | +0.6242 | 0.0165 | +1.127 | +0.588 | +0.158 |
| M5.5 shipped | 12 | +0.5594 | — | +0.992 | +0.530 | +0.157 |

**Twelve times the data buys +0.103 dB, and none of it is statistically
established.** The curve is not monotonic — N24 sits above N48 — and the four
adjacent permutation p-values are 0.100, 0.100, 0.200, 0.200, where 0.100 is
the attainable floor at three seeds per arm. The endpoint contrast sits at that
floor too. These are point estimates; the word "buys" is descriptive.

An earlier version of this table was measured with the cosine stepped per
epoch, which gave the larger corpora a 7.8% cumulative learning-rate advantage
and 159 versus 12 chances to draw a lucky checkpoint. Fixing that raised every
model by roughly +0.11 dB and left the shape unchanged.

### Separating more data from more gradient updates

| scale | protocol | steps | mean dB |
|---|---|---|---|
| `N12` | equal-step | 16,200 | +0.5214 |
| `N12` | equal-epoch | 6,120 | +0.2506 |
| `N151` | equal-step | 16,200 | +0.6242 |
| `N151` | equal-epoch | 81,180 | +0.6086 |

At 60 epochs each, N151 beats N12 by **+0.3580 dB** — the figure a naive
dataset-size comparison reports. At equal updates the same contrast is
**+0.1028 dB**, so only **29%** of it survives equalising compute.
This is a decomposition at one chosen reference budget, not a unique causal
split: repetition is inherent to fixed compute, and N12 itself gains +0.27 dB
going from 60 to 159 passes. The defensible claim is narrow — most of what
looks like a corpus-size effect is training length.

### Diversity and creators

At a fixed 48 clips, the content-diverse arm beats the concentrated arm by
**+0.0243 dB (p = 0.200)** — not established.

A creator-count ablation was also run and **is withdrawn**: review showed its
arms were not matched (48 versus 47 clips, 14,016 versus 13,152 patches, and
differing per-category patch weights), and the pipeline that produced them is
not reproducible from the committed tools. The earlier claim that content
diversity helps while creator diversity does not is **not supported** by this
milestone and should not be quoted.

### Final candidate

Five seeds on the full corpus, 60 epochs, **all trained after the selection
rule was committed**. The first attempt at this was invalid — two of its five
seeds predated the rule by 42 seconds and one was the selected model — and was
discarded rather than defended.

| seed | mean dB | CRF 18 | CRF 26 | CRF 34 |
|---|---|---|---|---|
| 11 | +0.5895 | +1.324 | +0.710 | +0.207 |
| 12 | +0.5925 | +1.336 | +0.716 | +0.205 |
| 13 | +0.6005 | +1.361 | +0.727 | +0.205 |
| 14 **(selected)** | +0.6124 | +1.392 | +0.741 | +0.207 |
| 15 | +0.6089 | +1.377 | +0.737 | +0.208 |

Mean +0.6008, sd 0.0100; M5.5 shipped model on the same set
+0.4411. Seed 14 is both the argmax and the lower of the
two seeds inside the 0.01 dB tie band, so the rule and the argmax agree here.

### Confirmation set

Seventeen clips, eleven creators, all eight classes, creator-disjoint from
training. **Read twice**: once for the superseded candidate, once for this one.
Both reads are reported; the set is no longer virgin and the milestone says so.

| tier | vs Catmull-Rom | vs M5.5 shipped |
|---|---|---|
| CRF 18 | **+1.3868** [+1.115, +1.666] 17/17 | **+0.4224** [+0.350, +0.499] 17/17 |
| CRF 26 | **+0.6561** [+0.467, +0.842] 17/17 | **+0.1922** [+0.156, +0.232] 17/17 |
| CRF 34 | **+0.1214** [+0.051, +0.187] 13/17 | **+0.0359** [+0.023, +0.050] 17/17 |
| all tiers | **+0.7214** [+0.550, +0.893] 17/17 | **+0.2168** [+0.178, +0.259] 17/17 |

**By class and tier** — pooled columns are not quoted, because pooling hid a
negative cell in the first version of this analysis:

| class | CRF 18 | CRF 26 | CRF 34 |
|---|---|---|---|
| daylight | +1.5728 | +0.8358 | +0.1700 |
| faces | +2.0224 | +1.0336 | +0.2983 |
| lowlight | +1.3215 | +0.5148 | +0.1230 |
| motion | +0.6841 | +0.1102 | -0.0907 |
| nature | +1.1041 | +0.5493 | +0.1468 |
| text | +1.5565 | +0.6993 | +0.0568 |
| texture | +0.4927 | +0.1025 | -0.0069 |
| urban | +1.8186 | +1.0054 | +0.1717 |

Three of four pre-registered criteria hold outright: positive at every tier,
intervals excluding zero at typical and poor, and clear majorities. The fourth
does not — **motion at CRF 34 is −0.0907 and texture at CRF 34 is −0.0069**,
both on two clips. Neither is a collapse, but neither is positive, and with
most classes resting on two clips the per-class ordering is indicative only.

### Regression and faces benchmarks

Both share creators with the training corpus — three with the ten-clip set,
two with faces, including a pair shot on the same river with the same drone a
month apart. Every number is therefore given twice, and the creator-disjoint
column is the one to quote.

| condition | M5.5 shipped | M6, all clips | M6, creator-disjoint |
|---|---|---|---|
| CRF 18 | +0.9089 (10/10) | +1.1527 (10/10) | **+1.1518** (7/7) |
| CRF 26 | +0.5961 (10/10) | +0.7479 (10/10) | **+0.6900** (7/7) |
| CRF 34 | +0.2306 (10/10) | +0.2697 (10/10) | **+0.2035** (7/7) |

| faces | M5.5 shipped | M6, all clips | M6, creator-disjoint |
|---|---|---|---|
| CRF 18 | +1.4341 | +1.9951 | **+1.9167** (3/3) |
| CRF 26 | +0.9457 | +1.2696 | **+1.1654** (3/3) |
| CRF 34 | +0.4462 | +0.5524 | **+0.5394** (3/3) |

The faces benchmark is eight clips from largely one institution, and only three
survive the creator-disjoint filter. It cannot carry a general faces claim.

### Temporal and runtime

Residual ratio 1.1624 → 1.1191 on a -1.1% sharpness change. **No temporal
regression, and no improvement claimed** — this metric answers to spatial
frequency, as Milestone 5.5 established at the cost of a retraction.

| model | p50 | p95 | budget | presented | fallback |
|---|---|---|---|---|---|
| aethersr-c16d2-gopvideo rep1 | 5.95 ms | 6.96 ms | 36.0% | 59.7 | no |
| aethersr-c16d2-v2corpus rep1 | 5.80 ms | 6.88 ms | 35.2% | 59.7 | no |
| aethersr-c16d2-gopvideo rep2 | 5.67 ms | 6.85 ms | 35.1% | 59.7 | no |
| aethersr-c16d2-v2corpus rep2 | 5.61 ms | 6.92 ms | 34.4% | 59.7 | no |

Runtime is unchanged, as a byte-identical inference graph requires.

### Verdict

**Data scaling: diminishing returns.** Over 12 → 151 clips the return is
+0.103 dB at equal compute, not statistically established, and non-monotonic.
The corpus was still worth building — it is what makes a long training run
something other than repetition, and the shipped model gains +0.217 dB on
independent footage — but the gain is mostly training length, and another 150
clips is not indicated.

## Milestone 7 — Structural reparameterization

Machine: Apple M5, macOS 26.6.2. Browser: Chrome for Testing 152.0.7977.42,
`apple / metal-3`. Training on MPS, `torch 2.14.0`.

The question: does a training-time block of **linear** branches sitting before
the existing `tanh` — which collapses exactly into the deployed 3×3
convolution — reach a better optimum than the ordinary network? The fused graph
is unchanged, so this is a claim about optimization, never about capacity.

### What was compared

Four rungs × three seeds, all on one frozen 151-clip corpus (43,488 patches,
digest `3f73af7f…`), all 16,200 optimizer updates, scored on a 16-clip
validation corpus at CRF 18/26/34.

| Rung | Training-time block | Train params | Deployed params | Mean Δ vs production | Seed sd |
| --- | --- | ---: | ---: | ---: | ---: |
| `R0` | 3×3 (control) | 6,291 | 6,291 | −0.1620 dB | 0.0181 |
| `R1` | 3×3 + 1×1 | 6,835 | 6,291 | −0.1504 dB | 0.0055 |
| `R2` | R1 + identity | 6,835 | 6,291 | −0.1535 dB | 0.0035 |
| `R3` | R2 + 1×3 + 3×1 | 9,971 | 6,291 | **−0.1373 dB** | 0.0126 |

`R3` wins the ladder outright: **+0.0247 dB over the R0 control**, outside the
0.01 dB tie band, so the simplicity tie-break never engages. It leads at every
compression tier — CRF 18 −0.239 against R0's −0.276, CRF 26 −0.133 against
−0.158, CRF 34 −0.040 against −0.051.

### What the statistics do and do not say

The registered test is an exact seed-level permutation. At three seeds per arm
its **smallest attainable two-sided p is 0.100**, and that is what it returned.
It therefore establishes nothing either way, and `R3` winning is a *selection
under a pre-committed rule*, not a significance claim.

Three post-hoc re-poolings, reported as description only because they were
computed after the binding result:

| Pooling | Result |
| --- | --- |
| per clip, across CRFs | `R3` beats `R0` on **14 of 16** clips (sign test p = 0.0042) |
| per category × CRF | `R3` beats `R0` in **20 of 24** cells |
| per category × CRF | `R3` is best of all four rungs in only **15 of 24** cells |

The last row is the least flattering and the most informative: nine cells are
led by a different rung, and `R3` loses to `R0` outright at faces@18, faces@26,
lowlight@34 and texture@18.

None of these are independent replications. All three re-pool **the same 16
clips and the same 3 seeds** the registered test already used, so a favourable
count here cannot rescue a p sitting on its floor. What they show is that the
advantage is spread across the corpus rather than carried by one or two clips —
and, in the 15/24 row, that it is not uniform.

### Nothing shipped, and why

Five fresh seeds (11–15) were trained for `R3` alone. The best, seed 12, scores
**−0.1259 dB against the frozen production model**. The pre-registered
replacement criterion requires **≥ +0.10 dB**, so it fails at its first
condition and the remaining conditions were never reached. **The production
model is retained, unchanged.**

What is measured: every arm here trained 16,200 optimizer updates, the shipped
model trained 81,180, and all four rungs land ~0.14 dB below it. What is **not**
measured: any arm at the production budget. No matched-budget run exists in this
milestone, so the budget asymmetry is a **confound large enough to explain the
gap, not a demonstrated cause of it** — an architecture explanation has not been
excluded by measurement, only rendered untestable by the design.

The design itself is the defect, and it is mine. Holding the budget constant is
correct for comparing rungs against each other; setting the replacement gate
against a model trained five times longer then made the two halves of the
protocol incommensurable. The nearest arm missed the +0.10 dB threshold by
0.23 dB, so no candidate came close — but "would never have passed" is a claim
about runs nobody made, and it is not asserted here. Recorded as a flaw rather
than reinterpreted after the fact.

### Runtime parity

Alternating A/B/A/B, 720p60 H.264 → 2560×1440, training stopped so nothing else
held a Metal context. Each pass discards a 15 s warm-up, resets counters, then
runs a 30 s window. The `gpu upscale` bracket opens at ingest and closes at our
own present/blit — the whole upscale stage on the `importExternalTexture` path —
and excludes video decode and the browser's own compositing. `n=240` is the
trailing window the stats ring buffer keeps, not every frame: each pass rendered
~1,750 frames and the percentiles describe the last 240.

| Pass | GPU p50 | GPU p95 | 60 Hz budget | Presented | Fallback |
| --- | ---: | ---: | ---: | ---: | --- |
| production rep1 | 6.09 ms | 7.28 ms | 36.9% | 59.6 fps | none |
| R3-seed12 rep1 | 6.02 ms | 7.34 ms | 36.6% | 59.6 fps | none |
| production rep2 | 6.31 ms | 7.63 ms | 38.6% | 59.6 fps | none |
| R3-seed12 rep2 | 6.63 ms | 7.94 ms | 39.9% | 59.6 fps | none |

Pairwise, the candidate is **−0.07 ms** on the first pass and **+0.32 ms** on
the second, against a production model whose own two passes differ by
**0.22 ms**. So one pair sits inside production's own variation and one does
not; only the *mean* difference, 0.125 ms, is smaller than that spread. Two
paired passes cannot bound a sub-millisecond difference and no such bound is
claimed — what the data supports is that both models held every gate and the
between-model differences are the size of the production model's own
run-to-run variation.

**GPU memory: not measured.** WebGPU exposes no device or process memory query
to JavaScript and the production pipeline carries no memory instrumentation, so
there is no figure to report and none is invented. What can be stated is
structural: every allocation in `neural-upscaler.ts` is sized from source
dimensions, features, depth and precision, never from weight values. Computed
from those allocation sites at 1280×720 with f16 activations, both models come
to an identical **73,741,056 bytes** — 59.0 MB of ping/pong activations,
14.7 MB output texture, 12.9 kB of weights. That establishes parity of the
*requested* resources only. Actual device memory is unmeasured, and identical
requests do not exclude a difference in driver or allocator behaviour, so no
claim is made that the two models consume the same device memory.

The zero-cost property is therefore established structurally rather than by
these timings: 9,971 training parameters deploy as 6,291, with tensor names,
lengths, layer descriptors and normalisation identical to the shipped model.

An earlier runtime attempt was discarded, not reported: it ran while training
held the MPS context, both second passes fell back to Catmull-Rom, and the
windows were unequal (n=39 against n=240).

### Equivalence evidence

Nine randomized R1/R2/R3 models were exported with matching golden vectors and
verified in-browser in both precisions, with both file hashes re-checked before
dispatch. CPU branch→fused worst error 1.19e-6; JSON reload error exactly zero;
WebGPU f32 stage maximum 1.41e-6, f16 maximum 5.67e-3.

### Against the published literature

Every row below is from the primary paper. Deltas are that paper's own metric on
its own data, never an AetherVSR result.

| Work | Reparameterized | Deployed size | Task / data | Reported gain | Matched-budget plain control? |
| --- | --- | ---: | --- | ---: | --- |
| RepVGG, CVPR 2021 ([2101.03697](https://arxiv.org/abs/2101.03697)) | 3×3 + 1×1 + identity | 14.33 M (B0) | ImageNet top-1 | plain 72.39 → 75.14 (**+2.75 pp**) | yes, 120 epochs, same settings |
| DBB, CVPR 2021 ([2103.13425](https://arxiv.org/abs/2103.13425)) | K×K + 1×1 + avg-pool + branches | 11.68 M | ImageNet top-1 | ResNet-18 69.54 → 70.99 (**+1.45 pp**) | yes, plus duplicate-branch controls |
| RepSR, 2022 ([2205.05671](https://arxiv.org/abs/2205.05671)) | Rep block, frozen BN | **3.70 K** – 602.9 K | ×4 SR, five sets, Y-PSNR | at 3.70 K, median **+0.01 dB** across five sets (Set5 −0.02, B100 0.00, U100 +0.01, DIV2K +0.03, Set14 +0.12); at 11.90 K, median **+0.03 dB** | no — vs ECBSR, not a plain control |
| ECBSR, ACM MM 2021 | full ECB vs **plain** baseline | **10.20 K** (M4C16) | **×2** SR, five sets, Y-PSNR | +0.09, +0.08, +0.06, **+0.16**, +0.10 dB — median **+0.09 dB**, every set positive | **yes — a true plain control, same settings** |
| PlainUSR, 2024 ([2409.13435](https://arxiv.org/abs/2409.13435)) | RepMBConv | 333 K | ×4 SR, DIV2K-valid | **+0.08 dB** at identical 26.8 ms | yes, same config |
| SPAN, CVPRW 2024 | rep vs no-rep | 48-channel | ×4 SR | **+0.02 – +0.08 dB** | same 1e6 iterations |
| ESPAN, CVPRW 2025 | RepVGG/EDBB/RRRB/GRep | ~192 K | ×4 SR, NTIRE'25 LD-valid | see below | yes, same settings |
| NTIRE 2022 efficient-SR report | 3×3 + 1×1 + derivative + skip | small models | ×4 SR | "slight gain", explicitly **0.02 dB** | no controlled schedule |
| CLB, CVPRW 2022 ([NTIRE](https://openaccess.thecvf.com/content/CVPR2022W/NTIRE/papers/Wang_Efficient_Image_Super-Resolution_With_Collapsible_Linear_Blocks_CVPRW_2022_paper.pdf)) | collapsible linear blocks | 0.79 M | ×4 SR, DIV2K val | pruned IMDN 28.97 → 29.00 (**+0.03 dB**) | yes; a further +0.05 dB came from two-stage training, not the blocks |

**Our +0.0247 dB sits at the median of the directly comparable evidence, not
below it.** An earlier draft of this table quoted RepSR's Set14 figure of
+0.10–0.13 dB and concluded ours was low by comparison. That was the same
post-hoc pooling error this milestone criticises elsewhere: Set14 is RepSR's
best of five sets, and at our size scale the per-set deltas are −0.02, 0.00,
+0.01, +0.03 and +0.12, a median of **+0.01 dB** with one set actually
negative. The corrected reading is that at 3.70 K–11.90 K parameters, RepSR's
typical set-level gain is **+0.01 to +0.03 dB** — bracketing our figure rather
than exceeding it.

The closest comparison in kind agrees. CLB isolates collapsible linear blocks
from the training schedule and is left with **+0.03 dB**, almost exactly ours,
and its authors are explicit that a further +0.05 dB came from two-stage
training rather than from the blocks. NTIRE 2022 reports "slight gain, 0.02 dB"
for small models and SPAN +0.02–0.08 dB. Only the ImageNet classification work
(RepVGG +2.75 pp, DBB +1.45 pp) is in a different regime entirely.

None of this rescues our result, and it does not settle the magnitude either.
The effect remains unestablished at p = 0.100 and untested at the production
budget. The literature is **mixed** at our scale: RepSR and CLB sit at roughly
+0.01 to +0.03 dB, while ECBSR's matched plain ablation reports +0.09 dB. So
the honest position is that the expected size of this effect is *unresolved*,
with schedule, task and data all still confounded — not that schedule alone is
the problem, nor that our magnitude is comfortably normal.

**The least favourable comparison, and the one closest to us in design.**
ECBSR's Table 3 (×2, M4C16, **10.20 K** deployed parameters, Y-channel
PSNR/SSIM) is a *matched ablation*: full ECB against a **plain** baseline,
rather than against a rival reparameterization as in RepSR. It reports +0.09,
+0.08, +0.06, +0.16 and +0.10 dB across Set5, Set14, B100, Urban100 and DIV2K
— median **+0.09 dB with no set negative**, and here the paper's pooled
"about 0.1 dB" summary is fair rather than cherry-picked.

It is the closest match we have on *upscaling factor, deployed size and control
design* — but not on task or data: ECBSR is still-image SR, we upscale
compressed captured video, and PlainUSR is also a same-config control at a much
larger 333 K. So this is not an apples-to-apples result, and we should not
treat +0.09 dB as the number we ought to have hit. We also should not comfort
ourselves with the CLB and RepSR medians alone while the closest-matched
ablation reports several times what we measured, consistently across its sets.

That is *consistent with* the schedule hypothesis without proving it: we
trained to a fifth of our own production schedule, while ECBSR reports its
result under its own documented training setting, whose iteration count we have
not verified and do not assert. Task and data differ too, so schedule is one
candidate explanation among several. It is exactly the comparison Milestone 8
has to make.

**Scale — our size is covered, and that is the surprise.** RepSR reports
M4C8 at **3.70 K** and M4C16 at **11.90 K** deployed parameters, bracketing our
6,291. At those sizes the per-set deltas against ECBSR are, for **M4C8**,
median **+0.01 dB** (range −0.02 to +0.12) and for **M4C16**, median
**+0.03 dB** (range −0.02 to +0.10); in both, **Set14 is the outlier** driving
the paper's headline and **Set5 is negative**. So the literature does reach our
scale, and at that scale its typical set-level gain is the same order as ours.
Two caveats keep that from being reassuring: RepSR's comparison is against
ECBSR at equal deployed size, not against a plain control, and its task is ×4
SR on DIV2K stills, not ×2 on compressed captured video.

**Training length — the finding that most threatens our result.** ESPAN's
Table 7 trains identical architectures to 300 k and 500 k iterations. Every
reparameterized variant's advantage *shrinks* as training lengthens: RepVGG
+0.208 → +0.134 dB, EDBB +0.303 → +0.205, GRep[2,0] +0.317 → +0.223. Gains
persist but decay by roughly a third over that stretch. Our arms ran 16,200
updates against production's 81,180, so if that pattern holds here, our
+0.0247 dB is more likely an **over**-estimate of what survives at full
schedule than an under-estimate. This is the opposite of a convenient reading
and it is why Milestone 8 is a budget-matched rerun rather than a victory lap.

Two further sources get cited for this and neither carries it. **SPAN**'s
multi-stage table shows the *absolute* score saturating (Set5
32.18 → 32.20 → 32.20, Urban100 26.10 → 26.13 → 26.13, the third stage adding
exactly nothing on all four sets) — that is score saturation, not the
rep-versus-plain gap narrowing, and its repeats are weight-loaded continuations
rather than independent budgets or seeds. **RepVGG**'s 120- against 200-epoch
rows (B2g4, 78.50 → 79.38 pp) change augmentation and regularisation at the
same time, so they are not a budget effect at all. ESPAN is therefore the
**only** well-controlled horizon curve we found, and a single source is a thin
basis for the expectation we are carrying into Milestone 8.

**Branch vocabulary — agrees with us.** RepVGG's own ablation climbs
monotonically (plain 72.39, +1×1 73.15, +identity 74.79, full 75.14), DBB shows
diverse branches beating duplicated ones at equal training cost (70.99 against
70.29), and ESPAN's GRep variants with more branches lead. Our ordering, with
R3 (1×3 + 3×1 + identity + 1×1) ahead of R1, matches. Our R2 does not: adding
the identity alone scored slightly *below* R1, where RepVGG's identity was its
single largest step. At our effect size that inversion is well inside seed
noise and we do not read anything into it.

**Statistical practice — we report more than most, but the field is not
silent.** DBB does report mean ± sd over five runs, though only for its CIFAR
ablations; its ImageNet rows, and the primary sections of RepVGG, RepSR, ECBSR,
PlainUSR and the NTIRE reports, give single runs per configuration. SPAN's
"mean of 5" is runtime timing on an RTX 3090, not seed variance. So the
literature does **not** establish whether our 0.004–0.018 dB seed sd is typical
for this kind of model, and we should not claim it does. What can be said is
narrower: our registered test could not establish a +0.0247 dB effect precisely
because we measured that spread, and had we reported one run per configuration
as most of these papers do, this milestone would have declared a clean win.

### Withdrawn

An earlier nine-model screen is **withdrawn, not reported**. Constructing the
optional branches consumed global RNG draws, so `body.1`, the head and the data
order differed between arms — a confound the size of the signal. It read
R1 − R0 = +0.0052 dB, the opposite direction from this corrected screen, which
is exactly why it was withdrawn rather than published.

## Milestone 8: matched-budget R0/R3 result

**NO SELECTED ADVANTAGE; RETAIN PRODUCTION.** All six registered runs completed
81,180 updates with matched effective initialization, paired data streams and
60 eligible checkpoint draws. The fixed-final R3 minus R0 mean is
**-15.789624 dB**; all three paired gaps are negative. Original best-validation
exports are a separate secondary comparison, also negative. No fresh R3 seeds
or deployment candidate are authorized by this result.

### Environment and apparatus

Measured on Apple M5, 24 GiB, macOS 26.6.2 build 25G83; Python 3.12.13,
PyTorch 2.14.0, NumPy 2.5.3, Pillow 12.3.0. Training used MPS; captured scoring
used CPU float32, four intra-op threads and deterministic algorithms. Browser,
display refresh and window state do not apply to this offline quality test.
No new browser/runtime performance result is claimed.

The N151 recovered training cache was shared byte-for-byte between arms; it is
not claimed identical to the lost M6 cache. Captured validation used the frozen
16-clip repaired manifest, H.264 GOP CRFs 18/26/34, 24 fps, eight paired frames
per cell, 1280x720 input and 2560x1440 reference. The 512 frozen PNGs comprise
128 shared reference frames and 384 compressed inputs. RGB PSNR is averaged
over frames, then equally over three tiers per clip and 16 clips per seed;
SSIM is supplementary. The 49 model exports and Catmull-Rom use the same cells.

Registration `c955743`, original training execution `e60b113`, recovery/run
evidence `d1e50c6`, CPU repair `7c430c9`, repeated parity `4e94a0f`, and committed
CPU scores `89e20b4` establish chronology. The guarded report was generated at
`89e20b4`. [Raw frame metrics](results/m8-scores.json),
[all paired statistics](results/m8-report.json), and
[training curves and artifacts](results/m8-runs.json) retain full precision.
JSON whitespace was compacted with parsed-value equality checked; the published
hashes refer to those compact bytes.

The initial MPS captured pass was invalid: identical inference weights produced
different metrics. **All of that pass and its derived analyses are withdrawn.**
Original bytes remain in immutable commit `7c430c9`, with a current
[withdrawal index](results/m8-withdrawn-mps/withdrawal.json). They are not used
in any M8 table here. The [repair](docs/M8-SCORING-REPAIR.md) restored the original
CPU reference without changing training, checkpoints, seeds or selection rules.
Two separate parity processes, including reversed model order, matched exactly
on 11 cells. The full CPU pass independently evaluated duplicate weights on
1,152 paired frames, with zero maximum output/PSNR/SSIM discrepancy. Independent
audit reconstructed all 4,800 frame means and 25,340 numerical comparisons;
maximum report residual was 3.55e-15. This is not an independent inference replay.

Full CPU scoring took **13,547.4864 s**, one whole-run wall-clock interval covering
verification, model loading, frame decoding, all inference/metrics and aggregate
construction, before output serialization. It is not inference latency or a
GPU timing. Serialized training subprocess wall times (Popen through wait/log
drain, excluding runner verification) were:

| Seed | R0 seconds | R3 seconds | Best R0 update | Best R3 update |
|---|---:|---:|---:|---:|
| 8101 | 1704.4349 | 2252.1507 | 81180 | 10824 |
| 8102 | 1450.9740 | 2179.7717 | 81180 | 8118 |
| 8103 | 1454.7601 | 2150.4861 | 75768 | 9471 |

R3-8101 was restarted from zero after battery exhaustion, using the same seed
and unchanged source because no resumable state survived. Its incomplete logs
remain archived; interrupted duration and exact last optimizer update are
**not measured**. No incomplete attempt or best-of-restarts enters this table.

### Paired results

All values below are captured-validation RGB PSNR differences in dB, R3 minus R0.

| Statistic | Fixed final (primary) | Original best (secondary) |
|---|---:|---:|
| Seed 8101 | -0.333521 | -0.211530 |
| Seed 8102 | -25.072357 | -0.243481 |
| Seed 8103 | -21.962996 | -0.195144 |
| Mean | **-15.789624** | **-0.216718** |
| Median | -21.962996 | -0.211530 |
| Minimum | -25.072357 | -0.243481 |
| Maximum | -0.333521 | -0.195144 |
| Range | 24.738836 | 0.048338 |
| Sample SD (ddof=1) | 13.475362 | 0.024583 |

The registered exact paired two-sided sign-flip test enumerates eight sign
assignments; two are at least as extreme, **p=0.25**. This is the minimum possible
with three pairs, so it cannot establish significance at alpha=0.05. Calibration
requires sign exchangeability/symmetry under the null. The finite-seed selection
rule, not a significance claim, stops continuation when the primary mean is
nonpositive. Secondary checkpoint results cannot override it; historical MPS
patch-based selections were retained, not reselected on CPU.

| CRF | Fixed-final gap | Original-best gap |
|---|---:|---:|
| 18 | -17.749164 | -0.338939 |
| 26 | -15.928153 | -0.211939 |
| 34 | -13.691557 | -0.099276 |

Every category-by-CRF cell is shown, including all negative cells. These are
descriptive comparisons, not additional rejection opportunities.

| Category | Final 18 | Final 26 | Final 34 | Best 18 | Best 26 | Best 34 |
|---|---:|---:|---:|---:|---:|---:|
| daylight | -17.787290 | -16.119690 | -14.438264 | -0.026864 | -0.041495 | -0.059626 |
| faces | -17.150187 | -15.159734 | -12.629879 | -0.349107 | -0.222653 | -0.090530 |
| lowlight | -11.872242 | -9.863744 | -7.637628 | -0.331052 | -0.172628 | -0.069814 |
| motion | -22.477696 | -20.850790 | -18.722647 | -0.304742 | -0.194156 | -0.119456 |
| nature | -21.226468 | -19.812459 | -17.926944 | -0.281173 | -0.163342 | -0.086424 |
| text | -16.650993 | -14.635993 | -12.246447 | -0.331136 | -0.212786 | -0.088938 |
| texture | -18.588722 | -16.531743 | -14.159509 | -0.530005 | -0.332886 | -0.145139 |
| urban | -16.807861 | -15.192916 | -12.867046 | -0.405298 | -0.269925 | -0.119626 |

Full 16-clip tables, all three seed gaps per clip, and all 48 individual cells
are in `fixedFinal.perClip/perCell` and `bestValidation.perClip/perCell` of the
[report](results/m8-report.json). Seed-averaged R3 loses on all 16 clips in both
comparisons. Categories have one to three clips; they are not equally weighted
in the overall metric.

### Observed horizons, not convergence

| Update | Seed 8101 | Seed 8102 | Seed 8103 | Mean R3-R0 |
|---|---:|---:|---:|---:|
| 5412 | +0.003336 | +0.024993 | +0.042289 | +0.023539 |
| 10824 | -0.029132 | -26.691128 | +0.014948 | -8.901770 |
| 16200 | -2.540686 | -26.742595 | -21.836362 | -17.039881 |
| 29766 | -1.404463 | -24.960129 | -21.863677 | -16.076090 |
| 50061 | -1.192791 | -25.029868 | -21.910633 | -16.044431 |
| 64944 | -0.344346 | -25.056300 | -21.954562 | -15.785069 |
| 81180 | -0.333521 | -25.072357 | -21.962996 | -15.789624 |

The early positive gap was not retained. The aggregate and seeds 8101/8102
cross from positive to negative between observed updates 5,412 and 10,824;
seed 8103 crosses between 10,824 and 16,200. These bracket observations, not an
identified optimizer step. Final minus 16,200 gap is +1.250257 dB overall;
per seed +2.207165, +1.670238, -0.126633. All endpoint signs remain negative.
The aggregate gap increased (became less negative), but this does not describe
a monotone trajectory or establish convergence or infinite-horizon behavior.

R3 fixed-final absolute PSNR is 33.727819, 9.004522 and 12.095512 dB versus R0's
34.061340, 34.076878 and 34.058508. Two R3 seeds deteriorated severely; seed
8101 partly recovered after an earlier decline. The independent training audit
found no violated training invariant; a poor outcome is not itself a code bug.
The mechanism remains unresolved. Finite logged losses do not certify every
historical gradient; no seed was removed or optimizer setting tuned post hoc.

M7 remains a separate historical experiment: R0 mean 33.923474, R3 33.948200,
gap **+0.024727 dB** at its fully annealed 16,200-update budget. Its original
[screening scores](results/m7-corrected-screening.json), SHA256
`0d9755d9cc84786ff0ff20cb1fb7b1fe2ac6de77af177850f62c18ee6d7efc67`, were reaggregated.
M8's 16,200 snapshot is part of an 81,180-update cosine, with different seeds
and compensated identity initialization. It is not a replication of M7's short
schedule and does not isolate training length alone. CPU production and
Catmull-Rom scores match M7 exactly in all 48 cells: mean PSNR 34.085466 and
33.321994, respectively. M8 fixed-final R0/R3 versus production are -0.019890 /
-15.809515 dB; original-best contrasts are -0.020282 / -0.237000 dB.

### Literature and decision limits

The M7 literature text above is historical, including its predictive language;
it is not the interpretation of M8. Evidence reviewed here is heterogeneous in
effect size and control design. RepSR's cited M4C8/M4C16 comparisons use ECBSR,
not a plain control, with negative Set5 cells; its x4 DIV2K MATLAB-bicubic
still-image/Y-metric setup differs from compressed-video x2 RGB scoring.
ECBSR's small x2 plain-control ablation is closer in scale/control but remains
still-image Y-metric SR; its exact ablation iteration count was not independently
verified. ESPAN reports same-architecture plain-control comparisons at 300k and
500k updates, on a different x4 task and data. Two points cannot establish
convergence or monotonic gap evolution. None predicts an AetherVSR effect size
or explains the observed deterioration. RepSR HTML and the ECBSR author repo
were checked during M8; ECBSR Table 3 and ESPAN Table 7 PDF extraction was
unavailable, so those details retain the earlier recorded evidence rather than
a claim of fresh primary-table verification.

The registered primary rule prohibits fresh seeds 8201-8205. Candidate validation,
one-time confirmation, bootstrap, temporal and alternating runtime gates are
**not reached, not passed**. Confirmation remains an unfrozen proposal: source
native-resolution/usable-interval evidence, alias/shared-shoot clearance and
qualifying text coverage remain unresolved. No confirmation frames were scored.

[Structural checks](results/m8-structural-parity.json) verified all 48 M8 exports
retain the deployed 6,291-parameter graph. At 720p input/1440p output, f16,
RGBA8 ingest/output, calculated requested buffers and texture payloads total
77,427,856 bytes (optional stage timestamp buffers add 96). This includes
13,392 weight bytes, two 29,491,200-byte activations, ingest 3,686,400, output
14,745,600 and uniforms 64; it excludes implementation/driver overhead, query
sets, pipelines, bind groups, browser decode/composite/swapchain and pipeline
timers. **Actual device memory and new runtime performance: not measured.**
No inference speedup or actual-memory equality is inferred from graph equality.

Production SHA256 remains
`d76fae7a295cdcdaecb44e39f8c87ff68a59ca1e07fc7cfc347d252d3cad358a`.
No runtime, shader, acquisition or presentation change was made. The recommendation
is to retain production and stop this registered R3 path, not to claim that
structural reparameterization never works. Any future diagnosis is a separate
experiment; M9 has not been implemented and does not require a replacement model.

## Milestone 9: adaptive runtime performance

**Decision: REPLACE BudgetGuard, with measured scope limits.** The controller
runs only the frozen production C16D2 or Catmull-Rom; it predicts runtime fit,
not which scene looks better. There was no training or production-weight change.

On Apple M5/24 GB, macOS 26.6.2/25G83 and native Chrome 153.0.8010.12, the
post-amendment exact-CFR 720p60 -> 1440p run covered 600.0011 active foreground
seconds: **59.6116 rendered / 59.9149 presented fps**, neural GPU p50/p95
**6.3142/9.8922 ms** over 35,617 samples, 182 callback skips plus 133 decoder
drops over 35,949 presented frames (**0.87624%**), and no fallback, probe or
error. Its 298 loop rewarm/confirmation changes were not tier oscillation.

Whole-stage hardware timestamps include ingest through final blit, excluding
decode, CPU encoding, pre-span queue wait and browser composition. Rates and
loss cover the full active interval; percentiles use raw neural samples, not
trailing aggregates. First/last two-minute p95 were 10.1558/5.7581 ms. That is
observed drift; temperature and power are not measured.

CFR controlled overload fell back **0.4057 s** after injection. Four failed
probes increased backoff to 4/8/16/30 s; recovery was confirmed on genuine neural
evidence **16.3560 s** after load removal. A single measured **48.1729-ms** frame
caused no fallback. Normal 1080p30/60 -> 4K rows retained neural in short runs;
no general suitability or cross-vendor claim follows.

Not all short-window loss checks passed: original irregular-cadence 720p60 Auto
was **2.56696%**, its baseline control **7.42602%**, and short CFR Auto **1.05791%**.
Those valid observations remain visible, not overwritten by the passing long
window. The CFR source change was explicitly documented after observing loss;
the controller and acceptance thresholds were not tuned afterward.

The [full 23-section report](docs/M9-REPORT.md) contains all 13 matrix rows,
failed/withdrawn apparatus history, exact source hashes, state transitions,
old/new trace comparison, 12 native lifecycle journeys and 6 byte-identical
old/new output checks. [Acceptance data](results/m9-acceptance.json) pins the
raw captures. Actual device memory, energy and universal stutter-free playback
remain **not measured**. Publication status is in [M9 status](docs/M9-STATUS.md).

## Milestone 10: extension MVP measurements

**Verdict: EXTENSION MVP PARTIAL, not complete or READY.** These extension
measurements are separate from M9's harness results above. The long run passed
duration, FPS and no-fallback checks but failed the absolute 1% combined-loss
gate. Relative overhead allowances do not excuse that failure. Whole extension
reload remains unverified, and only one public player attached successfully.
Acceptance and frozen tolerances are recorded in
[docs/M10-PREREGISTRATION.md](docs/M10-PREREGISTRATION.md) and
[docs/M10-CALIBRATION-PLAN.md](docs/M10-CALIBRATION-PLAN.md).

### M10 environment and identity

| Field | Recorded value |
|---|---|
| Machine | Mac17,2, Apple M5 MacBook Pro, 24 GB unified memory |
| OS | macOS 26.6.2 |
| Browser | Chrome for Testing 153.0.8010.12 |
| GPU timestamps | Available; default browser quantization, not M9's Dawn overrides; no unsafe WebGPU or web-security override |
| Window / power | 1200x820 viewport, headful foreground, AC power |
| Display refresh rate | **not measured**; no earlier milestone's refresh measurement is imported |
| Source | Exact-CFR 1280x720 H.264/MP4, 60/1 fps; SHA256 `8d81acbe164da1d62b7d0d02a3cc66915c96e8aa90d45cac34d818fc33df1d4a` |
| Output / import | 2560x1440, exact 2x; production external-texture import |
| Model | Unchanged C16D2, 6,291 parameters; SHA256 `d76fae7a295cdcdaecb44e39f8c87ff68a59ca1e07fc7cfc347d252d3cad358a` |
| Production payload | 263,008 bytes; SHA256 `724507ec7d3e7a8c9a4ce7bf0fc772f2d2de9f56c1218693db52d6cba195258a` |
| Warmup / windows | Five seconds after actual runtime readiness; separate 30-second control/comparator windows and one >=600-active-second Auto window |

GPU whole-stage timestamps bracket neural ingest through the final blit. They
exclude decode, CPU import/command recording/submit, pre-span queue wait,
browser-internal import work and browser composition/presentation. Quantiles
use available raw samples whose submission time falls in the measured window,
not trailing 240-sample aggregates. Pending readbacks drain afterward without
extending the rate denominator. Missing timestamp samples are not zero-cost
frames. The harness and extension have different CSS/composition workloads;
this is not an isolated causal comparison of adapter cost.

### Final ten-minute Auto window

| Metric | Result / scope |
|---|---|
| Active runtime interval | 600001.5 ms; passes the literal 600000-ms gate |
| Wall observation interval | 600000.8 ms; denominator for pipeline rates below. The independent native video observer has its own synchronous boundaries; runtime active time is a separate duration gate |
| Rendered / presented frames | 35,011 / 35,887 |
| Rendered / presented fps | 58.3515888645 / 59.811586918; both pass >=58 |
| Callback skips / decoder drops | 876 / 847, over the full window |
| Combined loss | **4.8011814863%; FAIL <=1% absolute gate** |
| Runtime tier | Neural throughout |
| Tier changes / owner changes / errors | 0 / 0 / 0 |
| Rewarm state records | 299; lifecycle evidence rewarming, not fallbacks or tier oscillation |
| Whole-stage GPU samples | 34,862 available samples for 35,011 rendered frames |
| Whole-stage GPU p50 / p95 | 6.488064 / 7.667712 ms, over those available whole-window samples |
| Core CPU p50 / p95 | 0.1 / 0.2 ms per measured frame, import/encode/submit bracket |
| Shared driver CPU p50 / p95 | Below timer resolution / 0.1 ms per measured callback; not zero CPU cost |
| Discovery + geometry | 0.209333 ms per playback second, aggregate owned work over the long window; excludes other adapter and browser work |

The registered combined-loss calculation is
`100 * (skips + decoder drops) / presented frames`, here
`100 * (876 + 847) / 35887`. These are distinct counters, not a measurement of
mutually exclusive lost frames. Neither counter is subtracted from the other.
CPU brackets are not GPU execution time or whole-renderer CPU; do not add nested
attachment callbacks to driver time, or sum overlapping CPU brackets. Below
resolution is not a measured zero.

| Long-run segment | Rendered fps | Whole-stage GPU p50 / p95 (ms) |
|---|---:|---:|
| First 120 seconds | 58.641667 | 6.88128 / 7.86432 |
| Last 120 seconds | 57.858333 | 6.029312 / 6.946816 |

Segment rates and GPU quantiles apply only to their respective 120-second
windows, not to the full-run sample population. The last-window rate is below
58 fps even though the full-window rate passes. GPU times fell while rendered
rate also fell; no causal or thermal attribution follows. Temperature, energy,
actual GPU residency and whole-renderer CPU are **not measured**.

### Final short Auto comparison

Each row is its own 30-second window after the same readiness warmup. Rates and
loss cover the full window; GPU quantiles use that window's available raw
whole-stage neural samples: 1,758 harness and 1,737 extension samples. The first
and last 120-second long-run segments contain 7,007 and 6,914 GPU samples.

| Consumer | Rendered fps | Combined loss | GPU p50 (ms) | GPU p95 (ms) |
|---|---:|---:|---:|---:|
| Standalone harness Auto | 58.86352728 | 3.44635909% | 5.373952 | 6.291456 |
| Production extension Auto | 58.16414622 | 5.13392857% | 5.89824 | 7.012352 |

The paired GPU comparison **PASSes** the frozen extension-minus-harness
allowances of **0.6 ms p50 / 1.3 ms p95**. Both rows still exceed the 1%
absolute-loss reference. The relative pass is not an absolute performance pass,
nor proof of the cause of loss. No-extension, installed-idle and activated
Baseline controls are separate evidence arms. Inactive arms have no upscaler
processing rate or GPU time: those metrics are **not measured**, not zero.

### Functional integration and parity

| Surface | Recorded outcome |
|---|---|
| Native production journeys | 40 PASS |
| Diagnostic journeys | 44 PASS; not substitutes for production acceptance |
| Whole extension reload | **UNVERIFIED**, native action timeout; not counted as a pass |
| Public Shaka clear-content player | **PASS**, 180.026923 s; seek, pause, resizes and container fullscreen |
| Shaka scroll down/back | **N/A**, no page scroll extent; not an exercised scroll pass |
| Public Plyr / Video.js | **NEGATIVE geometry**; one successful public player imposes a PARTIAL ceiling |
| Production external-import parity | 3/3 exact input and output RGBA hashes against the same harness within this route |
| Test sampled-import parity | 3/3 exact input and output RGBA hashes against the same harness within this route |

Parity is paused, instrumented replay with matched input/model/import route,
not a cross-route equivalence claim, SR-quality measurement or real-time
benchmark. Resource/control mocks establish contracts, not hardware pixel
evidence. The public-player results establish only tested integration, not
objective image improvement on unknown ground truth.

The supported adapter scope is the top document plus accessible open shadow
roots, not iframe or closed-shadow ownership. Native controls and showing
native tracks are unsupported; PiP/direct-video fullscreen preserve original
video. Page-owned playback, DOM and styles stay authoritative and unmodified.
The production permission set is `activeTab`, `scripting`, `storage`, with no
permanent hosts, web-accessible resources or MAIN-world execution. Activation
is per document; only the chosen mode persists per origin.

### Final evidence archive

Final capture archive, indexed by the closure report:

```text
results/m10-evidence.json
results/m10-final-performance-02.json.gz
results/m10-final-performance-02.bare.json.gz
results/m10-final-performance-02.idle.json.gz
results/m10-final-performance-02.base.json.gz
results/m10-final-performance-02.harness.json.gz
results/m10-final-performance-02.auto.json.gz
results/m10-final-performance-05.json.gz
results/m10-final-performance-05.long.json.gz
```

The manifest indexes provenance; the `02` captures hold the final short controls
and paired consumers, and `05.long` holds the sustained Auto evidence. See
[docs/M10-REPORT.md](docs/M10-REPORT.md) for acceptance, clean-clone checks and
publication status.
M11 cross-vendor validation is recommended only after the absolute-loss and
whole-extension-reload gaps are closed; no M11 implementation or cross-vendor
performance claim is included.

## Milestone 10.5: repeated delivery acceptance

**EXTENSION MVP PARTIAL. Both final delivery-loss gates failed.** M10's earlier
PARTIAL verdict and registered 4.801181% result above are not retroactively
changed. [Counter audit](docs/M10.5-COUNTERS.md) proves possible overlap, not its
amount; the historical sum remains binding. Do not relabel it unique physical
display loss, or label playback-quality drops decoder-only.

### Final environment and scope

Apple M5 Mac17,2 MacBook Pro, 24 GB; macOS 26.6.2; Chrome for Testing
153.0.8010.12. AC power, native 1200x760 content, DPR2, window at desktop(40,40)
fully on built-in 1512x982 logical display. Physical refresh, temperature, energy,
GC and GPU residency are **not measured**. This is not pooled with the earlier
emulated1200x820/DPR1 legacy replications or M9's Dawn-override timings.

Same CFR H.2641280x720,60/1fps source
`8d81acbe164da1d62b7d0d02a3cc66915c96e8aa90d45cac34d818fc33df1d4a`, fixed C16D2
model `d76fae7a295cdcdaecb44e39f8c87ff68a59ca1e07fc7cfc347d252d3cad358a`, external
import, 2560x1440 output. Production payload265958 bytes,
`a796a9ec1b0a1f050f992d3d712bf1164799eeb073ca23d5035a61199ee228c3`, measurement
source `51ca58c46e7a1a43096af1e43a53d5c4aa30ae2f`.

[Preregistration](docs/M10.5-PREREGISTRATION.md) at `cd4ab5b` requires two
independent passes. Each final trial has five seconds of stable warmup, then
at least600 seconds wall/active time. FPS divides successful submission/presented
counter deltas by the wall observation interval; active time is separately gated.
No final retries or omitted valid trials.

| Final metric | final-1 | final-2 |
|---|---:|---:|
| Wall / active ms | 600001.5 / 600004.8 | 600001.4 / 600002.5 |
| Submitted / presented frames | 35242 / 35883 | 35346 / 35891 |
| Rendered / presented fps | 58.736520 / 59.804850 | 58.909863 / 59.818194 |
| Callback skips / quality drops | 641 / 607 | 545 / 495 |
| Registered combined loss | **3.477970% FAIL** | **2.897662% FAIL** |
| Quality-drop / callback-gap % | 1.688785 / 1.786361 | 1.377142 / 1.518487 |
| Whole-upscale GPU samples | 35092 | 35197 |
| GPU p50 / p95 ms | 5.963776 / 6.815744 | 5.898240 / 6.619136 |
| GPU max ms | 8.781824 | 8.847360 |
| Core CPU p50 / p95 ms | 0.2 / 0.3 | 0.2 / 0.3 |
| Driver callback p50 / p95 ms | 0.1 / 0.2 | 0.1 / 0.2 |
| Discovery + geometry ms/s | 0.320666 | 0.310333 |
| Submission deficit / tier / owner changes / errors | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |

Combined loss is `100*(skips+qualityDrops)/runtimePresented`. Quality-drop rate
uses quality-total instead; do not add the component percentages. Available GPU
samples select submitted-in-window timestamps and include cold samples. The GPU
bracket excludes decode/import, pre-span queue wait, CPU submission and browser
composition/presentation. Missing samples are not zero-time frames; readbacks
drain after closing, outside rate denominators. Core CPU brackets import/encode/
submit; shared-driver CPU includes the nested attachment callback. Discovery and
geometry omit other adapter/browser work. None is total renderer CPU. Final
instrumentation includes frame metadata/attempts but no extra rAF/long-task/owned
timing/Chrome trace; neutrality is not assumed.

| Slice | Rendered fps | Presented fps | GPU samples | GPU p50 / p95 ms |
|---|---:|---:|---:|---:|
| final-1 first120s | 58.658333 | 59.833333 | 7009 | 6.160384 / 7.143424 |
| final-1 last120s | 58.058333 | 59.800000 | 6937 | 5.963776 / 6.422528 |
| final-2 first120s | 59.141667 | 59.800000 | 7067 | 5.898240 / 6.619136 |
| final-2 last120s | 58.691667 | 59.833333 | 7013 | 5.963776 / 6.815744 |

Both late-window gates pass. Quality slice endpoints use outward native samples
with recorded coverage, not interpolated counts. Late-rate decline remains
visible; it does not imply thermal throttling.

### Attribution and other gates

Before behavior changes, both additional legacy extension600s replications failed
loss at5.516550% and3.335005%; both paired harness replicas also failed at3.891516%
and3.062757%. Thirty-two balanced short trials plus twelve instrumentation trials
showed wide run variation, callback deficits with no GPU, zero runtime submission
deficits and no consistent baseline benefit. The four observed extension-minus-
matched-harness FPS differences favored extension, but their mechanism is unknown.
No controller/model change is justified. Bounded traces correlate compositor
updates and callback batches, not exact unique-frame loss or GPU execution.

Final native production45/45, diagnostic49/49 and within-route paused output
parity6/6 pass. UI package reload passes; runtime-API reload automation remains
unverified. Final public evidence: Shaka PASS, Plyr control-stack NEGATIVE,
Video.js two source stalls after seek despite earlier candidate success. These
are not calibrated public performance/quality measurements.

Full environment, every run, provenance, failed attempts, reviewers and scoped
claims: [docs/M10.5-REPORT.md](docs/M10.5-REPORT.md),
[results/m105-final.json](results/m105-final.json),
[results/m105-comparison.json](results/m105-comparison.json),
[results/m105-verification.json](results/m105-verification.json).
Raw long/Chrome traces stay local under the owner-approved50MiB policy; compact
hashes/recipes are committed. A hash reference is not a redistributed raw trace.

## Milestone 10.6: native delivery floor and public controls

**PARTIAL, Case D. No normalized-readiness ADR.** Historical M10/M10.5 records
above are unchanged. Four native600s controls all exceeded1% combined loss;
that does not establish observer-free or physical-display loss.

### Environment and boundaries

Apple M5 Mac17,2/24GB, macOS26.6.2, Chrome for Testing153.0.8010.12 on AC.
Native1200x760 content/DPR2, outer1200x903 at(40,40), fully on built-in1512x982
logical display. Physical refresh/scanout, temperature, energy and GC: not measured.
Same CFR1280x720 H.26460fps,4.016667s looping source SHA256
`8d81acbe164da1d62b7d0d02a3cc66915c96e8aa90d45cac34d818fc33df1d4a`.
Same6291-parameter C16D2 model SHA256
`d76fae7a295cdcdaecb44e39f8c87ff68a59ca1e07fc7cfc347d252d3cad358a`.
Measurement source `e102e11d2711c9181c35c4d783e8f139b739df78`; production265958-byte
payload `0234676686877988956343821d5668caa8ba868d9c589b601bb8ef7b25e7d59d`.

Preregistered ABDC / BCAD / CDBA / DACB; four600000ms sessions per arm with5s
warmup and fresh profiles. A is native/no extension; B is a real diagnostic
attachment without GPU/pipeline/controller; C is production Baseline; D is Auto
stable neural at opening. Same original640x360 fixture. One41.2909s B blur attempt
is retained and excluded; same ordinal repeated, preceding A retained unchanged.

Common loss is `100*(native callback gaps + boundary quality drops)/native
presented delta`; populations may overlap. Rates divide boundary count deltas by
whole native wall windows, including natural loops/stalls. C/D historical capture
and exact accumulated RuntimeSession metrics are separately preserved. Quality
drop percentage uses quality-total denominator; it is not decoder-only. No
unique-frame correction, pixel readback or guessed observer subtraction.

### Long-run results

| Arm / repetition | Combined % | Callback or submitted fps | Final120 same rate |
|---|---:|---:|---:|
| A1 native | 3.895490 | 57.581168 | 57.641667 |
| B1 attached, no processing | 4.201798 | 57.389656 | 57.275000 |
| D1 Auto | 3.927636 | 58.599883 | 58.491667 |
| C1 Baseline | 5.886452 | 58.014807 | 58.358333 |
| B2 | 5.726210 | 56.489878 | 56.100000 |
| C2 | 5.277096 | 58.191531 | **57.941667 FAIL** |
| A2 | 4.135014 | 57.424751 | 57.666667 |
| D2 | 5.231472 | 58.213256 | 58.266667 |
| C3 | 5.687613 | 58.079932 | 58.808333 |
| D3 | 2.117700 | 59.148067 | 59.300000 |
| B3 | 4.243419 | 57.376533 | 57.508333 |
| A3 | 4.415939 | 57.259828 | 56.866667 |
| D4 | 5.542706 | 58.119874 | 58.241667 |
| A4 | 4.605281 | 57.148248 | 56.941667 |
| C4 | 4.651876 | 58.383148 | 58.533333 |
| B4 | 4.677630 | 57.106372 | 57.316667 |

A/B rates are native callbacks; C/D are successful submissions. No processing
rate is measured for A/B. First/last120s are half-open entry-time slices; the
first summed presented delta can span before the slice. All eight active
attempt deficits and native/runtime alignment residuals are zero; B qualification
passes4/4. All active owner/tier/error/cleanup checks pass; C2 fails late rate.
All16 loss values exceed1%. No valid low-performance run was replaced.

| Treatment vs A | Mean loss penalty pp | One-sided95% upper pp | Mean cadence penalty fps | One-sided95% upper fps |
|---|---:|---:|---:|---:|
| B | +0.449333 | 1.374140 | +0.262889 | 0.810435 |
| C | +1.112828 | 2.057615 | -0.813856 | -0.427100 |
| D | -0.058053 | 1.783801 | -1.166771 | -0.588877 |

Four run-level contrasts, df3 t bounds; frozen limits0.5pp/0.5fps. Negative
cadence penalties favor treatment. Four of six upper bounds fail noninferiority;
no active lower bound exceeds its margin, so Case B is not established. Native
mean4.262931%, SD0.311978, one-sided95% lower3.895832%; two-sided95% interval
[3.766504,4.759358]. Independence/normality assumptions and drift limit inference.
Full actual contrasts, SD/ranges and intervals: [results/m106-floor.json](results/m106-floor.json).

### Observer, public and regression limits

Nine60s N/L/R observer trials show rich-minus-lean callback differences
-0.400085,+1.781615,-0.749595fps. N has no callback metric. Observer-free
distortion is unbounded, independently blocking Case C. Three12s visual proxies
verify nonblank endpoint screenshots and rAF marker displacement, not physical
scanout. Primary GPU histograms are cumulative attachment diagnostics, not newly
isolated primary-window GPU quantiles; no such timing is claimed.

Twelve public180s Video.js journeys reproduce target stalls3/3 in each native,
installed-inactive, Baseline and Auto arm. All six active journeys retain visible
misalignment and other binding checks; seven original pause/resume actions fail,
and recovery is censored. Formal causal/public-scope verdict **UNRESOLVED**,
not no-added-harm. Final Shaka passes1/2 (other offscreen rejection); Plyr remains
a safe control-stack rejection. Production45/45, diagnostic49/49, UI reload and
final output parity3 external+3 sampled pass. No production model/controller change.

Environment, amendments, every excluded attempt and measurement scopes:
[docs/M10.6-REPORT.md](docs/M10.6-REPORT.md),
[observer](results/m106-observer.json), [proxy](results/m106-proxy.json),
[public](results/m106-public.json), [verification](results/m106-verification.json).

## Milestone 10.7: presentation qualification failed

**Presentation FAIL; overall extension PARTIAL; M11 GATED.** No production
watchdog qualified. The initial candidate and later proof variants below are
retained unsuccessful research apparatus, not a final performance results table.
No normalized delivery score or controller/model change follows.

### Superseded and nonqualifying candidates

Apple M5 Mac17,2/24GB, macOS26.6.2, native Chrome153.0.8010.12, AC,1200x760/DPR2
at(40,40) on the built-in display. Physical refresh/scanout are not measured.
Exact local H.2641280x72060/1 CFR4.016667s loop,640x360 CSS, external import and
unchanged C16D2. Each cost run follows5s warmup;60s counters and wall-time CPU
samples bracket the stated calls. GPU histograms are cumulative session scope,
not per-window GPU quantiles. Layout/style attribution is not measured.

Initial18-run blocks012/120/201/021/210/102 retained all six run pairs. Native
callback/submission cadence-penalty upper95: S1 **0.719600fps**, S2 **0.927326fps**,
both above0.5fps. S2 additional geometry/guard upper95 was2.130253ms/s, below3,
but that does not waive cadence failure. Six-pair df5 t bounds, not frame-level
replicates. Same-neural rewarm/stable transitions were correctly distinguished
from forbidden tier changes/probes; original raw classifier flags remain retained.

Later single-run proof, flat-snapshot and static-accessor probes measured total
geometry+guard work **12.216483 / 11.619651 / 11.538160ms/s**, respectively.
Guard p95 stored values were0.2999999821 /0.2000000179 /0.2000000179ms: no
rounding-based pass against0.2ms. These are separate nonqualifying probes, not
paired estimates; the3ms/s gate is an *additional-work paired upper bound*, not
a standalone total-work threshold. No revised paired bound was measured.

Guard/full-reconciliation timings are non-nested; driver/attachment timings nest
guard work and must not be summed with it. Short intrusive V8/read profiles are
diagnostic, not qualifying CPU/cadence windows or evidence to subtract observer
cost. Earlier28-case proof pilots passed local checks but do not establish final
production synchronization. Public and candidate-final acceptance were gated
after owner-directed failed closure.

[Full report and scopes](docs/M10.7-REPORT.md),
[initial comparison](results/m107-strategy-initial.json),
[proof/cost diagnosis](results/m107-proof-diagnosis.json),
[independent native regressions](results/m107-verification.json).

## Milestone 10.8: architecture feasibility, no cost entrant

**NO ARCHITECTURE QUALIFIED.** Local Apple M5/Chrome153 study rejected the
tested A/D sentinel variants on stale object-fit, B on ownership restoration and
C on invasive host-layout changes. Candidate neural cadence, guard percentiles,
paired extra JS and driver costs: **not measured**. Qualifying cost trials were
NOT RUN under preregistered safety/restoration hard stops. No cheap-dummy timing
is a720p60 performance result; browser-maintained layout is not free renderer work.
The historical S2 timings above remain nonqualifying and are not a new paired
contrast. Production payload and previous verdicts are unchanged.
[Report and boundaries](docs/M10.8-REPORT.md), [evidence](results/m108-feasibility.json).

## Milestone 10.9: observable contract, costs not run

**NO USEFUL OBSERVABLE CONTRACT QUALIFIED.** The bounded simple-chain study
completed19 preliminary local cases before required fullscreen recovery remained
unresolved; output was hidden, not a measured unsafe fullscreen exposure. Separate
property/attribute ownership models stopped unsafe. No combination completed the
usefulness, safety, recovery, rendered crop/control and restoration prerequisites.
Candidate neural cadence, driver penalties, paired additional JS, guard acceptance
percentiles and visible-fraction cost gates are **not measured; COSTS NOT RUN**.
No diagnostic timing on the small synthetic30fps fixtures is a720p60 performance
result. The six-pair M10.8 protocol and all thresholds are unchanged.
[Report](docs/M10.9-REPORT.md), [compact evidence](results/m109-feasibility.json).

## Reproducing

```bash
npm install
npm run dev
```

Open the printed URL in a Chromium-based browser with WebGPU, **keep the window
frontmost**, let it warm up, press **reset stats**, wait, then press **copy
benchmark JSON**.

Query parameters make a run reproducible from a URL:

| Parameter | Values | Effect |
|---|---|---|
| `clip` | absolute path under `/media/...` | Selects the clip |
| `filter` | `catmull-rom`, `bilinear` | Selects the upscaler |
| `import` | `copy` | Forces the copy fallback path |
| `compare` | `off` | Hides the before/after slider and skips its extra draw |
| `stabilise` | `off` | Starts with the temporal pass off |

Example — the first row of the 60 fps table:

```
http://127.0.0.1:5173/?clip=/media/aethervsr-testclip-720p60-h264.mp4&filter=catmull-rom
```
