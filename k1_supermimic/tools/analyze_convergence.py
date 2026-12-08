"""Find at which training iteration a SuperMimic run's metrics converged.

Reads the run's W&B history, from either
  * an offline/online W&B run directory or its run-*.wandb file
    (SuperMimic calls wandb.init() without dir, so it lands in
    <supermimic>/wandb/offline-run-<YYYYmmdd_HHMMSS>-<id>/), or
  * the console log saved from the training terminal (nohup / tee output).

Logging cadence: SuperMimic logs once every runner.log_interval (10) iterations
and uses the log counter as the W&B step, so iteration = step * log_interval.

Convergence of a metric: the curve is smoothed (centered moving average over
--window logged points); the converged value is the mean of the last --tail
fraction; the convergence iteration is the first point after which the smoothed
curve stays within --tol of that value, where tol is a fraction of the curve's
total range (start-to-end change). The slope over the tail tells whether it is
still drifting.

  python analyze_convergence.py <run dir | .wandb | console.log> [--plot out.png] [--json out.json]
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re

import numpy as np

# Metrics checked by default (regex on the W&B key); anything else with --keys.
DEFAULT_KEYS = (
  r"^Train/mean_reward$",
  r"^Train/mean_episode_length$",
  r"error_anchor_pos$", r"error_anchor_rot$", r"error_body_pos$", r"error_body_rot$",
  r"error_joint_pos$", r"error_joint_vel$",
  r"^Episode_Termination/", r"^Episode_Reward/",
)


def _wandb_records(path: str):
  """Raw records of a .wandb file (LevelDB-style log: 7-byte header ':W&B' + magic
  + version, then 32 KiB blocks of [crc32 u32][length u16][type u8][payload]).
  Read directly so that any wandb version (old datastore API removed) works."""
  block, hdr = 32768, 7
  data = open(path, "rb").read()
  if data[:4] != b":W&B":
    raise ValueError(f"{path}: not a .wandb file")
  pos, buf = hdr, b""
  while pos + 7 <= len(data):
    left = block - (pos % block)
    if left < 7:  # block trailer padding
      pos += left
      continue
    length = int.from_bytes(data[pos + 4:pos + 6], "little")
    rtype = data[pos + 6]
    payload = data[pos + 7:pos + 7 + length]
    pos += 7 + length
    if rtype == 0 and length == 0:
      continue
    if rtype == 1:  # FULL
      yield payload
    elif rtype == 2:  # FIRST
      buf = payload
    elif rtype == 3:  # MIDDLE
      buf += payload
    elif rtype == 4:  # LAST
      yield buf + payload
      buf = b""


def load_wandb(path: str) -> dict[str, list[tuple[int, float]]]:
  from wandb.proto import wandb_internal_pb2

  if os.path.isdir(path):
    files = sorted(glob.glob(os.path.join(path, "*.wandb")) + glob.glob(os.path.join(path, "**", "*.wandb"), recursive=True))
    if not files:
      raise FileNotFoundError(f"no .wandb file under {path}")
    path = files[0]
  series: dict[str, list[tuple[int, float]]] = {}
  for data in _wandb_records(path):
    rec = wandb_internal_pb2.Record()
    try:
      rec.ParseFromString(data)
    except Exception:  # noqa: BLE001  (truncated last record of a live run)
      continue
    if rec.WhichOneof("record_type") != "history":
      continue
    items = {}
    for it in rec.history.item:
      key = it.key or "/".join(it.nested_key)
      try:
        items[key] = json.loads(it.value_json)
      except json.JSONDecodeError:
        continue
    step = items.get("_step", rec.history.step.num if rec.history.HasField("step") else None)
    if step is None:
      continue
    for k, v in items.items():
      if k.startswith("_") or not isinstance(v, (int, float)) or isinstance(v, bool):
        continue
      if math.isfinite(v):
        series.setdefault(k, []).append((int(step), float(v)))
  return series


_ITER = re.compile(r"Learning iteration\s+(\d+)\s*/\s*(\d+)")
_KV = re.compile(r"^\s*(.+?):\s+(-?[0-9.]+(?:e[-+]?\d+)?)\s*s?\s*$")
_CONSOLE_NAME = {"Mean reward": "Train/mean_reward", "Mean episode length": "Train/mean_episode_length"}


def load_console(path: str) -> dict[str, list[tuple[int, float]]]:
  ansi = re.compile(r"\x1b\[[0-9;]*m")
  series: dict[str, list[tuple[int, float]]] = {}
  step = None
  with open(path, errors="ignore") as fh:
    for line in fh:
      line = ansi.sub("", line)
      m = _ITER.search(line)
      if m:
        step = int(m.group(1))
        continue
      if step is None:
        continue
      m = _KV.match(line)
      if not m:
        continue
      key = m.group(1).strip()
      key = _CONSOLE_NAME.get(key, key[len("Episode "):] if key.startswith("Episode ") else key)
      try:
        series.setdefault(key, []).append((step, float(m.group(2))))
      except ValueError:
        pass
  return series


def smooth(y: np.ndarray, w: int) -> np.ndarray:
  w = max(1, min(w, len(y)))
  pad = np.pad(y, (w // 2, w - 1 - w // 2), mode="edge")
  return np.convolve(pad, np.ones(w) / w, mode="valid")


def analyze(x: np.ndarray, y: np.ndarray, window: int, tail: float, tol: float) -> dict:
  s = smooth(y, window)
  n_tail = max(3, int(len(s) * tail))
  final = float(s[-n_tail:].mean())
  span = float(np.ptp(s))
  band = max(tol * span, 1e-12)
  outside = np.nonzero(np.abs(s - final) > band)[0]
  conv_idx = 0 if len(outside) == 0 else int(outside[-1]) + 1
  conv_idx = min(conv_idx, len(s) - 1)
  xt, yt = x[-n_tail:], s[-n_tail:]
  slope = float(np.polyfit(xt, yt, 1)[0]) if len(xt) > 2 and np.ptp(xt) > 0 else 0.0
  drift_tail = slope * float(np.ptp(xt))  # change over the tail window
  still_moving = abs(drift_tail) > band
  return dict(converged_iteration=int(x[conv_idx]), final_value=final, start_value=float(s[0]),
              range=span, tail_slope_per_1k_iter=slope * 1000, tail_drift=drift_tail,
              still_moving=bool(still_moving), last_iteration=int(x[-1]), points=len(x),
              _smoothed=s)


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("source", help="W&B run dir / .wandb file, or a saved console log")
  ap.add_argument("--log_interval", type=int, default=10, help="runner.log_interval (iterations per logged point)")
  ap.add_argument("--keys", nargs="*", default=None, help="regexes of metric keys (default: reward, length, tracking errors, terms)")
  ap.add_argument("--window", type=int, default=50, help="smoothing window in logged points (50 = 500 iterations)")
  ap.add_argument("--tail", type=float, default=0.1, help="fraction of the run taken as the converged value")
  ap.add_argument("--tol", type=float, default=0.05, help="convergence band as a fraction of the curve's range")
  ap.add_argument("--from_iter", type=int, default=0, help="ignore iterations before this (e.g. a resumed segment)")
  ap.add_argument("--plot", default=None)
  ap.add_argument("--json", default=None)
  ap.add_argument("--list", action="store_true", help="only list the metric keys found")
  args = ap.parse_args()

  is_wandb = os.path.isdir(args.source) or args.source.endswith(".wandb")
  series = load_wandb(args.source) if is_wandb else load_console(args.source)
  if not series:
    raise SystemExit("no metrics found")
  if args.list:
    for k in sorted(series):
      print(f"{k}  ({len(series[k])} points)")
    return

  pats = [re.compile(p) for p in (args.keys or DEFAULT_KEYS)]
  keys = sorted(k for k in series if any(p.search(k) for p in pats))
  results = {}
  print(f"source: {args.source}  ({'W&B' if is_wandb else 'console'}), iteration = logged step x {args.log_interval}")
  print(f"smoothing {args.window} points, converged value = last {args.tail:.0%}, band = {args.tol:.0%} of range\n")
  hdr = f"{'metric':52s} {'start':>10s} {'final':>10s} {'conv. iter':>11s} {'tail slope/1k it':>17s}  status"
  print(hdr)
  print("-" * len(hdr))
  for k in keys:
    pts = sorted(dict(series[k]).items())
    x = np.array([p[0] for p in pts], float) * args.log_interval
    y = np.array([p[1] for p in pts], float)
    keep = x >= args.from_iter
    x, y = x[keep], y[keep]
    if len(x) < 10:
      continue
    r = analyze(x, y, args.window, args.tail, args.tol)
    status = "STILL MOVING" if r["still_moving"] else "converged"
    print(f"{k[:52]:52s} {r['start_value']:10.4g} {r['final_value']:10.4g} {r['converged_iteration']:11d} "
          f"{r['tail_slope_per_1k_iter']:17.3g}  {status}")
    results[k] = (x, y, r)

  main_keys = [k for k in ("Train/mean_reward", "Train/mean_episode_length") if k in results]
  err_keys = [k for k in results if "error_" in k]
  print()
  for k in main_keys + err_keys:
    r = results[k][2]
    print(f"{k}: converged around iteration {r['converged_iteration']} of {r['last_iteration']}"
          + ("  (still drifting at the end: not converged)" if r["still_moving"] else ""))
  if main_keys or err_keys:
    conv = [results[k][2]["converged_iteration"] for k in main_keys + err_keys if not results[k][2]["still_moving"]]
    moving = [k for k in main_keys + err_keys if results[k][2]["still_moving"]]
    if conv and not moving:
      print(f"\n=> reward / tracking metrics all flat from about iteration {max(conv)}; "
            f"later checkpoints mainly cost time.")
    elif moving:
      print(f"\n=> not converged yet: {', '.join(moving)} still changing at the end of the run.")

  if args.json:
    out = {k: {kk: vv for kk, vv in r.items() if not kk.startswith("_")} for k, (_, _, r) in results.items()}
    with open(args.json, "w") as fh:
      json.dump(out, fh, indent=2)
    print(f"saved {args.json}")
  if args.plot and results:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ks = list(results)
    ncol = 3
    nrow = math.ceil(len(ks) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(5 * ncol, 3 * nrow), squeeze=False)
    for ax, k in zip(axes.ravel(), ks):
      x, y, r = results[k]
      ax.plot(x, y, color="0.75", lw=0.7)
      ax.plot(x, r["_smoothed"], color="C0", lw=1.5)
      ax.axvline(r["converged_iteration"], color="C3", ls="--", lw=1)
      ax.axhline(r["final_value"], color="C2", ls=":", lw=1)
      ax.set_title(k, fontsize=8)
      ax.set_xlabel("iteration", fontsize=8)
      ax.tick_params(labelsize=7)
    for ax in axes.ravel()[len(ks):]:
      ax.axis("off")
    fig.tight_layout()
    fig.savefig(args.plot, dpi=120)
    print(f"saved {args.plot}")


if __name__ == "__main__":
  main()
