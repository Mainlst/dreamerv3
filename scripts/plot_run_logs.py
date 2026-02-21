#!/usr/bin/env python3
"""Plot DreamerV3 key metrics into a single dashboard image."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import DefaultDict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


Series = DefaultDict[str, List[Tuple[float, float]]]


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
      description="Plot key scalar metrics from a DreamerV3 run directory.")
  parser.add_argument(
      "run_dir",
      type=Path,
      help="Run directory that contains metrics.jsonl and/or scores.jsonl")
  parser.add_argument(
      "--outdir",
      type=Path,
      default=None,
      help="Output directory (default: <run_dir>/plots)")
  parser.add_argument(
      "--smooth",
      type=int,
      default=1,
      help="Moving average window size (default: 1 = no smoothing)")
  parser.add_argument(
      "--max-points",
      type=int,
      default=5000,
      help="Downsample each series to at most this many points (default: 5000)")
  return parser.parse_args()


def is_scalar_number(value: object) -> bool:
  if isinstance(value, bool):
    return False
  return isinstance(value, (int, float)) and math.isfinite(float(value))


def load_jsonl(path: Path, series: Series) -> int:
  if not path.exists():
    return 0
  count = 0
  with path.open("r", encoding="utf-8") as f:
    for line in f:
      line = line.strip()
      if not line:
        continue
      row = json.loads(line)
      if "step" not in row:
        continue
      step = float(row["step"])
      for key, value in row.items():
        if key == "step" or not is_scalar_number(value):
          continue
        series[key].append((step, float(value)))
      count += 1
  return count


def moving_average(values: List[float], window: int) -> List[float]:
  if window <= 1 or len(values) <= 1:
    return values
  out: List[float] = []
  running = 0.0
  for i, v in enumerate(values):
    running += v
    if i >= window:
      running -= values[i - window]
    denom = min(i + 1, window)
    out.append(running / denom)
  return out


def downsample(xs: List[float], ys: List[float], max_points: int) -> Tuple[List[float], List[float]]:
  if max_points <= 0 or len(xs) <= max_points:
    return xs, ys
  stride = math.ceil(len(xs) / max_points)
  return xs[::stride], ys[::stride]


def get_metric_series(series: Series, candidates: List[str], smooth: int, max_points: int) -> Tuple[str, List[float], List[float]]:
  for metric in candidates:
    points = series.get(metric, [])
    if not points:
      continue
    points = sorted(points, key=lambda p: p[0])
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    ys = moving_average(ys, smooth)
    xs, ys = downsample(xs, ys, max_points)
    return metric, xs, ys
  return "", [], []


def plot_overview(series: Series, outdir: Path, smooth: int, max_points: int) -> int:
  # Each entry: (panel title, candidate metric keys in priority order)
  panels = [
      ("Episode Score", ["episode/score"]),
      ("Episode Length", ["episode/length"]),
      ("Policy FPS", ["fps/policy"]),
      ("Train FPS", ["fps/train"]),
      ("Replay Ratio", ["replay/replay_ratio"]),
      ("Opt Loss", ["train/opt/loss"]),
      ("Value Loss", ["train/loss/value"]),
      ("Policy Loss", ["train/loss/policy"]),
      ("GPU Util Avg", ["usage/nvsmi/compute_avg/gpu0", "usage/nvsmi/compute_max/gpu0"]),
  ]

  fig, axes = plt.subplots(3, 3, figsize=(16, 10), sharex=False)
  axes_list = list(axes.ravel())
  plotted = 0

  for ax, (title, candidates) in zip(axes_list, panels):
    metric, xs, ys = get_metric_series(series, candidates, smooth, max_points)
    if not xs:
      ax.text(0.5, 0.5, "N/A", ha="center", va="center", fontsize=11)
      ax.set_title(title)
      ax.grid(alpha=0.2)
      continue
    ax.plot(xs, ys, linewidth=1.4)
    ax.set_title(title)
    ax.set_xlabel("step")
    ax.set_ylabel(metric)
    ax.grid(alpha=0.3)
    plotted += 1

  fig.suptitle("DreamerV3 Training Overview", fontsize=14)
  fig.tight_layout(rect=[0, 0, 1, 0.97])
  fig.savefig(outdir / "overview.png", dpi=160)
  plt.close(fig)
  return plotted


def main() -> None:
  args = parse_args()
  run_dir: Path = args.run_dir.expanduser().resolve()
  outdir = (args.outdir or (run_dir / "plots")).expanduser().resolve()
  outdir.mkdir(parents=True, exist_ok=True)

  series: Series = defaultdict(list)
  loaded_lines = 0
  loaded_lines += load_jsonl(run_dir / "metrics.jsonl", series)
  loaded_lines += load_jsonl(run_dir / "scores.jsonl", series)

  if loaded_lines == 0:
    raise SystemExit(f"No JSONL lines loaded from {run_dir}.")
  if not series:
    raise SystemExit(f"No scalar series found in {run_dir}.")

  plotted = plot_overview(series, outdir, args.smooth, args.max_points)
  print(f"Plotted overview ({plotted} panels with data) to: {outdir / 'overview.png'}")


if __name__ == "__main__":
  main()
