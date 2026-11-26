#!/usr/bin/env python3
"""Build a visual before/after demo for time-based APNG trimming."""

from __future__ import annotations

import argparse
import html
import math
from pathlib import Path

import imageio.v3 as iio
import numpy as np
from PIL import Image, ImageDraw

WIDTH = 320
HEIGHT = 180
FRAME_DURATIONS_MS = [120, 180, 220, 160, 240, 200]
START_TIME = 0.23
END_TIME = 0.87


def make_source_frames():
    frames = []
    for index in range(len(FRAME_DURATIONS_MS)):
        frame = np.zeros((HEIGHT, WIDTH, 4), dtype=np.uint8)
        image = Image.fromarray(frame, mode="RGBA")
        draw = ImageDraw.Draw(image)

        x = 30 + index * 42
        draw.ellipse((x, 45, x + 56, 101), fill=(255, 122, 26, 235))
        draw.ellipse((x + 16, 61, x + 40, 85), fill=(255, 226, 191, 255))

        block_color = (24, 130, 255, 230) if index < 4 else (4, 190, 120, 230)
        draw.rounded_rectangle(
            (220 - index * 7, 126, 280 - index * 7, 158),
            radius=8,
            fill=block_color,
        )

        if index >= 2:
            draw.rectangle((18, 132, 70, 160), fill=(235, 50, 90, 210))

        frames.append(np.asarray(image))

    return frames


def expected_clip(frames, durations_ms, start_time, end_time):
    expected_frames = []
    expected_durations = []
    elapsed = 0.0

    for frame, duration in zip(frames, durations_ms):
        frame_start = elapsed
        frame_end = elapsed + duration / 1000
        clip_start = max(start_time, frame_start)
        clip_end = min(end_time, frame_end)
        clip_duration = clip_end - clip_start

        if clip_duration > 0:
            expected_frames.append(frame)
            expected_durations.append(clip_duration * 1000)

        elapsed = frame_end

    return expected_frames, expected_durations


def read_apng(path):
    frames = []
    durations = []
    with Image.open(path) as image:
        assert image.n_frames >= 1
        for index in range(image.n_frames):
            image.seek(index)
            frames.append(np.asarray(image.convert("RGBA")))
            durations.append(image.info["duration"])

    return frames, durations


def write_html(path, source_name, clip_name):
    source_ms = sum(FRAME_DURATIONS_MS)
    clip_ms = round((END_TIME - START_TIME) * 1000)
    document = f"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<title>imageio APNG 时间裁剪对比</title>
<style>
  :root {{
    color-scheme: dark;
    font-family: ui-sans-serif, system-ui, sans-serif;
    background: #10131a;
    color: #eef2f8;
  }}
  body {{ max-width: 1120px; margin: 40px auto; padding: 0 24px; }}
  h1 {{ margin-bottom: 8px; }}
  p {{ color: #aab4c5; }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 24px; }}
  figure {{ margin: 0; }}
  figcaption {{ margin-bottom: 10px; font-weight: 650; }}
  .checker {{
    background-color: #d9dde5;
    background-image:
      linear-gradient(45deg, #b9c0cc 25%, transparent 25%),
      linear-gradient(-45deg, #b9c0cc 25%, transparent 25%),
      linear-gradient(45deg, transparent 75%, #b9c0cc 75%),
      linear-gradient(-45deg, transparent 75%, #b9c0cc 75%);
    background-size: 24px 24px;
    background-position: 0 0, 0 12px, 12px -12px, -12px 0;
    border-radius: 14px;
    overflow: hidden;
  }}
  img {{ display: block; width: 100%; height: auto; }}
  button {{
    margin-top: 22px;
    border: 0;
    border-radius: 999px;
    padding: 11px 20px;
    background: #ff7a1a;
    color: #17100a;
    font-weight: 750;
    cursor: pointer;
  }}
</style>
<h1>按播放时间截取 APNG</h1>
<p>
  左侧是完整原动画（{source_ms} ms）；右侧是
  <code>[{START_TIME:.2f}s, {END_TIME:.2f}s]</code> 片段（{clip_ms} ms），
  起止都落在源帧显示过程中。棋盘格用于检查透明背景。
</p>
<div class="grid">
  <figure>
    <figcaption>原动画（{source_ms} ms）</figcaption>
    <div class="checker"><img class="replay" data-src="{html.escape(source_name)}"
      src="{html.escape(source_name)}" alt="原动画"></div>
  </figure>
  <figure>
    <figcaption>时间裁剪结果（{clip_ms} ms）</figcaption>
    <div class="checker"><img class="replay" data-src="{html.escape(clip_name)}"
      src="{html.escape(clip_name)}" alt="裁剪后的 APNG"></div>
  </figure>
</div>
<button id="replay">同时重播</button>
<script>
  document.querySelector("#replay").addEventListener("click", () => {{
    for (const image of document.querySelectorAll(".replay")) {{
      image.src = `${{image.dataset.src}}?replay=${{Date.now()}}`;
    }}
  }});
</script>
</html>
"""
    path.write_text(document, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).with_name("trim_animation_output"),
        help="Directory for the generated APNG files and comparison page.",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    source_path = args.output_dir / "source.apng"
    clip_path = args.output_dir / "clip.apng"
    html_path = args.output_dir / "comparison.html"

    frames = make_source_frames()
    images = [Image.fromarray(frame, mode="RGBA") for frame in frames]
    images[0].save(
        source_path,
        format="PNG",
        save_all=True,
        append_images=images[1:],
        duration=FRAME_DURATIONS_MS,
        loop=0,
    )

    iio.imtrim(
        source_path,
        clip_path,
        start_time=START_TIME,
        end_time=END_TIME,
    )

    source_frames, _ = read_apng(source_path)
    expected_frames, expected_durations = expected_clip(
        source_frames,
        FRAME_DURATIONS_MS,
        START_TIME,
        END_TIME,
    )
    clip_frames, clip_durations = read_apng(clip_path)

    assert len(clip_frames) == len(expected_frames)
    assert np.array_equal(np.stack(clip_frames), np.stack(expected_frames))
    assert math.isclose(
        sum(clip_durations),
        (END_TIME - START_TIME) * 1000,
        abs_tol=1e-6,
    )

    write_html(html_path, source_path.name, clip_path.name)

    print(f"source: {source_path} ({len(source_frames)} frames)")
    print(f"clip:   {clip_path} ({len(clip_frames)} frames)")
    print(
        "clip durations: "
        + ", ".join(f"{duration:.1f}ms" for duration in clip_durations)
    )
    print(f"clip total: {sum(clip_durations):.1f}ms")
    print(f"compare: {html_path}")


if __name__ == "__main__":
    main()
