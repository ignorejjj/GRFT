"""Render the original README visuals from a deterministic local canvas source.

Optional dependencies: pip install pillow playwright
Install a browser with: playwright install chromium
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright


def encode_gif(frames: list[Image.Image], output: Path, fps: int) -> None:
    """Use one palette across the sequence to avoid frame-to-frame color flicker."""
    samples = frames[:: max(1, len(frames) // 10)]
    montage = Image.new("RGB", (frames[0].width, frames[0].height * len(samples)))
    for index, frame in enumerate(samples):
        montage.paste(frame, (0, index * frame.height))
    palette = montage.quantize(colors=192)
    quantized = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    quantized[0].save(
        output,
        save_all=True,
        append_images=quantized[1:],
        duration=round(1000 / fps),
        loop=0,
        optimize=True,
        disposal=1,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", type=Path, help="Optional existing Chromium executable")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--kind", choices=("all", "cover", "method", "results"), default="all")
    args = parser.parse_args()
    if not 1 <= args.fps <= 30:
        parser.error("fps must be between 1 and 30")
    root = Path(__file__).resolve().parent.parent
    output = root / "assets/readme"
    output.mkdir(parents=True, exist_ok=True)
    data = json.loads((root / "docs/results.json").read_text())
    with sync_playwright() as runtime:
        browser = runtime.chromium.launch(
            executable_path=str(args.browser) if args.browser else None
        )
        page = browser.new_page(viewport={"width": 1600, "height": 900})
        page.goto((root / "docs/media/repository-visuals.html").as_uri())
        page.evaluate("window.__recording = true")
        page.evaluate("document.fonts.ready")
        for kind, duration, name in [
            ("cover", 10, "cover"),
            ("method", 20, "trajectory-evolution"),
        ]:
            if args.kind not in ("all", kind):
                continue
            frames = []
            for index in range(duration * args.fps):
                page.evaluate("([kind,t])=>window.draw(kind,t)", [kind, index / args.fps])
                frame = Image.open(io.BytesIO(page.locator("canvas").screenshot())).convert("RGB")
                if index == round((7.1 if kind == "cover" else 17.5) * args.fps):
                    frame.save(output / f"{name}.png")
                frames.append(
                    frame.resize((1200, round(frame.height * 0.75)), Image.Resampling.LANCZOS)
                )
            encode_gif(frames, output / f"{name}.gif", args.fps)
            print(f"Rendered {name}: {len(frames)} frames", flush=True)
        if args.kind in ("all", "results"):
            page.evaluate("data=>window.draw('results',0,data)", data)
            page.locator("canvas").screenshot(path=str(output / "results.png"))
        browser.close()


if __name__ == "__main__":
    main()
