"""Model-Agnostic Frame Adapter: turns temporal frames into a 2x2 Keyframe Strip."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from open_skydive.models import FrameRecord


def build_keyframe_strip(
    frames: list[FrameRecord],
    output_path: Path,
    tile_width: int = 640,
    max_tiles: int = 4,
) -> Path | None:
    """Stitch up to 4 timestamped keyframes into a single 2x2 image.

    Allows BOTH video-capable models (Gemini) AND image-only models (Claude/GPT/local VLM)
    to perceive temporal motion and UI transitions from a single static image.
    """
    if not frames:
        return None

    selected = frames[-max_tiles:]
    pil_tiles: list[tuple[FrameRecord, Image.Image]] = []
    tile_h = 0

    for rec in selected:
        img = Image.fromarray(rec.image_rgb, mode="RGB")
        w, h = img.size
        scale = tile_width / max(1, w)
        new_h = max(1, int(h * scale))
        resized = img.resize((tile_width, new_h), Image.Resampling.BILINEAR)
        tile_h = max(tile_h, new_h)
        pil_tiles.append((rec, resized))

    cols = 1 if len(pil_tiles) == 1 else 2
    rows = 1 if len(pil_tiles) <= 2 else 2
    canvas = Image.new("RGB", (cols * tile_width, rows * tile_h), color=(18, 18, 22))
    draw = ImageDraw.Draw(canvas)

    t0 = selected[0].timestamp
    for idx, (rec, tile) in enumerate(pil_tiles):
        r, c = divmod(idx, cols)
        ox, oy = c * tile_width, r * tile_h
        canvas.paste(tile, (ox, oy))
        dt = rec.timestamp - t0
        label = f"#{rec.seq} +{dt:.2f}s (diff {rec.change_ratio:.1%})"
        draw.rectangle([ox + 4, oy + 4, ox + 250, oy + 24], fill=(0, 0, 0))
        draw.text((ox + 8, oy + 7), label, fill=(255, 235, 120))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="JPEG", quality=82, optimize=True)
    return output_path
