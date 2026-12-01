from __future__ import annotations

import base64
import hashlib
import io

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from emulator.base import GBA_HEIGHT, GBA_WIDTH

# FireRed GBA screen (240x160) splits cleanly into 15x10 tiles of 16x16 native pixels.
# Verified on real FireRed ROM: the player's standing collision tile is column 7, row 5 (y=80..96).
TILE_SIZE_NATIVE = 16
GRID_COLS = GBA_WIDTH // TILE_SIZE_NATIVE  # 15
GRID_ROWS = GBA_HEIGHT // TILE_SIZE_NATIVE  # 10
PLAYER_TILE_COL = 7
PLAYER_TILE_ROW = 5


def upscale_nearest(img: Image.Image, scale: int = 2) -> Image.Image:
    """Lossless nearest-neighbor upscale keeping GBA pixel edges razor-sharp."""
    if scale <= 1:
        return img.convert("RGB")
    return img.convert("RGB").resize(
        (img.width * scale, img.height * scale),
        Image.Resampling.NEAREST,
    )


def draw_overworld_grid(img: Image.Image, scale: int = 2) -> Image.Image:
    """Overlay a lightweight semi-transparent 16x16 tile coordinate grid centered on player `(0,0)`.

    Highlights the player cell `(0,0)` and annotates adjacent directional steps `U`, `D`, `L`, `R`
    plus relative `(dx, dy)` tile coordinates to significantly improve VLM spatial pathfinding.
    """
    base = upscale_nearest(img, scale=scale).convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    tile_px = TILE_SIZE_NATIVE * max(1, scale)
    font = ImageFont.load_default()

    # Subtle cyan tile grid lines
    line_color = (0, 245, 212, 85)
    for col in range(1, GRID_COLS):
        x = col * tile_px
        draw.line([(x, 0), (x, base.height)], fill=line_color, width=1)
    for row in range(1, GRID_ROWS):
        y = row * tile_px
        draw.line([(0, y), (base.width, y)], fill=line_color, width=1)

    # Highlight player center tile (0, 0)
    cx0 = PLAYER_TILE_COL * tile_px
    cy0 = PLAYER_TILE_ROW * tile_px
    draw.rectangle(
        [cx0 + 1, cy0 + 1, cx0 + tile_px - 2, cy0 + tile_px - 2],
        fill=(255, 209, 102, 45),
        outline=(255, 209, 102, 235),
        width=max(2, scale),
    )
    draw.text((cx0 + 3, cy0 + 2), "0,0", fill=(255, 238, 150, 245), font=font)

    # Annotate immediate cardinal directions U/D/L/R
    cardinals = [
        (0, -1, "U", (56, 189, 248, 235)),
        (0, 1, "D", (56, 189, 248, 235)),
        (-1, 0, "L", (56, 189, 248, 235)),
        (1, 0, "R", (56, 189, 248, 235)),
    ]
    for dx, dy, label, color in cardinals:
        tx = (PLAYER_TILE_COL + dx) * tile_px
        ty = (PLAYER_TILE_ROW + dy) * tile_px
        draw.rectangle(
            [tx + 1, ty + 1, tx + tile_px - 2, ty + tile_px - 2],
            fill=(56, 189, 248, 36),
            outline=color,
            width=max(1, scale // 2 + 1),
        )
        draw.text((tx + tile_px // 2 - 3, ty + tile_px // 2 - 5), label, fill=(255, 255, 255, 245), font=font)

    # Sparse relative coordinates on outer axes for long-horizon landmark estimation
    for col in range(0, GRID_COLS, 2):
        dx = col - PLAYER_TILE_COL
        if abs(dx) >= 2:
            x = col * tile_px + 2
            y = PLAYER_TILE_ROW * tile_px + 2
            draw.text((x, y), f"{dx:+d},0", fill=(148, 255, 235, 195), font=font)
    for row in range(0, GRID_ROWS, 2):
        dy = row - PLAYER_TILE_ROW
        if abs(dy) >= 2:
            x = PLAYER_TILE_COL * tile_px + 2
            y = row * tile_px + 2
            draw.text((x, y), f"0,{dy:+d}", fill=(148, 255, 235, 195), font=font)

    composed = Image.alpha_composite(base, overlay).convert("RGB")
    return composed


def prepare_ai_frame(
    native_frame: Image.Image,
    scale: int = 2,
    enable_grid_overlay: bool = True,
    scene_hint: str = "overworld",
) -> Image.Image:
    """Render the upscaled frame delivered to System 1 / System 2 Vision models."""
    if enable_grid_overlay and scene_hint == "overworld":
        return draw_overworld_grid(native_frame, scale=scale)
    return upscale_nearest(native_frame, scale=scale)


def encode_png_base64(img: Image.Image) -> tuple[bytes, str]:
    """Encode PIL Image into compact lossless PNG bytes and base64 string."""
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    raw = buf.getvalue()
    return raw, base64.b64encode(raw).decode("ascii")


def compute_dhash(img: Image.Image, hash_size: int = 8) -> str:
    """Compute a fast 64-bit perceptual difference hash (dHash) for pure-vision stuck detection."""
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return f"{bits:016x}"


def compute_ui_signature(img: Image.Image) -> str:
    """Compute a fast 4x4-pixel-block UI signature sensitive to tiny GBA menu cursors (`▶`).

    Standard 8x8 dHash downsamples 240x160 to 9x8 blocks (26x20 px each), which can miss a 6x8
    menu selection arrow moving between Yes/No rows. Pooling onto a 40x60 grid of 4x4 native GBA
    pixels (half-tile Nyquist resolution) quantized into 24-level luminance buckets detects every
    cursor move cleanly while staying immune to minor 1-shade color pulses.
    """
    rgb_img = img.convert("RGB")
    if rgb_img.size != (GBA_WIDTH, GBA_HEIGHT):
        rgb_img = rgb_img.resize((GBA_WIDTH, GBA_HEIGHT), Image.Resampling.NEAREST)
    arr = np.asarray(rgb_img, dtype=np.uint16)
    lum = (arr[:, :, 0] * 77 + arr[:, :, 1] * 150 + arr[:, :, 2] * 29) >> 8
    blocks = lum.reshape(GBA_HEIGHT // 4, 4, GBA_WIDTH // 4, 4).mean(axis=(1, 3))
    quantized = (blocks // 24).astype(np.uint8)
    return hashlib.blake2b(quantized.tobytes(), digest_size=8).hexdigest()


def compute_frame_diff(frame_a: np.ndarray, frame_b: np.ndarray) -> float:
    """Normalized mean absolute pixel difference in `[0.0, 1.0]` between two RGB frames."""
    if frame_a.shape != frame_b.shape:
        return 1.0
    diff = np.abs(frame_a.astype(np.int16) - frame_b.astype(np.int16))
    return float(diff.mean() / 255.0)
