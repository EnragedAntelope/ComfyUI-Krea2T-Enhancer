"""Uniform RGB virtual canvas for Qwen3-VL visual conditioning."""

import math

import torch
from PIL import Image, ImageDraw, ImageFont


def _font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size=size)
    except OSError:
        return ImageFont.load_default()


def _wrap(draw, text, font, max_width):
    lines = []
    for source in text.splitlines() or [""]:
        if not source.strip():
            lines.append("")
            continue
        line = ""
        for word in source.split():
            candidate = f"{line} {word}" if line else word
            if line and draw.textlength(candidate, font=font) > max_width:
                lines.append(line)
                line = word
            else:
                line = candidate
            while draw.textlength(line, font=font) > max_width:
                lo, hi = 1, len(line)
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if draw.textlength(line[:mid], font=font) <= max_width:
                        lo = mid
                    else:
                        hi = mid - 1
                if lo == 0:
                    raise ValueError("Virtual image width is too narrow for automatic sizing")
                lines.append(line[:lo])
                line = line[lo:]
        if line:
            lines.append(line)
    return lines


def _resolve_dimensions(prompt, width, height):
    # Keep the existing prompt-based automatic dimensions, without drawing text.
    if width == 0:
        measure = ImageDraw.Draw(Image.new("RGB", (64, 64)))
        widest = max((measure.textlength(line, font=_font(24))
                      for line in prompt.splitlines()), default=0)
        width = max(64, min(2048, math.ceil((widest + 48) / 32) * 32))
    if height == 0:
        padding = min(24, max(2, width // 8))
        measure = ImageDraw.Draw(Image.new("RGB", (64, 64)))
        lines = _wrap(measure, prompt, _font(24), max(1, width - 2 * padding))
        needed = len(lines) * 32 + 2 * padding
        height = max(128, math.ceil(needed / 32) * 32)
        if height > 2048:
            raise ValueError("Prompt too long for automatically sized virtual image")
    return width, height


def ghost_reference(prompt, *, width=0, height=0, color=0x808080, with_mask=False):
    """Create a uniform RGB canvas at exact explicit dimensions (0 = automatic)."""
    if not isinstance(prompt, str):
        raise TypeError("prompt must be a string")
    prompt = prompt.strip()
    if not prompt:
        raise ValueError("Text-only ghost conditioning requires a non-empty prompt.")
    for name, value in (("width", width), ("height", height)):
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 4096:
            raise ValueError(f"{name} must be an integer from 0 to 4096")

    if isinstance(color, bool) or not isinstance(color, int) or not 0 <= color <= 0xFFFFFF:
        raise ValueError("color must be a 24-bit RGB integer (0x000000..0xFFFFFF)")

    width, height = _resolve_dimensions(prompt, width, height)
    rgb = torch.tensor(
        [(color >> 16 & 0xFF) / 255.0, (color >> 8 & 0xFF) / 255.0, (color & 0xFF) / 255.0],
        dtype=torch.float32,
    )
    image = rgb.view(1, 1, 1, 3).expand(1, height, width, 3).contiguous()
    if not with_mask:
        return image

    # Keep selected/context controls distinct using fixed nonsemantic patch groups.
    mask_rng = torch.Generator(device="cpu").manual_seed(1)
    cells = torch.rand((math.ceil(height / 32), math.ceil(width / 32)), generator=mask_rng)
    mask = (cells >= 0.5).to(dtype=torch.float32)
    mask = mask.repeat_interleave(32, dim=0).repeat_interleave(32, dim=1)
    return image, mask[:height, :width].unsqueeze(0).contiguous()
