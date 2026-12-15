#!/usr/bin/env python3
"""Generate tok/s per $100 comparison chart across 10 popular local LLM GPUs/systems."""

from __future__ import annotations

import html
import os
import shutil
import subprocess
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent / "charts"

BG = "#0d1117"
PANEL = "#161b22"
BORDER = "#30363d"
TEXT = "#e6edf3"
MUTED = "#8b949e"
GRID = "#21262d"
RUBY = "#e11d48"
RUBY_BRIGHT = "#fb7185"
AMBER = "#f59e0b"
CYAN = "#38bdf8"
GREEN = "#34d399"
SLATE = "#64748b"
PURPLE = "#a78bfa"


def esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def render_svg() -> tuple[str, int, int]:
    # (label, subtitle, tok_s, price_usd, color, tag)
    rows = [
        (
            "2× AMD MI25 16 GB (GPUs only)",
            "32 GB HBM2 · ~$300 · ruby-gfx900 MTP (312 t/s edits = 104/$100)",
            159.4,
            300,
            GREEN,
            "MEASURED",
        ),
        (
            "2× AMD MI25 Full Tower*",
            "Complete Dell 5820 + 64 GB ECC + 2× MI25 (~$600 total) · 196K host-KV",
            159.4,
            600,
            RUBY_BRIGHT,
            "MEASURED",
        ),
        (
            "1× AMD MI50 32 GB",
            "32 GB HBM2 · ~$950 Dec '26 used · G0ldd1 ruby-gfx906 2.1.1 MTP code",
            216.0,
            950,
            RUBY,
            "UPSTREAM",
        ),
        (
            "1× NVIDIA RTX 3090 24 GB",
            "24 GB GDDR6X (tight fit) · ~$1,650 used · ~215 t/s tuned CUDA/MTP",
            215.0,
            1650,
            CYAN,
            "",
        ),
        (
            "1× NVIDIA RTX 4090 24 GB",
            "24 GB GDDR6X (tight fit) · ~$3,000 used · ~285 t/s tuned CUDA/MTP",
            285.0,
            3000,
            CYAN,
            "",
        ),
        (
            "1× AMD RX 7900 XTX 24 GB",
            "24 GB GDDR6 (tight fit) · ~$1,200 used · ~110 t/s ROCm/Vulkan",
            110.0,
            1200,
            AMBER,
            "",
        ),
        (
            "1× NVIDIA RTX 5090 32 GB",
            "32 GB GDDR7 · ~$5,500 street (22.5/$100 @ $2k MSRP) · ~450 t/s tuned",
            450.0,
            5500,
            CYAN,
            "",
        ),
        (
            "Mac Studio M4 Max 64 GB*",
            "64 GB unified (whole system) · ~$2,700 · ~95 t/s Metal/MLX",
            95.0,
            2700,
            PURPLE,
            "",
        ),
        (
            "1× NVIDIA RTX A6000 48 GB",
            "48 GB GDDR6 ECC · ~$4,200 used · ~145 t/s tuned CUDA/MTP",
            145.0,
            4200,
            SLATE,
            "",
        ),
        (
            "Mac Studio M3 Ultra 96 GB*",
            "96 GB unified (whole system) · ~$4,500 · ~150 t/s Metal/MLX",
            150.0,
            4500,
            PURPLE,
            "",
        ),
        (
            "AMD Strix Halo 128 GB*",
            "128 GB unified (whole system) · ~$3,500 · ~55 t/s ROCm/Vulkan",
            55.0,
            3500,
            SLATE,
            "",
        ),
    ]

    width = 1240
    row_h = 58
    top_pad = 128
    bottom_pad = 112
    height = top_pad + len(rows) * row_h + bottom_pad

    left_x = 455
    right_x = 995
    bar_max_w = right_x - left_x
    axis_max = 60.0

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'<rect width="{width}" height="{height}" fill="{BG}" rx="14"/>',
        f'<rect x="16" y="16" width="{width - 32}" height="{height - 32}" fill="{PANEL}" stroke="{BORDER}" stroke-width="1.5" rx="12"/>',
        f'<text x="46" y="62" fill="{TEXT}" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif" font-size="25" font-weight="700">Local LLM Value: Tokens / Second per $100 (Qwen4-35B-A3B Q4)</text>',
        f'<text x="46" y="90" fill="{MUTED}" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif" font-size="13.5">Comparing best-engine code/chat decode speed divided by Dec 2026 street price · *Whole-system price (CPU + RAM + GPU included)</text>',
    ]

    # Grid lines
    for tick in range(0, 61, 10):
        gx = left_x + (tick / axis_max) * bar_max_w
        lines.append(
            f'<line x1="{gx:.1f}" y1="{top_pad - 10}" x2="{gx:.1f}" y2="{height - bottom_pad + 6}" stroke="{GRID}" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{gx:.1f}" y="{height - bottom_pad + 26}" fill="{MUTED}" text-anchor="middle" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="12">{tick}</text>'
        )

    lines.append(
        f'<text x="{(left_x + right_x) / 2:.1f}" y="{height - 62}" fill="{MUTED}" text-anchor="middle" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif" font-size="13">Value Efficiency: tok/s per $100 spent (higher is better)</text>'
    )

    for idx, (label, sub, tps, price, color, tag) in enumerate(rows):
        val = tps / (price / 100.0)
        y = top_pad + idx * row_h
        bw = max(5.0, (val / axis_max) * bar_max_w)

        if idx < 2:
            lines.append(
                f'<rect x="30" y="{y + 2}" width="{width - 60}" height="{row_h - 6}" fill="rgba(52,211,153,0.06)" rx="8"/>'
            )

        lines.append(
            f'<text x="{left_x - 16}" y="{y + 22}" fill="{TEXT}" text-anchor="end" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif" font-size="14" font-weight="700">{esc(label)}</text>'
        )
        lines.append(
            f'<text x="{left_x - 16}" y="{y + 39}" fill="{MUTED}" text-anchor="end" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif" font-size="11">{esc(sub)}</text>'
        )
        lines.append(
            f'<rect x="{left_x}" y="{y + 11}" width="{bar_max_w}" height="28" fill="{BG}" rx="6"/>'
        )
        lines.append(
            f'<rect x="{left_x}" y="{y + 11}" width="{bw:.1f}" height="28" fill="{color}" rx="6"/>'
        )
        val_txt = f"{val:.1f} t/s per $100  ({tps:.0f} t/s)"
        lines.append(
            f'<text x="{left_x + bw + 10:.1f}" y="{y + 30}" fill="{TEXT}" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="12.5" font-weight="700">{esc(val_txt)}</text>'
        )

    lines.append(
        f'<text x="46" y="{height - 38}" fill="{MUTED}" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif" font-size="11.5">Notes: Dual MI25 measured live on ruby-gfx900 (ced33b5; 97 t/s no-draft = 32.3/$100, 312 t/s Claude Code edits = 104/$100). MI50 from G0ldd1/ruby-gfx906 2.1.1.</text>'
    )
    lines.append(
        f'<text x="46" y="{height - 22}" fill="{MUTED}" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif" font-size="11.5">Other GPUs/systems use published community Qwen3.5/4-35B-A3B Q4 decode ranges (best tuned engines) divided by approximate Dec 2026 used/street prices.</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines), width, height


def svg_to_png(svg_path: Path, png_path: Path, width: int, height: int) -> str:
    chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    if os.path.exists(chrome):
        html_tmp = svg_path.with_suffix(".tmp.html")
        html_tmp.write_text(
            f"<!doctype html><html><body style='margin:0;padding:0;background:{BG};overflow:hidden'>"
            f"{svg_path.read_text(encoding='utf-8')}</body></html>",
            encoding="utf-8",
        )
        try:
            subprocess.run(
                [
                    chrome,
                    "--headless=new",
                    "--disable-gpu",
                    "--hide-scrollbars",
                    "--force-device-scale-factor=2",
                    f"--window-size={width},{height}",
                    f"--screenshot={png_path}",
                    html_tmp.as_uri(),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return "chrome-2x"
        finally:
            html_tmp.unlink(missing_ok=True)
    magick = shutil.which("magick")
    if magick:
        subprocess.run([magick, "-density", "192", str(svg_path), str(png_path)], check=True)
        return "magick"
    return "svg-only"


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    svg, w, h = render_svg()
    svg_path = OUT_DIR / "tok_per_dollar.svg"
    png_path = OUT_DIR / "tok_per_dollar.png"
    svg_path.write_text(svg, encoding="utf-8")
    mode = svg_to_png(svg_path, png_path, w, h)
    print(f"Generated {png_path} ({w}x{h} @ {mode})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
