#!/usr/bin/env python3
"""Render charts/progression.png and charts/workloads.png at 2x with headless Chrome.

The Wave 9 SDK figures are read from bench/verification/sdk_verify.json. The Wave 7 and Wave 8 ones are the
same verifier's means, from that file at 53e3055^ and 53e3055. The other figures are warm-server medians.
"""
from __future__ import annotations

import html
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHARTS = ROOT / "charts"
SDK = json.loads((ROOT / "bench/verification/sdk_verify.json").read_text(encoding="utf-8"))["workloads"]
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

BG = "#0d1117"
PANEL = "#161b22"
BORDER = "#30363d"
TEXT = "#f0f6fc"
TEXT2 = "#e6edf3"
MUTED = "#8b949e"
GRID = "#21262d"
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
MONO = "ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace"


def sdk(name: str) -> float:
    return SDK[name]["decode_tps_mean"]


def esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def svg_to_png(svg_str: str, png_path: Path, width: int, height: int) -> None:
    tmp = png_path.with_suffix(".tmp.html")
    tmp.write_text(
        f"<!doctype html><html><body style='margin:0;padding:0;background:{BG};overflow:hidden'>{svg_str}</body></html>",
        encoding="utf-8",
    )
    try:
        subprocess.run(
            [
                CHROME,
                "--headless=new",
                "--disable-gpu",
                "--hide-scrollbars",
                "--force-device-scale-factor=2",
                f"--window-size={width},{height}",
                f"--screenshot={png_path}",
                tmp.as_uri(),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    finally:
        tmp.unlink(missing_ok=True)


def make_progression() -> None:
    W, H = 1440, 810
    bar_x = 400
    bar_w = 960
    axis_max = 600.0
    y0 = 152
    row_h = 70

    rows = [
        ("llama.cpp Vulkan (patched, MTP)", "Greedy code, production baseline", 78.7, "", "#64748b"),
        ("Wave 9, no draft (--mtp 0)", "Greedy code, g9-gen (100.7 in Wave 8)", 110.0, "", "#38bdf8"),
        ("Wave 7 cold greedy code", "ced33b5 · openai SDK", 172.1, "", "#9f1239"),
        ("Wave 8 cold greedy code", "ccfbee0 · openai SDK", 197.2, "", "#e11d48"),
        ("Wave 9 cold greedy code", "9f9ca01 · openai SDK", sdk("cold_code_greedy"), "", "#fb7185"),
        ("Wave 7 Claude Code Read→Write", "ced33b5 · anthropic SDK", 297.7, "", "#047857"),
        ("Wave 8 Claude Code Read→Write", "ccfbee0 · anthropic SDK", 409.4, "", "#10b981"),
        ("Wave 9 Claude Code Read→Write", "9f9ca01 · anthropic SDK · edits verified", sdk("claude_code_read_write"), "", "#6ee7b7"),
    ]

    o = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="{FONT}">',
        f'<rect width="{W}" height="{H}" fill="{BG}"/>',
        f'<rect x="18" y="18" width="{W-36}" height="{H-36}" rx="16" fill="{PANEL}" stroke="{BORDER}" stroke-width="1.5"/>',
        f'<text x="56" y="72" font-size="33" font-weight="700" fill="{TEXT}">Dual AMD MI25 (gfx900) — Qwen4-35B-A3B Decode Progression</text>',
        f'<text x="56" y="106" font-size="16" fill="{MUTED}">2× 2017 AMD Instinct MI25 (flashed WX 9100, 32 GiB HBM2, 250 W unlock) · UD-Q4_K_XL · SDK rows: client wall clock at 196K context, mean of 3 runs</text>',
    ]

    for tick in range(0, 601, 100):
        tx = bar_x + (tick / axis_max) * bar_w
        o.append(f'<line x1="{tx:.1f}" y1="{y0 - 12}" x2="{tx:.1f}" y2="{y0 + len(rows)*row_h - 14}" stroke="{GRID}" stroke-width="1"/>')
        o.append(f'<text x="{tx:.1f}" y="{y0 + len(rows)*row_h + 14}" font-size="14" font-family="{MONO}" text-anchor="middle" fill="{MUTED}">{tick}</text>')

    o.append(f'<text x="{bar_x + bar_w/2:.1f}" y="{H - 36}" font-size="15" text-anchor="middle" fill="{MUTED}">Decode Throughput (tokens / second, higher is better)</text>')

    for i, (label, sub, val, mult, color) in enumerate(rows):
        y = y0 + i * row_h
        bw = (val / axis_max) * bar_w
        o.append(f'<text x="{bar_x - 20}" y="{y + 22}" font-size="17" font-weight="700" text-anchor="end" fill="{TEXT2}">{esc(label)}</text>')
        o.append(f'<text x="{bar_x - 20}" y="{y + 44}" font-size="13.5" text-anchor="end" fill="{MUTED}">{esc(sub)}</text>')
        o.append(f'<rect x="{bar_x}" y="{y + 8}" width="{bar_w}" height="38" rx="7" fill="{BG}"/>')
        o.append(f'<rect x="{bar_x}" y="{y + 8}" width="{bw:.1f}" height="38" rx="7" fill="{color}"/>')
        o.append(f'<text x="{bar_x + bw + 14:.1f}" y="{y + 33}" font-size="17" font-weight="700" font-family="{MONO}" fill="{TEXT}">{val:.1f} tok/s{esc(mult)}</text>')

    o.append("</svg>")
    svg_to_png("\n".join(o), CHARTS / "progression.png", W, H)
    print("Wrote", CHARTS / "progression.png")


def make_workloads() -> None:
    W, H = 1440, 740
    bar_x = 340
    bar_w = 560
    axis_max = 620.0
    y0 = 152
    row_h = 64

    rows = [
        ("28K-token numbered edit", 484.8, "#f59e0b"),
        ("Multi-region edit", 476.1, "#fbbf24"),
        ("Plain file edit", 471.9, "#34d399"),
        ("Claude Code Read→Write", 468.1, "#10b981"),
        ("Cold greedy code (SDK)", sdk("cold_code_greedy"), "#fb7185"),
        ("Cold sampled code, t=1 (SDK)", sdk("cold_code_sampled"), "#38bdf8"),
        ("19.9K-token prompt (SDK)", sdk("deep_ctx_16k_decode"), "#60a5fa"),
        ("Reasoning, t=1", 166.1, "#94a3b8"),
    ]

    o = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="{FONT}">',
        f'<rect width="{W}" height="{H}" fill="{BG}"/>',
        f'<rect x="18" y="18" width="{W-36}" height="{H-36}" rx="16" fill="{PANEL}" stroke="{BORDER}" stroke-width="1.5"/>',
        f'<text x="56" y="72" font-size="33" font-weight="700" fill="{TEXT}">ruby-gfx900 (Wave 9) — Real-World Workload Profile</text>',
        f'<text x="56" y="106" font-size="16" fill="{MUTED}">Qwen4-35B-A3B UD-Q4_K_XL · Dual MI25 (32 GiB HBM2) · G9_RSPLIT=0,1 · G9_KV_HOST=1 (196K ctx, NMAX=24)</text>',
    ]

    for i, (label, val, color) in enumerate(rows):
        y = y0 + i * row_h
        bw = (val / axis_max) * bar_w
        o.append(f'<text x="{bar_x - 20}" y="{y + 29}" font-size="16.5" font-weight="700" text-anchor="end" fill="{TEXT2}">{esc(label)}</text>')
        o.append(f'<rect x="{bar_x}" y="{y + 6}" width="{bar_w}" height="34" rx="7" fill="{BG}"/>')
        o.append(f'<rect x="{bar_x}" y="{y + 6}" width="{bw:.1f}" height="34" rx="7" fill="{color}"/>')
        o.append(f'<text x="{bar_x + bw + 14:.1f}" y="{y + 29}" font-size="16.5" font-weight="700" font-family="{MONO}" fill="{TEXT}">{val:.1f} t/s</text>')

    # Right build card
    cx, cy, cw, ch = 1030, 146, 356, 526
    o.append(f'<rect x="{cx}" y="{cy}" width="{cw}" height="{ch}" rx="12" fill="{BG}" stroke="{BORDER}" stroke-width="1.5"/>')
    o.append(f'<text x="{cx + 24}" y="{cy + 40}" font-size="19" font-weight="700" fill="#fb7185">The ~$600 Dual-MI25 Build</text>')
    specs = [
        ("GPUs", "2× AMD MI25 (~$240–$300)"),
        ("VRAM", "32 GiB HBM2 (968 GB/s)"),
        ("Host", "Dell Precision 5820 (~$250)"),
        ("RAM", "64 GB ECC DDR4 (host KV)"),
        ("Prefill (pp4096)", "1,807 tok/s (g9-gen)"),
        ("Model Load", "~22 s (mmap + repack)"),
        ("Max Context", "196K ctx (NMAX=24)"),
        ("VRAM Used", "14.2 GiB / card @ 196K"),
        ("API & Gates", "58/58 API · 0/2,732 diff"),
        ("Correctness", "KLD 0.0265 dec · 0.0181 pf"),
    ]
    sy = cy + 72
    for k, v in specs:
        o.append(f'<text x="{cx + 24}" y="{sy}" font-size="12.5" font-weight="600" fill="{MUTED}">{esc(k)}</text>')
        o.append(f'<text x="{cx + 24}" y="{sy + 19}" font-size="14.5" font-weight="700" font-family="{MONO}" fill="{TEXT2}">{esc(v)}</text>')
        sy += 44

    o.append(f'<text x="56" y="{H - 36}" font-size="14" fill="{MUTED}">Fork of G0ldd1/ruby-gfx906 (MIT) · Warm-server medians at 196K context; (SDK) rows are client wall clock</text>')
    o.append("</svg>")
    svg_to_png("\n".join(o), CHARTS / "workloads.png", W, H)
    print("Wrote", CHARTS / "workloads.png")


if __name__ == "__main__":
    make_progression()
    make_workloads()
