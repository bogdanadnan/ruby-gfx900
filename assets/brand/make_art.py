#!/usr/bin/env python3
"""Ruby repo art from the logo SVGs in this folder. No dependencies.

Writes, next to this script:
  banner-dark.svg, banner-light.svg     README header (1280 x 320)
  social-preview.svg                    GitHub social card (1280 x 640); rasterise with
                                        rsvg-convert -o social-preview.png social-preview.svg
and docs/architecture-dark.svg / -light.svg (repo root relative: ../../docs).
"""
import math
import os
import random
import re

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.normpath(os.path.join(HERE, "..", "..", "docs"))
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
RUBY = ["#7E0C22", "#9B111E", "#B8122F", "#D4143F", "#E8336A"]

THEMES = {
    "dark": dict(bg="#14161A", card="#1C1F24", line="#2A2E35", trace="#262A31", ink="#F0EFEC", ink2="#B9B8B0",
                 muted="#8A8984", accent="#E8336A", logo="ruby-logo-dark.svg"),
    "light": dict(bg="#F6F6F4", card="#FFFFFF", line="#D9D8D2", trace="#E7E6E1", ink="#14161A", ink2="#4A4945",
                  muted="#76746E", accent="#C8102E", logo="ruby-logo-light.svg"),
}


def inner(name):
    """(viewBox, inner markup) of one of the logo files."""
    s = open(os.path.join(HERE, name), encoding="utf-8").read()
    vb = re.search(r'viewBox="([^"]+)"', s).group(1)
    body = re.sub(r"^.*?<svg[^>]*>", "", s, count=1, flags=re.S)
    body = re.sub(r"</svg>\s*$", "", body)
    body = re.sub(r"<title>.*?</title>", "", body, flags=re.S)
    return vb, body


def place(name, x, y, w):
    vb, body = inner(name)
    _, _, vw, vh = (float(v) for v in vb.split())
    return f'<svg x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{w * vh / vw:.1f}" viewBox="{vb}">{body}</svg>', w * vh / vw


def traces(W, H, color, seed, n=26, keep_out=None):
    """Faint PCB traces with 45-degree bends and square pads, kept out of a central box."""
    rnd = random.Random(seed)
    out = []
    for _ in range(n):
        side = rnd.choice("lrtb")
        if side in "lr":
            x, y = (0 if side == "l" else W), rnd.randrange(20, H - 20, 10)
            dx = 1 if side == "l" else -1
            l1, d = rnd.randrange(60, 260, 10), rnd.choice((-1, 1)) * rnd.randrange(20, 70, 10)
            l2 = rnd.randrange(40, 180, 10)
            pts = [(x, y), (x + dx * l1, y), (x + dx * (l1 + abs(d)), y + d), (x + dx * (l1 + abs(d) + l2), y + d)]
        else:
            x, y = rnd.randrange(20, W - 20, 10), (0 if side == "t" else H)
            dy = 1 if side == "t" else -1
            l1, d = rnd.randrange(30, 120, 10), rnd.choice((-1, 1)) * rnd.randrange(20, 60, 10)
            l2 = rnd.randrange(20, 80, 10)
            pts = [(x, y), (x, y + dy * l1), (x + d, y + dy * (l1 + abs(d))), (x + d, y + dy * (l1 + abs(d) + l2))]
        ex, ey = pts[-1]
        if keep_out and keep_out[0] < ex < keep_out[2] and keep_out[1] < ey < keep_out[3]:
            continue
        out.append(f'<polyline points="{" ".join(f"{a},{b}" for a, b in pts)}" fill="none" stroke="{color}" '
                   f'stroke-width="2" stroke-linejoin="miter"/>'
                   f'<rect x="{ex - 4}" y="{ey - 4}" width="8" height="8" fill="{color}"/>')
    return "".join(out)


def svg(W, H, body, title):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
            f'font-family="{FONT}"><title>{title}</title>{body}</svg>\n')


def banner(t):
    W, H = 1280, 340
    lw = 430
    lx, ly = (W - lw - 134) / 2, 42
    logo, lh = place(t["logo"], lx, ly, lw)
    # Crisp gfx900 pill right next to the ruby wordmark
    px, py = lx + lw + 14, ly + lh * 0.42
    pill = (
        f'<rect x="{px:.1f}" y="{py:.1f}" width="120" height="44" rx="10" '
        f'fill="{t["accent"]}" fill-opacity="0.16" stroke="{t["accent"]}" stroke-width="2"/>'
        f'<text x="{px + 60:.1f}" y="{py + 29:.1f}" font-size="22" font-weight="700" '
        f'text-anchor="middle" fill="{t["accent"]}" letter-spacing="0.5">gfx900</text>'
    )
    chips = [
        "179–230 tok/s Cold Code",
        "453–485 tok/s Claude Code Edits",
        "~1,850 tok/s Prefill",
        "196K Ctx · 2× MI25 (32 GiB HBM2)",
    ]
    cw = [28 + 9.0 * len(c) for c in chips]
    gap = 12
    cx = (W - sum(cw) - gap * (len(chips) - 1)) / 2
    cy = ly + lh + 64
    ch = []
    for c, w in zip(chips, cw):
        ch.append(
            f'<rect x="{cx:.1f}" y="{cy:.1f}" width="{w:.1f}" height="34" rx="17" '
            f'fill="{t["card"]}" stroke="{t["line"]}" stroke-width="1.5"/>'
            f'<text x="{cx + w / 2:.1f}" y="{cy + 22:.1f}" font-size="14.5" font-weight="500" '
            f'text-anchor="middle" fill="{t["ink2"]}">{c}</text>'
        )
        cx += w + gap
    b = [
        f'<rect width="{W}" height="{H}" rx="16" fill="{t["bg"]}"/>',
        traces(W, H, t["trace"], 7, keep_out=(lx - 60, 16, lx + lw + 180, H - 16)),
        logo,
        pill,
        f'<text x="{W / 2}" y="{ly + lh + 38:.1f}" font-size="22" font-weight="500" '
        f'text-anchor="middle" fill="{t["ink"]}">'
        f'Fast HIP LLM Inference for AMD Vega 10 (Instinct MI25 · WX 9100 · Vega 56/64)</text>',
        "".join(ch),
    ]
    return svg(W, H, "".join(b), "ruby-gfx900: Fast HIP LLM inference for AMD Vega 10 (MI25 / gfx900)")


def social():
    t = THEMES["dark"]
    W, H = 1280, 640
    lw = 540
    lx = (W - lw - 156) / 2
    ly = 132
    logo, lh = place(t["logo"], lx, ly, lw)
    px, py = lx + lw + 18, ly + lh * 0.42
    pill = (
        f'<rect x="{px:.1f}" y="{py:.1f}" width="142" height="54" rx="12" '
        f'fill="{t["accent"]}" fill-opacity="0.18" stroke="{t["accent"]}" stroke-width="2.5"/>'
        f'<text x="{px + 71:.1f}" y="{py + 36:.1f}" font-size="27" font-weight="700" '
        f'text-anchor="middle" fill="{t["accent"]}" letter-spacing="0.5">gfx900</text>'
    )
    chips = [
        "179–230 tok/s Cold Code",
        "453–485 tok/s Claude Code Edits",
        "~1,850 tok/s Prefill (pp2048)",
        "2× $120 MI25 · 32 GiB HBM2",
    ]
    cw = [30 + 9.6 * len(c) for c in chips]
    gap = 14
    cx = (W - sum(cw) - gap * (len(chips) - 1)) / 2
    cy = ly + lh + 114
    ch = []
    for c, w in zip(chips, cw):
        ch.append(
            f'<rect x="{cx:.1f}" y="{cy:.1f}" width="{w:.1f}" height="42" rx="21" '
            f'fill="{t["card"]}" stroke="{t["line"]}" stroke-width="1.5"/>'
            f'<text x="{cx + w / 2:.1f}" y="{cy + 27:.1f}" font-size="16.5" font-weight="500" '
            f'text-anchor="middle" fill="{t["ink2"]}">{c}</text>'
        )
        cx += w + gap
    b = [
        f'<rect width="{W}" height="{H}" fill="{t["bg"]}"/>',
        traces(W, H, t["trace"], 11, n=40, keep_out=(lx - 80, 95, lx + lw + 220, cy + 65)),
        logo,
        pill,
        f'<text x="{W / 2}" y="{ly + lh + 64:.1f}" font-size="30" font-weight="600" '
        f'text-anchor="middle" fill="{t["ink"]}">'
        f'Fast HIP LLM Inference for AMD Vega 10 (Instinct MI25)</text>',
        "".join(ch),
    ]
    return svg(W, H, "".join(b), "ruby-gfx900: Fast HIP LLM inference for AMD Vega 10 (MI25 / gfx900)")


def arrow(x1, y1, x2, y2, c):
    a = math.atan2(y2 - y1, x2 - x1)
    p = [(x2, y2), (x2 - 9 * math.cos(a - 0.45), y2 - 9 * math.sin(a - 0.45)),
         (x2 - 9 * math.cos(a + 0.45), y2 - 9 * math.sin(a + 0.45))]
    return (f'<line x1="{x1}" y1="{y1}" x2="{x2 - 6 * math.cos(a):.1f}" y2="{y2 - 6 * math.sin(a):.1f}" '
            f'stroke="{c}" stroke-width="2"/><polygon points="{" ".join(f"{u:.1f},{v:.1f}" for u, v in p)}" fill="{c}"/>')


def box(x, y, w, h, title, lines, t, accent=False):
    o = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{t["card"]}" '
         f'stroke="{t["accent"] if accent else t["line"]}" stroke-width="{2 if accent else 1.5}"/>',
         f'<text x="{x + 16}" y="{y + 28}" font-size="15" font-weight="600" fill="{t["ink"]}">{title}</text>']
    for i, ln in enumerate(lines):
        o.append(f'<text x="{x + 16}" y="{y + 52 + 19 * i}" font-size="13" fill="{t["ink2"]}">{ln}</text>')
    return "".join(o)


def architecture(t):
    W, H = 1200, 640
    a = t["muted"]
    o = [f'<rect width="{W}" height="{H}" rx="12" fill="{t["bg"]}"/>',
         f'<text x="32" y="44" font-size="20" font-weight="600" fill="{t["ink"]}">How ruby-gfx900 runs a model</text>',
         f'<text x="32" y="68" font-size="14" fill="{t["muted"]}">Qwen4-35B-A3B on dual AMD MI25 (32 GiB HBM2, G9_RSPLIT=0,1, G9_KV_HOST=1 up to 196K+ ctx)</text>']
    # band labels
    for y, lab in ((96, "LOAD"), (268, "RUN ON DUAL VEGA 10 GPUs (gfx900)"), (500, "SERVE")):
        o.append(f'<text x="32" y="{y}" font-size="12" font-weight="600" letter-spacing="1.5" fill="{t["accent"]}">{lab}</text>')
    # load row
    o.append(box(32, 108, 250, 110, "GGUF file", ["Any llama.cpp quant", "(UD-Q4_K_XL, IQ, K-quants,", "f16 / bf16 / f32)"], t))
    o.append(box(342, 108, 400, 110, "Loader + lossless repacker",
                 ["Weights repacked to GPU-friendly layouts", "(v4, ROW, R4), bit-exact with GGUF (~22 s);",
                  "host mmap n-gram table + pinned host KV"], t))
    o.append(box(802, 108, 366, 110, "Dual-GPU row-split", ["Cuts heads &amp; routed experts across 2 cards", "Column-owned residual + halved exchanges;", "14.2 GiB/card @ 196K ctx (NMAX=24)"], t))
    o.append(arrow(282, 163, 342, 163, a) + arrow(742, 163, 802, 163, a))
    # run row
    o.append(box(32, 280, 360, 150, "Decode (gfx900 Wave 9)", ["Dual-card hipGraphs (G9_Q4_GRAPH) + 64-CU FFN", "BF16 router + 64-CU k_hcx + register QSA top-K",
                                               "Batched host-KV dense attn + identity slots", "110 tok/s no-draft · 179–230 tok/s cold MTP"], t, accent=True))
    o.append(box(420, 280, 360, 150, "Prefill (pp4096 1,807 tok/s)", ["FP16 rocBLAS GEMMs + fp32-folded k_gemm_hk", "FP16 bus sums + token-parallel HC &amp; shared",
                                                "Packed 16-bit MoE GEMM (mmqk_pk.inc)", "pp4096 in ~2.27 s (+55% in a same-day A/B)"], t, accent=True))
    o.append(box(808, 280, 360, 150, "MTP + Lookup (NMAX=24)", ["Joint-prob MTP stopping (depth 6) + LRU ckpt",
                                                                  "Anchored lookup past breaks + grep/diff strip", "1–24 col single-read Q8_0/BF16 matvecs",
                                                                  "Lossless: 0/2,732 --check-n (453–485 t/s)"], t, accent=True))
    o.append(arrow(585, 218, 585, 280, a))
    # serve row
    o.append(box(32, 512, 520, 96, "Text &amp; vision side (vendored llama.cpp, CPU)", ["Tokenizer, chat templates, sampler settings, mmproj vision", "Line-number-stripped prompt shadow built on HTTP thread (~1.1 ms)"], t))
    o.append(box(600, 512, 568, 96, "g9-server: OpenAI + Anthropic HTTP",
                 ["/v1/chat/completions &amp; /v1/messages (drop-in Claude Code)", "Tool calls, thinking, lock-free /slots, prefix checkpoints"], t))
    o.append(arrow(884, 430, 884, 512, a) + arrow(552, 560, 600, 560, a))
    return svg(W, H, "".join(o), "ruby-gfx900 architecture")


def write(path, s):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(s)


if __name__ == "__main__":
    for name, t in THEMES.items():
        write(os.path.join(HERE, f"banner-{name}.svg"), banner(t))
        write(os.path.join(DOCS, f"architecture-{name}.svg"), architecture(t))
    write(os.path.join(HERE, "social-preview.svg"), social())
    print("ok")
