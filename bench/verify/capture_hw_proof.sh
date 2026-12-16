#!/usr/bin/env bash
# Capture reproducible hardware, kernel, ROCm, ReBAR, AVFS, and server state proof
# for ruby-gfx900 verification runs.
set -euo pipefail

echo "=== TIMESTAMP (UTC) ==="
date -u +"%Y-%m-%dT%H:%M:%SZ"

echo ""
echo "=== KERNEL & HOST ==="
uname -a
lscpu | grep -E "Model name:|Socket\(s\):|Core\(s\) per socket:|CPU\(s\):" || true
free -h

echo ""
echo "=== PCI DEVICES (AMD Vega 10 / gfx900) ==="
lspci -nn | grep -i -E "vga|display|vega|amd.*ati" || true

echo ""
echo "=== 16 GiB ReBAR CHECK (mem_info_vis_vram_total / mem_info_vram_total) ==="
for card in /sys/class/drm/card*/device; do
  [ -f "$card/mem_info_vis_vram_total" ] || continue
  pci="$(basename "$(readlink -f "$card")")"
  vis="$(cat "$card/mem_info_vis_vram_total")"
  tot="$(cat "$card/mem_info_vram_total")"
  echo "$pci: visible_vram=${vis} bytes / total_vram=${tot} bytes"
done

echo ""
echo "=== AVFS KEEP KERNEL MODULE ==="
if [ -f /sys/module/vega10_avfs_keep/parameters/flips ]; then
  echo "vega10_avfs_keep flips=$(cat /sys/module/vega10_avfs_keep/parameters/flips)"
else
  echo "vega10_avfs_keep: not loaded"
fi

echo ""
echo "=== ROCm AGENT INFO (rocminfo inside container) ==="
if command -v docker >/dev/null 2>&1 && docker ps --format '{{.Names}}' | grep -qx ruby-gfx900; then
  docker exec ruby-gfx900 rocminfo 2>/dev/null | grep -E "Agent [0-9]+|Name:|Marketing Name:|Vendor Name:|Compute Unit:|Size:.*KB|Pool 1|Device Type:" | head -n 45 || true
elif command -v rocminfo >/dev/null 2>&1; then
  rocminfo 2>/dev/null | grep -E "Agent [0-9]+|Name:|Marketing Name:|Vendor Name:|Compute Unit:|Device Type:" | head -n 45 || true
fi

echo ""
echo "=== LIVE GPU SENSORS & POWER CAP ==="
sensors 2>/dev/null | awk '/^amdgpu-pci-/{p=1} p{print} /^$/{p=0}' || true

echo ""
echo "=== RUBY-GFX900 GIT COMMIT & SERVER ==="
if [ -d "$HOME/src/ruby-gfx900/.git" ]; then
  git -C "$HOME/src/ruby-gfx900" log -n 1 --format="commit %H (%ad) %s" --date=iso
fi
ps -eo pid,cmd | grep '[g]9-server' | grep -v tailscaled || true
echo ""
echo "=== LIVE /v1/models & /slots ==="
curl -s http://127.0.0.1:10006/v1/models || true
echo ""
curl -s http://127.0.0.1:10006/slots || true
echo ""
