#!/usr/bin/env python3
"""dgraph_args.py BINARY: 'kernel size size ..' for every gfx900 kernel of a binary, for tools/dgraph_check.cpp."""
import re, subprocess, sys, tempfile, os
L = os.environ.get("ROCM_LLVM", "/opt/rocm/llvm/bin")
d = open(sys.argv[1], "rb").read()
seen = set()
MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"
p = d.find(MAGIC)
while p >= 0:   # one bundle a translation unit: count, then (offset, size, id length, id) an entry
    n = int.from_bytes(d[p + 24:p + 32], "little")
    q = p + 32
    for _ in range(n if n < 64 else 0):
        off, size, ln = (int.from_bytes(d[q + 8 * i:q + 8 * i + 8], "little") for i in range(3))
        tid = d[q + 24:q + 24 + ln].decode("latin-1"); q += 24 + ln
        if "gfx900" not in tid or not size: continue
        with tempfile.NamedTemporaryFile() as t:
            t.write(d[p + off:p + off + size]); t.flush()
            notes = subprocess.run([L + "/llvm-readelf", "--notes", t.name], capture_output=True, text=True).stdout
        for k in re.split(r"\n  - \.a", notes)[1:]:
            name = re.search(r"\n    \.name:\s+(\S+)", k).group(1).strip("'\"")
            args = k.split("\n    .")[0]
            sz = [int(re.search(r"\.size:\s+(\d+)", a).group(1)) for a in re.split(r"\n      - ", args)[1:] if "hidden" not in a]
            if name not in seen: seen.add(name); print(name, *sz)
    p = d.find(MAGIC, p + 24)
