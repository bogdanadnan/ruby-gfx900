#!/usr/bin/env python3
"""metrics_slots.py PORT [TEXTFILE]: /metrics while two slots read (tests/soak.py runs it first, and scrapes /metrics
strictly during its load). A long prompt is sent, a short one while it is read (the overlap reader beside it on Qwen4, a
read nested in the long one's elsewhere); /metrics is read every 20 ms until both are answered. Checks: every scrape is
valid Prometheus text (parse() below, strict: bare names on HELP / TYPE, one of each a family, a family's samples
together, no series twice); with the ruby_prefill_* gauges, two slots read at once in some scrape (an engine that reports
its chunks), and the long read stays on its slot from its first scrape until its end (the short one's end does not reset
it; it may leave at most 0.5 s or 30 % of its time before its answer), its tokens read never going back. Last line: PASS|FAIL detail. No model needed for parse(): python3 -I metrics_slots.py --self-test."""
import json, re, sys, threading, time, urllib.request

NAME = re.compile(r"[a-zA-Z_:][a-zA-Z0-9_:]*$")
LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\\n]|\\.)*)"(,|$)')
TYPES = ("counter", "gauge", "histogram", "summary", "untyped")


def parse(text):
    """{series: value} of Prometheus text format 0.0.4, strictly; raises ValueError on the first problem"""
    typed, helped, closed, out, cur = set(), set(), set(), {}, None
    if text and not text.endswith("\n"): raise ValueError("no newline at the end")
    for n, l in enumerate(text.split("\n")[:-1], 1):
        at = "line %d: " % n
        if not l.strip(): continue
        if l.startswith("#"):
            m = re.match(r"# (HELP|TYPE) (\S+)(?: (.*))?$", l)
            if not m: continue   # a comment
            k, name, rest = m.group(1), m.group(2), m.group(3) or ""
            if not NAME.match(name): raise ValueError(at + "%s takes a bare metric name, not %r" % (k, name))
            if k == "TYPE":
                if rest not in TYPES: raise ValueError(at + "bad type %r" % rest)
                if name in typed: raise ValueError(at + "a second TYPE for " + name)
                if any(s == name or s.startswith(name + "{") for s in out): raise ValueError(at + "TYPE for %s after its samples" % name)
                typed.add(name)
            elif name in helped: raise ValueError(at + "a second HELP for " + name)
            else: helped.add(name)
        else:
            m = re.match(r"([^\s{]+)(\{[^}]*\})? (\S+)( -?\d+)?$", l)
            if not m: raise ValueError(at + "not a sample: %r" % l[:80])
            name, labels, v = m.group(1), m.group(2) or "", m.group(3)
            if not NAME.match(name): raise ValueError(at + "bad metric name %r" % name)
            if labels:
                body, seen = labels[1:-1], set()
                pos = 0
                while pos < len(body):
                    lm = LABEL.match(body, pos)
                    if not lm: raise ValueError(at + "bad labels %s" % labels)
                    if lm.group(1) in seen: raise ValueError(at + "label %s twice" % lm.group(1))
                    seen.add(lm.group(1)); pos = lm.end()
            try: val = float(v)
            except ValueError: raise ValueError(at + "bad value %r" % v)
            key = name + labels
            if key in out: raise ValueError(at + "series twice: " + key)
            out[key] = val
        if name != cur:
            if cur: closed.add(cur)
            if name in closed: raise ValueError(at + "%s again after another family" % name)
            cur = name
    return out


def get(port, path, body=None, timeout=600):
    req = urllib.request.Request("http://127.0.0.1:%s%s" % (port, path), json.dumps(body).encode() if body else None,
                                 {"Content-Type": "application/json"} if body else {})
    return urllib.request.urlopen(req, timeout=timeout).read()


def run(port, text):
    """(problems, summary): the two-reads check"""
    m = parse(get(port, "/metrics").decode())
    if "ruby_prefill_tokens_total" not in m: return [], "no ruby_prefill_* gauges: format only"
    slots, ctx = int(m.get("ruby_slots", 1)), int(m.get("ruby_ctx_tokens", 4096))
    if slots < 2: return [], "one slot: format only"
    text = text or "The quick brown fox jumps over the lazy dog. "
    nonce = "%d" % (time.time() * 1000)
    long_t = ("[%s] " % nonce + text * (int(min(40000, ctx * 2.5)) // len(text) + 1))[:int(min(40000, ctx * 2.5))]
    short_t = "<%s> " % nonce + text[len(text) // 3:][:800]   # about 200 tokens: under what the reader has left / 16
    done, err, scrapes, probs = {}, {}, [], []

    def ask(name, prompt):
        try: get(port, "/v1/chat/completions", {"messages": [{"role": "user", "content": prompt + "\nSum this up in one line."}], "max_tokens": 8, "temperature": 0})
        except Exception as e: err[name] = repr(e)
        done[name] = time.time()

    def scrape():
        while len(done) < 2:
            t = time.time()
            try: scrapes.append((t, parse(get(port, "/metrics", timeout=30).decode())))
            except ValueError as e: probs.append("invalid /metrics: %s" % e); return
            except Exception as e: probs.append("/metrics failed: %r" % e); return
            time.sleep(max(0, 0.02 - (time.time() - t)))

    sc = threading.Thread(target=scrape); sc.start()
    tl = threading.Thread(target=ask, args=("long", long_t)); tl.start()
    time.sleep(0.6)
    ts = threading.Thread(target=ask, args=("short", short_t)); ts.start()
    for t in (tl, ts, sc): t.join()
    probs += ["%s request failed: %s" % kv for kv in err.items()]
    reading = lambda s: {i for i in range(slots) if s.get('ruby_prefill_tokens_total{slot="%d"}' % i, 0) > 0}
    both = sum(1 for _, s in scrapes if len(reading(s)) >= 2)
    marks = any(s.get('ruby_prefill_tokens_done{slot="%d"}' % i, 0) > 0 for _, s in scrapes for i in range(slots))
    # the long read: the slot whose tokens to read is the largest seen
    big = max(((s.get('ruby_prefill_tokens_total{slot="%d"}' % i, 0), i) for _, s in scrapes for i in range(slots)), default=(0, -1))
    L = big[1]
    seen = [(t, s) for t, s in scrapes if s.get('ruby_prefill_tokens_total{slot="%d"}' % L, 0) == big[0] and big[0] > 0]
    if L < 0 or not seen: probs.append("no scrape saw the long read")
    else:
        t0, t1 = seen[0][0], seen[-1][0]
        span = [s for t, s in scrapes if t0 <= t <= t1]
        gaps = sum(1 for s in span if s.get('ruby_prefill_tokens_total{slot="%d"}' % L, 0) == 0)
        dn = [s.get('ruby_prefill_tokens_done{slot="%d"}' % L, 0) for s in span]
        if gaps: probs.append("the long read (slot %d) showed idle in %d of %d scrapes while it was read" % (L, gaps, len(span)))
        te = done.get("long", t1)   # answered: its read ended a little before (8 tokens written)
        if te - t1 > max(0.5, 0.3 * (te - t0)):
            probs.append("the long read (slot %d) left the gauges %.1f s before its answer (shown %.1f s): reset by another read" % (L, te - t1, t1 - t0))
        if any(b < a for a, b in zip(dn, dn[1:])): probs.append("the long read's tokens read went back")
    if marks and not both: probs.append("no scrape saw two slots reading at once")
    last = scrapes[-1][1] if scrapes else {}
    summ = "%d scrapes valid, %d with 2+ slots reading, long read %d tokens on slot %d%s" % (
        len(scrapes), both, big[0], L, "" if marks else " (the engine reports no chunks: no overlap required)")
    return probs, summ


class Strict(threading.Thread):
    """scrapes /metrics every `every` s until stop(); problems in .probs, count in .n"""
    def __init__(self, port, every=0.2):
        super().__init__(daemon=True); self.port, self.every, self.n, self.probs, self.ev = port, every, 0, [], threading.Event()
    def run(self):
        while not self.ev.is_set():
            try: parse(get(self.port, "/metrics", timeout=30).decode()); self.n += 1
            except ValueError as e: self.probs.append("invalid /metrics: %s" % e); return
            except Exception as e: self.probs.append("/metrics failed: %r" % e); return
            self.ev.wait(self.every)
    def stop(self): self.ev.set(); self.join(60)


def self_test():
    good = '# HELP a x\n# TYPE a gauge\na 1\na{slot="0"} 2\n# TYPE b counter\nb_total 3\n'
    bad = {"label on TYPE": '# HELP a{slot="0"} x\n# TYPE a{slot="0"} gauge\na{slot="0"} 1\n',
           "second TYPE": '# TYPE a gauge\na 1\n# TYPE a gauge\na{slot="0"} 1\n',
           "split family": '# TYPE a gauge\na 1\n# TYPE b gauge\nb 1\na{s="1"} 2\n',
           "series twice": 'a 1\na 2\n', "bad value": 'a x\n', "bad label": 'a{0s="1"} 1\n', "no newline": 'a 1'}
    ok = True
    try: parse(good)
    except ValueError as e: print("FAIL good text refused:", e); ok = False
    for k, t in bad.items():
        try: parse(t); print("FAIL accepted:", k); ok = False
        except ValueError: pass
    print("PASS parse: 1 good, %d bad refused" % len(bad) if ok else "FAIL parse self-test")
    return ok


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]: sys.exit(0 if self_test() else 1)
    p, s = run(sys.argv[1], open(sys.argv[2], errors="replace").read() if len(sys.argv) > 2 else "")
    print(("FAIL " + "; ".join(p) + " | " if p else "PASS ") + s)
    sys.exit(1 if p else 0)
