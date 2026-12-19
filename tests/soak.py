import importlib.util, json, os, random, sys, threading, time, urllib.request
# soak.py PORT OUT.json JOBS WORKERS [LONGFILE]
# Phase 0: /metrics while two slots read (metrics_slots.py); /metrics is also parsed strictly every 0.2 s during phase 2.
# Its problems count as failures.
# Phase 1: each prompt alone (greedy) = reference. Phase 2: JOBS requests from WORKERS threads at once, prompts drawn
# at random (seed 7), half streamed; each reply must be HTTP 200, non-empty, finish stop/length, and its text equal
# to the prompt's reference. Prints failures (errors) and mismatches (text differs) separately.
port, out, JOBS, W = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
longtxt = open(sys.argv[5]).read() if len(sys.argv) > 5 else ""
TOP = ["lighthouses", "bridges", "stars", "printing", "ocean currents", "railways", "vaccines", "castles", "volcanoes", "honeybees"]
P = [("Write about %s in about 200 words." % t, 320, False) for t in TOP]
P += [("Explain briefly why the sky is blue.", 400, True), ("List five prime numbers and one fact about each.", 200, True)]
if longtxt:
    P += [(longtxt[:12000] + "\n\nSummarise the above in three sentences.", 160, False),
          (longtxt[3000:9000] + "\n\nWhat is the main topic of the above? Two sentences.", 120, False)]
URL = "http://127.0.0.1:%s/v1/chat/completions" % port

def ask(i, stream):
    p, mt, think = P[i]
    body = json.dumps({"model": "m", "messages": [{"role": "user", "content": p}], "temperature": 0, "max_tokens": mt,
                       "stream": stream, "chat_template_kwargs": {"enable_thinking": think}}).encode()
    r = urllib.request.urlopen(urllib.request.Request(URL, body, {"Content-Type": "application/json"}), timeout=1800)
    if r.status != 200: raise RuntimeError("HTTP %d" % r.status)
    if not stream:
        j = json.load(r); m = j["choices"][0]["message"]
        return (m.get("reasoning_content") or "") + "|" + (m.get("content") or ""), j["choices"][0].get("finish_reason")
    txt, rc, fin = "", "", None
    for line in r:
        if line.startswith(b"data: {"):
            ch = (json.loads(line[6:]).get("choices") or [{}])[0]
            d = ch.get("delta", {}); txt += d.get("content") or ""; rc += d.get("reasoning_content") or ""
            fin = ch.get("finish_reason") or fin
    return rc + "|" + txt, fin

_sp = importlib.util.spec_from_file_location("metrics_slots", os.path.join(os.path.dirname(os.path.abspath(__file__)), "metrics_slots.py"))
ms = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(ms)
try: mprob, msum = ms.run(port, longtxt)
except Exception as e: mprob, msum = ["metrics check stopped: %r" % e], ""
print("metrics: %s%s" % (msum, "".join("\n  FAIL " + x for x in mprob)), flush=True)
ref = {}
for i in range(len(P)):
    ref[i] = ask(i, False)[0]
print("references: %d prompts" % len(P), flush=True)
rnd = random.Random(7); jobs = [(rnd.randrange(len(P)), rnd.random() < 0.5) for _ in range(JOBS)]
lock = threading.Lock(); res = []; idx = [0]
def worker():
    while True:
        with lock:
            if idx[0] >= len(jobs): return
            k = idx[0]; idx[0] += 1
        i, st = jobs[k]
        try:
            t, fin = ask(i, st)
            ok = t.strip("|") != "" and fin in ("stop", "length")
            r = {"k": k, "p": i, "stream": st, "err": None if ok else "bad reply (finish %s)" % fin, "same": t == ref[i], "text": t}
        except Exception as e:
            r = {"k": k, "p": i, "stream": st, "err": repr(e), "same": False, "text": ""}
        with lock: res.append(r)
t0 = time.time()
mscr = ms.Strict(port); mscr.start()
th = [threading.Thread(target=worker) for _ in range(W)]
for t in th: t.start()
for t in th: t.join()
mscr.stop(); mprob += mscr.probs
print("metrics under load: %d scrapes valid%s" % (mscr.n, "".join("\n  FAIL " + x for x in mscr.probs)), flush=True)
fails = [r for r in res if r["err"]] + [{"k": -1, "p": -1, "err": x} for x in mprob]; mism = [r for r in res if not r["err"] and not r["same"]]
print("soak: %d requests, %d workers, %.0f s: %d failures, %d text mismatches vs solo reference" %
      (len(res), W, time.time() - t0, len(fails), len(mism)), flush=True)
for r in fails[:10]: print("  FAIL job %d prompt %d: %s" % (r["k"], r["p"], r["err"]))
for r in mism[:10]: print("  MISMATCH job %d prompt %d stream %s" % (r["k"], r["p"], r["stream"]))
json.dump({"ref": ref, "res": res}, open(out, "w"), indent=1)
