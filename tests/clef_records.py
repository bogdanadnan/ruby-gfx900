"""Clef decision-only diagnostic. Run the micro before loading the trunk."""
import json
import time
import urllib.error
import urllib.request
import subprocess
import sys

def main(server, model):
    short = dict(model="clef-2", state={"item":"banana", "quantity":2}, questions={
        "edible": {"type":"noul","instructions":"Is the item a fruit?"},
        "count": {"type":"choice","instructions":"How many items?","criteria":{"two":"2","one":"1"}},
        "amount": {"type":"score","instructions":"Select the quantity.", "criteria":["none","one","two"]}})
    long = dict(short, state="banana, quantity two. "*2500, max_length=1024)
    data = "".join(json.dumps(item)+"\n" for item in (short,long,short))
    p = subprocess.run([server, "--clef",model,"--stdin","--ctx","2048"],
                       input=data, text=True,stdout=subprocess.PIPE,check=True)
    rows = [json.loads(s) for s in p.stdout.splitlines() if s.startswith("{")]
    if len(rows)!=3 or rows[0]!=rows[2]:
        raise ValueError("record reset mismatch")
    for i,row in enumerate(rows):
        print(json.dumps(row))
        u=row["usage"]
        if u["output_tokens"] or u["truncated"]!=(i==1) or (i==1 and u["input_tokens"]!=1024):
            raise ValueError("truncation mismatch")
        a=row["answers"]
        for k in ("count","amount"):
            probs=list(a[k]["probabilities"].values())
            if not all(0<=x<=1 for x in probs) or abs(sum(probs)-1)>0.0002:
                raise ValueError("invalid probability distribution")
        if not 0<=a["edible"]["noul"]<=1 or not 0<=a["amount"]["score"]<=2:
            raise ValueError("invalid bounded output")
        if i!=1 and (a["edible"]["noul"]<=0.5 or a["count"]["choice"]!="two" or a["amount"]["score"]<=1):
            raise ValueError("incorrect decision on short record")
    # Exercise the actual HTTP handler after the CLI releases the card.
    proc=subprocess.Popen([server,"--clef",model,"--ctx","2048","--port","18732"])
    def call(record):
        req=urllib.request.Request("http://127.0.0.1:18732/v1/systemone",
                data=json.dumps(record).encode(),headers={"Content-Type":"application/json"})
        with urllib.request.urlopen(req,timeout=90) as resp:
            return json.load(resp)
    try:
        for _ in range(240):
            if proc.poll() is not None:
                raise RuntimeError("Clef HTTP startup failed")
            try:
                with urllib.request.urlopen("http://127.0.0.1:18732/health",timeout=1):
                    break
            except urllib.error.URLError:
                time.sleep(1)
        else:
            raise TimeoutError("Clef HTTP startup")
        try:
            call(dict(short,questions={}))
            raise ValueError("invalid schema accepted")
        except urllib.error.HTTPError as exc:
            if exc.code!=400:
                raise
        nested = 0
        for _ in range(130):
            nested = [nested]
        try:
            call(dict(short, state=nested))
            raise ValueError("over-depth record accepted")
        except urllib.error.HTTPError as exc:
            if exc.code != 400:
                raise
        with urllib.request.urlopen("http://127.0.0.1:18732/health", timeout=2) as health:
            if health.status != 200:
                raise ValueError("Clef health failed after rejecting a record")
        if call(short)!=rows[0]:
            raise ValueError("HTTP and CLI decisions differ")
    finally:
        proc.terminate()
        proc.wait(timeout=10)
    print("PASS Clef short/truncated/short decisions and repeatability")
if __name__=="__main__":
    main(*sys.argv[1:])
