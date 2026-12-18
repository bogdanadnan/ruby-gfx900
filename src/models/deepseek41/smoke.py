"""Exercise the CPU fixture with short, multi-batch and invalid inputs."""
import http.client
import json


def request(prompt=None, n=4, status=200):
    conn = http.client.HTTPConnection("127.0.0.1", 8099, timeout=45)
    try:
        if prompt is None:
            conn.request("GET", "/health")
        else:
            conn.request("POST", "/probe", json.dumps(dict(prompt=prompt, max_tokens=n)),
                         {"Content-Type": "application/json"})
        res = conn.getresponse()
        data = res.read()
        assert res.status == status, (res.status, data)
        if status == 200:
            return json.loads(data)
    finally:
        conn.close()


assert request()["model"] == "tiny-random/deepseek-v4.1-flash"
first = request("hello")
assert first["random_weights"] and first["input_ids"][0] == 0
assert len(first["tokens"]) == 4
request("hello", 33, 400)
request(" a" * 520, status=400)
long = request(" a" * 290)
assert long["prompt_tokens"] > 256 and long["tokens"]
assert first == request("hello")
print("PASS", first["tokens"], long["prompt_tokens"], long["tokens"])
