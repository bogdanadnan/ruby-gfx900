"""Exercise a local g9-deepseek build with the pinned Q4_K_M weights."""
import http.client
import json
import socket
import subprocess
import sys
import time

binary, model, *options = sys.argv[1:]
command = [binary, model, *options]
prompt = 'Complete this Python line: def add(a, b):'


def cli(*args):
    return json.loads(subprocess.check_output(command + list(args)))


assert cli('--inspect')['architecture'] == 'deepseek2'
assert cli('--prompt', prompt, '--tokens') == [
    100000, 5726, 25, 25839, 437, 12974, 1353, 25, 977, 962, 7, 64, 11, 270, 1780, 185, 185, 77398, 25]
assert cli('--prompt', 'a', '--raw', '--tokens') == [100000, 64]
assert subprocess.run(command + ['--gpu-layers', '-1', '--prompt', prompt]).returncode == 1
with socket.socket() as sock:
    sock.bind(('127.0.0.1', 0))
    port = sock.getsockname()[1]


def request(path, body=None, status=200):
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=300)
    try:
        if body is None:
            conn.request('GET', path)
        else:
            conn.request('POST', path, json.dumps(body), {'Content-Type': 'application/json'})
        res = conn.getresponse()
        data = json.loads(res.read())
        assert res.status == status, data
        return data
    finally:
        conn.close()


proc = subprocess.Popen(command + ['--port', str(port)])
try:
    for _ in range(600):
        assert proc.poll() is None, 'server exited'
        try:
            assert request('/health')['status'] == 'ok'
            break
        except ConnectionRefusedError:
            time.sleep(0.2)
    else:
        raise TimeoutError('server startup')
    name = request('/v1/models')['data'][0]['id']
    path = '/v1/chat/completions'
    user = {'role': 'user', 'content': prompt}
    assistant = {'role': 'assistant', 'content': 'OK'}
    body = dict(model=name, messages=[user], max_tokens=2)
    for bad in [dict(stream=True), dict(temperature=1), dict(max_tokens=-1),
                dict(messages=[assistant]), dict(messages=[]), dict(max_tokens=2048)]:
        request(path, {**body, **bad}, 400)
    first = request(path, body)
    assert first['usage'] == dict(prompt_tokens=19, completion_tokens=2, total_tokens=21)
    history = [dict(role='system', content='Write only code.'), user, assistant,
               dict(role='user', content='Return a plus b in Python.')]
    result = request(path, dict(messages=history, max_tokens=12))
    print(result['choices'], flush=True)
    assert result['choices'][0]['message']['content'].strip()
    assert first['choices'] == request(path, body)['choices']
    print('DeepSeek smoke passed', first['choices'])
finally:
    proc.terminate()
    proc.wait(timeout=10)
