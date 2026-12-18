"""Compare FP32 dumps, through the first different greedy choice (same history)."""
import sys
import numpy as np


def load(path):
    data = np.fromfile(path, dtype='<f4')
    if data.size != 8 * 129280 or not np.isfinite(data).all():
        raise ValueError(f'invalid logits in {path}')
    return data.reshape(8, -1).astype(np.float64)


def log_probs(x):
    centered = x - x.max(1, keepdims=True)
    return centered - np.log(np.exp(centered).sum(1, keepdims=True))


ref = load(sys.argv[1])
failed = False
for name in sys.argv[2:]:
    x = load(name)
    diff = np.flatnonzero(x.argmax(1) != ref.argmax(1))
    prefix = int(diff[0]) if len(diff) else 8
    n = min(8, prefix+1)
    p, q = log_probs(ref[:n]), log_probs(x[:n])
    kl = (np.exp(p)*(p-q)).sum(1)
    print(f'{name} prefix={prefix}/8 max_abs={abs(ref[:n]-x[:n]).max():.6g} '
          f'mean_KL={kl.mean():.6g} max_KL={kl.max():.6g}')
    failed |= prefix != 8
sys.exit(int(failed))
