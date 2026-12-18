"""Linux storage benchmark and synthetic 1214 routing. Never evicts shared OS caches."""
import argparse
import collections
import ctypes as C
import mmap
import os
import random
import time

MiB = 1 << 20
GiB = 1024 * MiB
parser = argparse.ArgumentParser()
parser.add_argument('file', help='large existing regular file, opened read-only')
parser.add_argument('--expert-mib', type=float, default=7.154296875)
parser.add_argument('--hip', action='store_true')
args = parser.parse_args()
size = round(args.expert_mib * MiB / 4096) * 4096
assert size > 0 and os.path.getsize(args.file) >= 128 * size
rng = random.Random(41)
offsets = [i * size for i in rng.sample(range(128), 32)]
buf = mmap.mmap(-1, size)
fd = os.open(args.file, os.O_RDONLY | os.O_DIRECT)
start = time.monotonic()
for offset in offsets:
    if os.preadv(fd, [buf], offset) != size:
        raise IOError('short direct read')
cold = time.monotonic() - start
os.close(fd)
with open(args.file, 'rb') as f, mmap.mmap(f.fileno(), 128 * size, access=mmap.ACCESS_READ) as data:
    data.madvise(mmap.MADV_RANDOM)
    for _ in range(2):
        start = time.monotonic()
        for offset in offsets:
            buf[:] = data[offset:offset+size]
        warm = time.monotonic() - start
print(f'Direct reads {32*size/cold/1e6:.1f} MB/s, warm mmap copies {32*size/warm/1e6:.1f} MB/s')
if args.hip:
    hip = C.CDLL('libamdhip64.so')
    def call(name,*params):
        code = getattr(hip, name)(*params)
        if code:
            raise RuntimeError((name,code))
    dst = C.c_void_p()
    src = C.c_void_p(C.addressof(C.c_char.from_buffer(buf)))
    call('hipMalloc', C.byref(dst), C.c_size_t(size))
    try:
        call('hipMemcpy', dst, src, C.c_size_t(size), 1)
        start = time.monotonic()
        for _ in range(240):
            call('hipMemcpy', dst, src, C.c_size_t(size), 1)
        elapsed = time.monotonic()-start
        print(f'240 pageable host-to-device copies {elapsed:.3f}s, {240*size/elapsed/1e9:.2f} GB/s')
    finally:
        call('hipFree',dst)

# LRU per layer. Capacity is memory available specifically for routed experts.
for hot in (False,True):
    rng.seed(41)
    stream = []
    for _ in range(2048):
        for layer in range(40):
            choices = 48 if hot and rng.random() < .8 else 384
            stream.append(rng.sample(range(choices),6))
    for budget in (16,24,48,96,120):
        capacity = min(384, budget*GiB//(40*size))
        caches = [collections.OrderedDict() for _ in range(40)]
        misses = 0
        for step, experts in enumerate(stream):
            cache = caches[step%40]
            for expert in experts:
                if expert not in cache:
                    misses += step >= 40*1024
                    cache[expert] = True
                    if len(cache)>capacity:
                        cache.popitem(last=False)
                else:
                    cache.move_to_end(expert)
        print('hot' if hot else 'uniform',budget,'GiB',capacity,'slots/layer',
              f'{100*(1-misses/(1024*240)):.1f}% hits, {misses*size/1024/1e6:.0f} MB/token misses')
