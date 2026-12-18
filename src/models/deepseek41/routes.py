"""Compare selected experts across two LLAMA_MOE_CACHE_TRACE dumps."""
import struct
import sys


def read(path):
    records = []
    with open(path, 'rb') as f:
        def unpack(fmt):
            fmt = '<' + fmt
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))

        magic, layers, k, groups = unpack('4sIII')
        assert (magic, layers, k) == (b'MCT1', 6, 6)
        for _ in range(groups):
            device, experts, count = unpack('III')
            assert experts == 32
            n = unpack(f'{count}I2d3QI')[-1]
            unpack(f'{n}Q')
        while f.peek(1):
            layer, used, n = unpack('iii')
            assert 0 <= layer < layers and used == k and n % k == 0
            ids = unpack(f'{n}i')
            for offset in range(0, n, k):
                chosen = sorted(ids[offset:offset+k])
                assert len(set(chosen)) == k and 0 <= chosen[0] <= chosen[-1] < 32
                records.append((layer, chosen))
    assert records
    return records


a, b = [read(path) for path in sys.argv[1:]]
assert len(a) == len(b)
print(sum(x == y for x, y in zip(a,b)), 'matching top-six sets of', len(a))
