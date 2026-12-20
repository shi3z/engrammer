#!/usr/bin/env python3
"""Exports the routing of B consecutive streams (same layout as histogram.py) for one resident layer as little-endian
i32 files: <out_dir>/ids_B<B>_L<layer>.bin with shape [STEPS][B * 8] (pair p = slot * ... : token-major, 8 slots each).
Usage: python3 -I export_ids.py <trace_dir> <out_dir> <layer> <steps>
"""
import struct
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from histogram import load, streams  # noqa: E402


def main():
    traces = load(sys.argv[1])
    out_dir, layer, steps = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    st = streams(traces)
    for B in (8, 16, 24, 32):
        bs = st[:B]
        buf = bytearray()
        for t in range(steps):
            for (k, off) in bs:
                tr = traces[k]
                for e in tr['dec'][layer][(off + t) % tr['L']]:
                    buf += struct.pack('<i', e)
        with open(os.path.join(out_dir, f'ids_B{B}_L{layer}.bin'), 'wb') as f:
            f.write(buf)
        print('B', B, 'steps', steps, 'bytes', len(buf))


if __name__ == '__main__':
    main()
