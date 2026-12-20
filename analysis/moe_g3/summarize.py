#!/usr/bin/env python3
"""Before/after tables from the moe_g3_bench logs (stdlib only). Usage: python3 -I summarize.py <before.txt> <after.txt>
Prints part A (expert kernel crossover, f32 and f16 ms per call) and part C (expert stage with trace routing, per th,
shared expert) side by side, with after/before ratios. Part B and the hashes are in the logs themselves."""
import re
import sys


def sections(path):
    out, cur = {}, None
    for line in open(path):
        if line.startswith('## '):
            cur = line[3:4]
            out[cur] = []
        elif cur and line.strip():
            out[cur].append(line.rstrip('\n'))
    return out


def nums(line):
    return [float(v) for v in re.findall(r'-?\d+(?:\.\d+)?(?:e-?\d+)?', line)]


def main():
    before, after = sections(sys.argv[1]), sections(sys.argv[2])
    print('A. crossover (ms per call of the whole group): c, n_e, gu f32, gu f16, dn f32, dn f16  [before -> after]')
    rows_b = [nums(l) for l in before['A'] if re.match(r'^\s*\d+\s+\d+\s*\|', l)]
    rows_a = [nums(l) for l in after['A'] if re.match(r'^\s*\d+\s+\d+\s*\|', l)]
    for b, a in zip(rows_b, rows_a):
        c, ne = int(b[0]), int(b[1])
        print(f'c={c:3d} n_e={ne:3d}  gu f32 {b[2]:.3f} -> {a[2]:.3f}   gu f16 {b[3]:.3f} -> {a[3]:.3f}   '
              f'dn f32 {b[6]:.3f} -> {a[6]:.3f}   dn f16 {b[7]:.3f} -> {a[7]:.3f}')
    print()
    print('C. expert stage, trace routing, layer 0 resident (ms per layer call):')
    print('B   th=0  th=2  th=4(prod)  th=8  th=64  shared  th4+shared   [before -> after]')
    cb = [nums(l) for l in before['C'] if re.match(r'^\s*\d+\s*\|', l)]
    ca = [nums(l) for l in after['C'] if re.match(r'^\s*\d+\s*\|', l)]
    for b, a in zip(cb, ca):
        B = int(b[0])
        print(f'{B:2d}  th=0 {b[2]:.3f}->{a[2]:.3f}  th=2 {b[3]:.3f}->{a[3]:.3f}  th=4 {b[4]:.3f}->{a[4]:.3f}  '
              f'th=8 {b[5]:.3f}->{a[5]:.3f}  th=64 {b[6]:.3f}->{a[6]:.3f}  shared {b[7]:.4f}->{a[7]:.4f}  '
              f'th4+sh {b[8]:.4f}->{a[8]:.4f} ({100 * (a[8] / b[8] - 1):+.1f}%)')


if __name__ == '__main__':
    main()
