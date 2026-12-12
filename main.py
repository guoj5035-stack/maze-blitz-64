"""64-Maze Blitz solver v2: orientation-aware bidirectional bitset BFS
with a bidirectional deque fallback for corridor mazes.

The whole maze (rows joined by their newlines, which act as the pad bit)
becomes one big-int open-cell mask via a single translate + int parse.
Two filled balls expand from S and E in doubling blocks; a block that
touches the other ball is replayed step by step for the exact distance.
Before expanding, the maze is flipped/transposed to whichever of the
four orientations minimises the estimated ball-size integral, since
big-int shift cost grows with the highest set bit. If a probe shows a
narrow corridor frontier on a large maze, a bidirectional flat-grid
deque BFS (expanding the smaller frontier) takes over instead.

Reads the single file in /input, writes answers to /output/<id>.out.
"""
import os
import sys

_TBL = bytes(48 if i in (35, 10) else 49 for i in range(256))
_GTBL = bytes(35 if i in (35, 10) else 46 for i in range(256))


def _ball_integral(p, W, total, L):
    if p >= total:
        return total * (L + 1)
    d_sat = (total - p + W - 1) // W
    if d_sat > L:
        return (L + 1) * p + W * L * (L + 1) // 2
    return d_sat * p + W * d_sat * (d_sat - 1) // 2 + total * (L - d_sat + 1)


def _deque2(seg, R, C):
    W = C + 1
    grid = bytearray(b"#" * W)
    grid += seg.translate(_GTBL)
    grid += b"#" * W
    start = seg.find(83) + W
    target = seg.find(69) + W
    grid[start] = 65
    grid[target] = 66
    qa = [start]
    qb = [target]
    ha = hb = 0
    da = db = 0
    g = grid
    while ha < len(qa) and hb < len(qb):
        if len(qa) - ha <= len(qb) - hb:
            da += 1
            ap = qa.append
            for _ in range(len(qa) - ha):
                p = qa[ha]
                ha += 1
                nb = p - 1
                v = g[nb]
                if v == 66:
                    return da + db
                if v == 46:
                    g[nb] = 65
                    ap(nb)
                nb = p + 1
                v = g[nb]
                if v == 66:
                    return da + db
                if v == 46:
                    g[nb] = 65
                    ap(nb)
                nb = p - W
                v = g[nb]
                if v == 66:
                    return da + db
                if v == 46:
                    g[nb] = 65
                    ap(nb)
                nb = p + W
                v = g[nb]
                if v == 66:
                    return da + db
                if v == 46:
                    g[nb] = 65
                    ap(nb)
        else:
            db += 1
            ap = qb.append
            for _ in range(len(qb) - hb):
                p = qb[hb]
                hb += 1
                nb = p - 1
                v = g[nb]
                if v == 65:
                    return da + db
                if v == 46:
                    g[nb] = 66
                    ap(nb)
                nb = p + 1
                v = g[nb]
                if v == 65:
                    return da + db
                if v == 46:
                    g[nb] = 66
                    ap(nb)
                nb = p - W
                v = g[nb]
                if v == 65:
                    return da + db
                if v == 46:
                    g[nb] = 66
                    ap(nb)
                nb = p + W
                v = g[nb]
                if v == 65:
                    return da + db
                if v == 46:
                    g[nb] = 66
                    ap(nb)
    return -1


def _deque1(seg, R, C):
    W = C + 1
    grid = bytearray(b"#" * W)
    grid += seg.translate(_GTBL)
    grid += b"#" * W
    start = seg.find(83) + W
    target = seg.find(69) + W
    grid[start] = 35
    q = [start]
    dq = [0]
    ap = q.append
    ad = dq.append
    head = 0
    g = grid
    while head < len(q):
        p = q[head]
        d = dq[head] + 1
        head += 1
        nb = p - 1
        if g[nb] == 46:
            if nb == target:
                return d
            g[nb] = 35
            ap(nb)
            ad(d)
        nb = p + 1
        if g[nb] == 46:
            if nb == target:
                return d
            g[nb] = 35
            ap(nb)
            ad(d)
        nb = p - W
        if g[nb] == 46:
            if nb == target:
                return d
            g[nb] = 35
            ap(nb)
            ad(d)
        nb = p + W
        if g[nb] == 46:
            if nb == target:
                return d
            g[nb] = 35
            ap(nb)
            ad(d)
    return -1


def solve_maze(seg, R, C):
    W = C + 1
    total = R * W
    so = seg.find(83)
    eo = seg.find(69)
    if total >= 2500:
        sr, sc = divmod(so, W)
        er, ec = divmod(eo, W)
        L = max(1, (abs(sr - er) + abs(sc - ec)) // 2)
        f = _ball_integral
        costs = [
            f(total - 1 - so, W, total, L) + f(total - 1 - eo, W, total, L),
            f(total - 1 - ((R - 1 - sr) * W + sc), W, total, L)
            + f(total - 1 - ((R - 1 - er) * W + ec), W, total, L) + R * 900,
        ]
        W2 = R + 1
        tot2 = C * W2
        costs.append(
            f(tot2 - 1 - (sc * W2 + sr), W2, tot2, L)
            + f(tot2 - 1 - (ec * W2 + er), W2, tot2, L) + C * 1400)
        costs.append(
            f(tot2 - 1 - ((C - 1 - sc) * W2 + sr), W2, tot2, L)
            + f(tot2 - 1 - ((C - 1 - ec) * W2 + er), W2, tot2, L)
            + C * 1400 + R * 900)
        kind = min(range(4), key=lambda i: costs[i])
        if kind == 1:
            seg = b"".join(seg[i:i + W] for i in range((R - 1) * W, -1, -W))
        elif kind == 2:
            seg = b"\n".join(seg[c::W] for c in range(C)) + b"\n"
            R, C = C, R
            W = C + 1
            total = R * W
        elif kind == 3:
            seg = b"\n".join(seg[c::W] for c in range(C)) + b"\n"
            R, C = C, R
            W = C + 1
            total = R * W
            seg = b"".join(seg[i:i + W] for i in range((R - 1) * W, -1, -W))
        so = seg.find(83)
        eo = seg.find(69)
    om = int(seg.translate(_TBL), 2)
    A = 1 << (total - 1 - so)
    B = 1 << (total - 1 - eo)
    da = db = 0
    K = 2
    while True:
        prev = A
        x = A
        for _ in range(K):
            x = (x | (x << 1) | (x >> 1) | (x << W) | (x >> W)) & om
        if x & B:
            ball = prev
            for step in range(1, K + 1):
                ball = (ball | (ball << 1) | (ball >> 1)
                        | (ball << W) | (ball >> W)) & om
                if ball & B:
                    return da + step + db
        if x == prev:
            return -1
        A = x
        da += K
        if total >= 7000 and da == 16 and A.bit_count() <= 80 \
                and om.bit_count() >= 2500:
            return _deque1(seg, R, C)
        prev = B
        x = B
        for _ in range(K):
            x = (x | (x << 1) | (x >> 1) | (x << W) | (x >> W)) & om
        if x & A:
            ball = prev
            for step in range(1, K + 1):
                ball = (ball | (ball << 1) | (ball >> 1)
                        | (ball << W) | (ball >> W)) & om
                if ball & A:
                    return db + step + da
        if x == prev:
            return -1
        B = x
        db += K
        if total >= 2500 and da == 32:
            if min(A.bit_count(), B.bit_count()) <= 40 \
                    and om.bit_count() >= 4000:
                return _deque2(seg, R, C)
        elif total >= 8000 and da == 64:
            if A.bit_count() + B.bit_count() <= 1000:
                return _deque1(seg, R, C)
        if da > 2 and K < 8:
            K = min(K * 2, 8)


def solve(data):
    nl = data.find(10)
    T = int(data[:nl])
    pos = nl + 1
    out = []
    for _ in range(T):
        sp = data.find(32, pos)
        nl = data.find(10, sp)
        R = int(data[pos:sp])
        C = int(data[sp + 1:nl])
        s = nl + 1
        e = s + R * (C + 1)
        out.append(str(solve_maze(data[s:e], R, C)))
        pos = e
    return "\n".join(out) + "\n"


def main():
    if len(sys.argv) > 2:
        inp, outp = sys.argv[1], sys.argv[2]
    else:
        names = [n for n in os.listdir("/input") if n.endswith(".in")]
        if not names:
            names = os.listdir("/input")
        name = names[0]
        inp = os.path.join("/input", name)
        outp = os.path.join(
            "/output",
            name[:-3] + ".out" if name.endswith(".in") else name + ".out")
    with open(inp, "rb") as fh:
        data = fh.read()
    ans = solve(data)
    with open(outp, "w") as fh:
        fh.write(ans)


if __name__ == "__main__":
    main()
