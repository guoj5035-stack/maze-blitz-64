"""64-Maze Blitz solver: hybrid bitset / deque BFS.

Each maze becomes a Python big-int bitmask of open cells on a grid padded
with one zero bit on each side of every row, so a whole BFS layer expands
with four shifts and three ANDs executed in C. Two frontiers (from S and
from E) expand alternately, always growing the smaller one; the first
touch gives the shortest path length.

Corridor mazes (serpentines, perfect mazes) have frontiers one or two
cells wide but thousands of layers, where bitset expansion wastes work on
mostly-empty words. If the frontier stays narrow for the first layers,
the solver falls back to a flat-array deque BFS, which visits each open
cell once.

Reads the single file in /input, writes answers to /output/<id>.out.
"""
import os
import sys

# '#' -> 0, everything else ('.', 'S', 'E') -> 1, for int(row, 2).
_TBL = bytes(49 if i != 35 else 48 for i in range(256))


def _deque_bfs(rows, R, C, s_pos, e_pos):
    W = C + 2
    grid = bytearray(b"#" * (W * (R + 2)))
    for r, row in enumerate(rows):
        base = (r + 1) * W + 1
        grid[base:base + C] = row
    start = (s_pos[0] + 1) * W + s_pos[1] + 1
    target = (e_pos[0] + 1) * W + e_pos[1] + 1
    grid[start] = 35  # visited cells are overwritten with wall
    queue = [start]
    append = queue.append
    head = 0
    dist = 0
    while head < len(queue):
        dist += 1
        for _ in range(len(queue) - head):
            pos = queue[head]
            head += 1
            nb = pos - 1
            if grid[nb] != 35:
                if nb == target:
                    return dist
                grid[nb] = 35
                append(nb)
            nb = pos + 1
            if grid[nb] != 35:
                if nb == target:
                    return dist
                grid[nb] = 35
                append(nb)
            nb = pos - W
            if grid[nb] != 35:
                if nb == target:
                    return dist
                grid[nb] = 35
                append(nb)
            nb = pos + W
            if grid[nb] != 35:
                if nb == target:
                    return dist
                grid[nb] = 35
                append(nb)
    return -1


def solve_maze(rows, R, C):
    W = C + 2  # one pad bit each side stops horizontal wrap
    open_mask = 0
    shift = 1
    s_pos = e_pos = None
    for r, row in enumerate(rows):
        open_mask |= int(row.translate(_TBL), 2) << shift
        shift += W
        if s_pos is None:
            c = row.find(83)  # 'S'
            if c >= 0:
                s_pos = (r, c)
        if e_pos is None:
            c = row.find(69)  # 'E'
            if c >= 0:
                e_pos = (r, c)
    s_bit = 1 << (s_pos[0] * W + 1 + (C - 1 - s_pos[1]))
    e_bit = 1 << (e_pos[0] * W + 1 + (C - 1 - e_pos[1]))

    fa = va = s_bit
    fb = vb = e_bit
    da = db = 0
    ca = cb = 1
    layers = 0
    width_sum = 0
    while fa and fb:
        if ca < cb or (ca == cb and da <= db):
            na = ((fa << 1) | (fa >> 1) | (fa << W) | (fa >> W)) & open_mask & ~va
            da += 1
            if na & vb:
                return da + db if na & fb else da + db - 1
            va |= na
            fa = na
            width_sum += ca
            ca = na.bit_count()
        else:
            nb = ((fb << 1) | (fb >> 1) | (fb << W) | (fb >> W)) & open_mask & ~vb
            db += 1
            if nb & va:
                return da + db if nb & fa else da + db - 1
            vb |= nb
            fb = nb
            width_sum += cb
            cb = nb.bit_count()
        layers += 1
        if layers == 24 and width_sum < 24 * 3:
            # Narrow frontier: corridor maze. Deque BFS visits each open
            # cell once and beats thousands of near-empty bitset layers.
            return _deque_bfs(rows, R, C, s_pos, e_pos)
    return -1


def solve(data):
    tok = data.split()
    t = int(tok[0])
    i = 1
    out = []
    for _ in range(t):
        R = int(tok[i])
        C = int(tok[i + 1])
        i += 2
        rows = tok[i:i + R]
        i += R
        out.append(str(solve_maze(rows, R, C)))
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
        outp = os.path.join("/output", name[:-3] + ".out" if name.endswith(".in") else name + ".out")
    with open(inp, "rb") as f:
        data = f.read()
    ans = solve(data)
    with open(outp, "w") as f:
        f.write(ans)


if __name__ == "__main__":
    main()
