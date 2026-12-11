import posix

# SWAR lane width for capacity DP: total value <= 20000 * 1e9 < 2^45.
L = 48
LANE = (1 << L) - 1
# Value DP keeps 64-bit lanes (weights up to 20000 * 1e12 < 2^55, INF = 2^60).
L64 = 64
LANE64 = (1 << L64) - 1
INF = 1 << 60

_cap_cache = {}
_val_cache = {}


def _cap_masks(lanes):
    m = _cap_cache.get(lanes)
    if m is None:
        ones = ((1 << (lanes * L)) - 1) // LANE
        h = ones << (L - 1)
        full = (1 << (lanes * L)) - 1
        m = [ones, h, full, {}]
        _cap_cache[lanes] = m
    return m


def solve_cap(ws, vs, W):
    ones, h, full, gms = _cap_masks(W + 1)
    dp = 0
    lm1 = L - 1
    for w, v in zip(ws, vs):
        sh = w * L
        gm = gms.get(w)
        if gm is None:
            gm = full ^ ((1 << sh) - 1)
            gms[w] = gm
        cand = ((dp << sh) + v * ones) & gm
        ge = ((cand + h) - dp) & h
        m = ge - (ge >> lm1)
        dp = dp ^ ((dp ^ cand) & m)
    return (dp >> (W * L)) & LANE


def solve_val(ws, vs, W, V):
    lanes = V + 1
    m = _val_cache.get(lanes)
    if m is None:
        ones = ((1 << (lanes * L64)) - 1) // LANE64
        h = ones << (L64 - 1)
        full = (1 << (lanes * L64)) - 1
        m = [ones, h, full, {}]
        _val_cache[lanes] = m
    ones, h, full, lts = m
    dp = INF * ones - INF
    lm1 = L64 - 1
    for w, v in zip(ws, vs):
        sh = v * L64
        ent = lts.get(v)
        if ent is None:
            lt = (1 << sh) - 1
            ent = (full ^ lt, INF * (ones & lt))
            lts[v] = ent
        gm, fill = ent
        cand = (((dp << sh) + w * ones) & gm) | fill
        ge = ((cand + h) - dp) & h
        mm = ge - (ge >> lm1)
        dp = cand ^ ((cand ^ dp) & mm)
    data = dp.to_bytes(lanes * 8, "little")
    for x in range(V, -1, -1):
        if int.from_bytes(data[x * 8:x * 8 + 8], "little") <= W:
            return x
    return 0


def _pareto_enum(ws, vs, W, sh, cap=600):
    # Nondominated subsets as packed ints (w << sh) | v, sorted by w.
    # Returns None if the frontier grows past cap.
    mask = (1 << sh) - 1
    front = [0]
    for w, v in zip(ws, vs):
        inc = (w << sh) | v
        shifted = [p + inc for p in front if (p >> sh) + w <= W]
        merged = []
        i = j = 0
        nf, ns = len(front), len(shifted)
        best_v = -1
        last_w = -1
        while i < nf or j < ns:
            if j >= ns or (i < nf and front[i] <= shifted[j]):
                p = front[i]
                i += 1
            else:
                p = shifted[j]
                j += 1
            pv = p & mask
            if pv > best_v:
                best_v = pv
                pw_ = p >> sh
                if pw_ == last_w:
                    merged[-1] = p
                else:
                    last_w = pw_
                    merged.append(p)
        front = merged
        if len(front) > cap:
            return None
    return front


def _plain_enum(ws, vs, W, sh):
    subs = [0]
    for w, v in zip(ws, vs):
        inc = (w << sh) | v
        subs += [s + inc for s in subs if (s >> sh) + w <= W]
    return subs


def solve_mitm(ws, vs, W):
    from _bisect import bisect_right
    n = len(ws)
    n1 = n // 2
    sh = 36  # half value sum <= 20 * 1e9 < 2^36
    mask = (1 << sh) - 1
    front = _pareto_enum(ws[n1:], vs[n1:], W, sh)
    if front is None:
        from itertools import accumulate
        subs = _plain_enum(ws[n1:], vs[n1:], W, sh)
        subs.sort()
        vals = [s & mask for s in subs]
        runmax = list(accumulate(vals, max))
        front = [s for s, v, rm in zip(subs, vals, [-1] + runmax) if v > rm]
    fws = [p >> sh for p in front]
    fvs = [p & mask for p in front]
    subs = _pareto_enum(ws[:n1], vs[:n1], W, sh)
    if subs is None:
        subs = _plain_enum(ws[:n1], vs[:n1], W, sh)
    best = 0
    br = bisect_right
    w1s = [s >> sh for s in subs]
    v1s = [s & mask for s in subs]
    for w1, v1 in zip(w1s, v1s):
        t = v1 + fvs[br(fws, W - w1) - 1]
        if t > best:
            best = t
    return best


def solve_pareto(ws, vs, W):
    sh = 46  # total value <= 20000 * 1e9 < 2^45
    front = _pareto_enum(ws, vs, W, sh, cap=1 << 62)
    return front[-1] & ((1 << sh) - 1)


def core_reduce(ws, vs, W):
    """Sort by efficiency, greedy incumbent, reduced-cost fixing.
    Returns (lb, fixed_v, cw, cv, W2): optimum is max(lb, fixed_v + core_opt)."""
    from _bisect import bisect_right
    n = len(ws)
    order = sorted(range(n), key=lambda i: -(vs[i] / ws[i]))
    sw = [ws[i] for i in order]
    sv = [vs[i] for i in order]
    changed = True
    while changed:
        changed = False
        for i in range(n - 1):
            if sv[i] * sw[i + 1] < sv[i + 1] * sw[i]:
                sw[i], sw[i + 1] = sw[i + 1], sw[i]
                sv[i], sv[i + 1] = sv[i + 1], sv[i]
                changed = True
    lb = 0
    cap = W
    for w, v in zip(sw, sv):
        if w <= cap:
            cap -= w
            lb += v
    pw = [0] * (n + 1)
    pv = [0] * (n + 1)
    for i in range(n):
        pw[i + 1] = pw[i] + sw[i]
        pv[i + 1] = pv[i] + sv[i]
    b = bisect_right(pw, W) - 1
    if b >= n:
        return (pv[n], pv[n], [], [], W)
    wb = sw[b]
    vb = sv[b]
    gwb = (pv[b] - lb) * wb + (W - pw[b]) * vb
    fixed_v = 0
    fixed_w = 0
    cw = []
    cv = []
    for i in range(n):
        if i == b:
            cw.append(sw[i])
            cv.append(sv[i])
            continue
        r = sv[i] * wb - vb * sw[i]
        if i < b:
            if r >= gwb:
                fixed_v += sv[i]
                fixed_w += sw[i]
            else:
                cw.append(sw[i])
                cv.append(sv[i])
        elif -r < gwb:
            cw.append(sw[i])
            cv.append(sv[i])
    return (lb, fixed_v, cw, cv, W - fixed_w)


def solve_bnb_core(cw, cv, W2, lb_core, node_budget=12000):
    """DFS branch-and-bound on the core (efficiency-sorted).
    Returns core optimum (>= lb_core), or None if budget exhausted."""
    from _bisect import bisect_right
    m = len(cw)
    cpw = [0] * (m + 1)
    cpv = [0] * (m + 1)
    for i in range(m):
        cpw[i + 1] = cpw[i] + cw[i]
        cpv[i + 1] = cpv[i] + cv[i]
    best = lb_core
    cap = W2
    gv = 0
    for w, v in zip(cw, cv):
        if w <= cap:
            cap -= w
            gv += v
    if gv > best:
        best = gv
    stack = [(0, W2, 0)]
    nodes = 0
    br = bisect_right
    while stack:
        i, cap_left, cur_v = stack.pop()
        nodes += 1
        if nodes > node_budget:
            return None
        if cur_v > best:
            best = cur_v
        if i >= m:
            continue
        j = br(cpw, cpw[i] + cap_left, i, m + 1) - 1
        bound = cur_v + (cpv[j] - cpv[i])
        if j < m:
            rem = cap_left - (cpw[j] - cpw[i])
            bound += (rem * cv[j]) // cw[j]
        if bound <= best:
            continue
        stack.append((i + 1, cap_left, cur_v))
        if cw[i] <= cap_left:
            stack.append((i + 1, cap_left - cw[i], cur_v + cv[i]))
    return best


def solve_via_core(ws, vs, W, sum_v):
    """Core reduction + cheapest exact core solver. Always exact."""
    lb, fixed_v, cw, cv, W2 = core_reduce(ws, vs, W)
    m = len(cw)
    if m == 0:
        return lb
    lb_core = lb - fixed_v
    if lb_core < 0:
        lb_core = 0
    core_v = sum(cv)
    cap_cost = m * (W2 + 1)
    val_cost = m * (core_v + 1)
    mitm_cost = (1 << ((m + 1) // 2)) * 24 if m <= 40 else 1 << 62
    core_opt = solve_bnb_core(cw, cv, W2, lb_core, 6000 if m <= 40 else 12000)
    if core_opt is None:
        if m <= 40 and mitm_cost <= cap_cost and mitm_cost <= val_cost:
            core_opt = solve_mitm(cw, cv, W2)
        elif W2 <= 4000000 and (core_v > 4000000 or cap_cost <= val_cost):
            core_opt = solve_cap(cw, cv, W2)
        elif core_v <= 4000000:
            core_opt = solve_val(cw, cv, W2, core_v)
        elif m <= 40:
            core_opt = solve_mitm(cw, cv, W2)
        else:
            core_opt = solve_pareto(cw, cv, W2)
    r = fixed_v + core_opt
    return lb if lb > r else r


def solve_case(nums, idx, n, W):
    ws = []
    vs = []
    sum_w = 0
    sum_v = 0
    wap = ws.append
    vap = vs.append
    end = idx + 2 * n
    while idx < end:
        w = nums[idx]
        v = nums[idx + 1]
        idx += 2
        if v > 0 and w <= W:
            wap(w)
            vap(v)
            sum_w += w
            sum_v += v
    n = len(ws)
    if n == 0:
        return 0
    if sum_w <= W:
        return sum_v
    if n == 1:
        return vs[0]
    cap_cost = n * (W + 1)
    val_cost = n * (sum_v + 1)
    mitm_cost = (1 << ((n + 1) // 2)) * 24 if n <= 40 else 1 << 62
    cap_ok = W <= 4000000
    val_ok = sum_v <= 4000000
    if cap_ok and cap_cost <= mitm_cost and (not val_ok or cap_cost <= val_cost):
        if cap_cost > 15000 and W > 256:
            return solve_via_core(ws, vs, W, sum_v)
        if n > 400:
            by_w = {}
            for w, v in zip(ws, vs):
                by_w.setdefault(w, []).append(v)
            if len(by_w) < n:
                ws = []
                vs = []
                for w, lst in by_w.items():
                    k = W // w
                    if len(lst) > k:
                        lst.sort(reverse=True)
                        lst = lst[:k]
                    ws.extend([w] * len(lst))
                    vs.extend(lst)
        return solve_cap(ws, vs, W)
    if val_ok and val_cost <= mitm_cost:
        if val_cost > 15000:
            return solve_via_core(ws, vs, W, sum_v)
        return solve_val(ws, vs, W, sum_v)
    if n <= 40:
        return solve_via_core(ws, vs, W, sum_v)
    return solve_via_core(ws, vs, W, sum_v)


def main():
    env = posix.environ
    in_dir = (env.get(b"MAKEFUN_INPUT_DIR") or b"/input").decode()
    out_dir = (env.get(b"MAKEFUN_OUTPUT_DIR") or b"/output").decode()
    names = posix.listdir(in_dir)
    name = names[0]
    for nm in names:
        if nm.endswith(".in"):
            name = nm
            break
    f = open(in_dir + "/" + name, "rb")
    data = f.read()
    f.close()
    nums = list(map(int, data.split()))
    out = []
    total = len(nums)
    if total:
        t = nums[0]
        idx = 1
        for _ in range(t):
            if idx >= total:
                break
            n = nums[idx]
            W = nums[idx + 1]
            idx += 2
            out.append(str(solve_case(nums, idx, n, W)))
            idx += 2 * n
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    fd = posix.open(out_dir + "/" + out_name, posix.O_WRONLY | posix.O_CREAT | posix.O_TRUNC, 0o644)
    posix.write(fd, ("\n".join(out) + "\n").encode() if out else b"")
    posix.close(fd)
    posix._exit(0)


main()
