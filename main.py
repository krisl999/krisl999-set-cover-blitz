import os
import sys

# Exact set-cover solver: lean DFS framework + SWAR gain bound,
# with the bound made cheap enough to pay in Python:
#  - micro: rarity renumbering (branch = lowest set bit), packing via
#    while-lowbit + complement table, parent size-pruning passing
#    popcounts, r=1/2/3 specializations (cover1/can2/can3), elem_opts
#    storing complements, subsets ordered by rarity-weighted score,
#    dominated-subset group deletion, adaptive essential/element-
#    dominance reductions, connected-component splitting.
#  - gain bound (sum of top-r gains |(m & u)| >= |u|) at every node
#    r >= 2, checked BEFORE the packing bound (gain_first); with the
#    gain bound on, the in-search packing bound no longer pays
#    (pack_rmax=0; root packing lower bound is kept).
#  - cheap gain evaluation: descending cnt_t scheme reusing the
#    t0=ceil(|u|/r) count, narrow SWAR fields (width from max mask
#    size sp1, not U), packed gains maintained incrementally with a
#    newly-covered -> ind_sum cache (82% hit rate), ind[] built in
#    the elem_opts pass, cache lookup inlined at child loops,
#    default-arg binding for hot closure lookups.
# A/B-rejected (node cuts did not cover Python overhead): residual-
# dominance pre-filtering of branch opts (pairwise / sorted / static
# order), dynamic gain ordering of opts (also increased node count),
# sibling-fail dominance, gain slack gating, on-demand packed gains.
ESS = True    # essential-set forcing
EDOM = True   # element dominance dropping
REDMODE = 'deg1_2'  # off|all|deg1_2|deg1|deg1_4|deg2: reduction trigger.
# Reductions pay only on structured instances (several degree-1 elements);
# on dense random instances their preprocessing cost exceeds node savings.
COMP = True   # connected-component splitting
SCORE = True  # order subsets by sum of 1/deg over elements

CFG = dict(gain=1, gain_rmin=2, gain_first=1, pack_rmax=0)


def dedup_dom(masks):
    """Deduplicate, drop empty and dominated subsets (subset of another).
    Masks sorted by size desc; equal-size masks cannot dominate each
    other, so each size group is only checked against larger kept masks."""
    masks = [m for m in set(masks) if m]
    masks.sort(key=int.bit_count, reverse=True)
    kept = []
    i = 0
    n = len(masks)
    while i < n:
        j = i + 1
        sz = masks[i].bit_count()
        while j < n and masks[j].bit_count() == sz:
            j += 1
        grp = []
        for m in masks[i:j]:
            for k in kept:
                if m & ~k == 0:
                    break
            else:
                grp.append(m)
        kept.extend(grp)
        i = j
    return kept


def compact(masks, alive_bits):
    """Renumber alive elements to 0..U'-1 preserving order; shrink masks."""
    mp = {}
    b = alive_bits
    i = 0
    while b:
        bit = b & -b
        mp[bit.bit_length() - 1] = 1 << i
        i += 1
        b ^= bit
    out = []
    for m in masks:
        nm = 0
        mm = m & alive_bits
        while mm:
            bit = mm & -mm
            nm |= mp[bit.bit_length() - 1]
            mm ^= bit
        if nm:
            out.append(nm)
    return i, out


def solve_instance(U, masks):
    masks = dedup_dom(masks)
    union = 0
    for m in masks:
        union |= m
    if union != (1 << U) - 1:
        return -1
    forced = 0
    deg = [0] * U
    for m in masks:
        mm = m
        while mm:
            b = mm & -mm
            deg[b.bit_length() - 1] += 1
            mm ^= b
    if REDMODE == 'all':
        do_red = True
    elif REDMODE == 'off':
        do_red = False
    else:
        deg1 = sum(1 for d in deg if d == 1)
        do_red = (deg1 >= 2 if REDMODE == 'deg1_2' else
                  deg1 >= 3 if REDMODE == 'deg1' else
                  deg1 >= 4 if REDMODE == 'deg1_4' else
                  sum(1 for d in deg if d <= 2) >= 6 if REDMODE == 'deg2'
                  else False)
    # ---- reductions to fixpoint: essential forcing + element dominance
    if do_red and (ESS or EDOM):
        for _ in range(8):
            if U == 0:
                return forced
            opts_mask = [0] * U  # per element: bitmask of covering subsets
            for j, m in enumerate(masks):
                bit = 1 << j
                mm = m
                while mm:
                    b = mm & -mm
                    opts_mask[b.bit_length() - 1] |= bit
                    mm ^= b
            changed = False
            if ESS:
                ess_sets = set()
                for o in opts_mask:
                    if o and o & (o - 1) == 0:
                        ess_sets.add(o.bit_length() - 1)
                if ess_sets:
                    covered = 0
                    for j in ess_sets:
                        covered |= masks[j]
                    forced += len(ess_sets)
                    masks = [m & ~covered for j, m in enumerate(masks)
                             if j not in ess_sets]
                    U, masks = compact(masks, ((1 << U) - 1) & ~covered)
                    masks = dedup_dom(masks)
                    changed = True
            if not changed and EDOM and U > 1:
                # Drop element e if some other alive f has
                # opts(f) subset of opts(e): covering f covers e.
                deg = [o.bit_count() for o in opts_mask]
                order = sorted(range(U), key=lambda e: deg[e])
                alive = [True] * U
                drop = 0
                seen = {}
                for e in order:  # identical opts: keep one
                    o = opts_mask[e]
                    if o in seen:
                        alive[e] = False
                        drop |= 1 << e
                    else:
                        seen[o] = e
                for ei in range(U - 1, -1, -1):
                    e = order[ei]
                    if not alive[e]:
                        continue
                    oe = opts_mask[e]
                    de = deg[e]
                    for fi in range(ei):
                        f = order[fi]
                        if deg[f] >= de:
                            break
                        if alive[f] and opts_mask[f] & ~oe == 0:
                            alive[e] = False
                            drop |= 1 << e
                            break
                if drop:
                    U, masks = compact(masks, ((1 << U) - 1) & ~drop)
                    masks = dedup_dom(masks)
                    changed = True
            if not changed:
                break
    if U == 0:
        return forced
    full = (1 << U) - 1
    # ---- renumber elements: rarest (fewest covering subsets) = low bit,
    # so the branch element is the lowest set bit of u and the greedy
    # packing loop (extract lowest set bit, delete its conflict set)
    # visits elements rarest-first in exactly packing-count iterations.
    if do_red and (ESS or EDOM):
        deg = [0] * U
        for m in masks:
            mm = m
            while mm:
                b = mm & -mm
                deg[b.bit_length() - 1] += 1
                mm ^= b
    order = sorted(range(U), key=lambda e: deg[e])
    newbit = [0] * U
    for i, e in enumerate(order):
        newbit[e] = 1 << i
    if SCORE:
        w = [4096 // deg[e] for e in range(U)]
        scored = []
        for m in masks:
            nm = 0
            sc = 0
            mm = m
            while mm:
                b = mm & -mm
                e = b.bit_length() - 1
                nm |= newbit[e]
                sc += w[e]
                mm ^= b
            scored.append((sc, nm))
        scored.sort(reverse=True)
        masks = [nm for sc, nm in scored]
    else:
        nmasks = []
        for m in masks:
            nm = 0
            mm = m
            while mm:
                b = mm & -mm
                nm |= newbit[b.bit_length() - 1]
                mm ^= b
            nmasks.append(nm)
        masks = nmasks
    # elem_opts[e]: complements ~m of subsets covering e, best first;
    # child uncovered set is u & cm, and cm covers v iff not v & cm.
    # SWAR ind[e] (1 in field i iff mask i covers e) is built in the
    # same pass; field width from max mask size sp1, since any gain
    # |(m & u)| <= |m| <= sp1 < 2**(width-1) (guard bit on top).
    elem_opts = [[] for _ in range(U)]
    conflict = [0] * U  # union of subsets covering e (packing conflicts)
    ind = width = None
    if CFG['gain']:
        sp1_pre = max(m.bit_count() for m in masks)
        width = sp1_pre.bit_length() + 1
        ind = [0] * U
        for i, m in enumerate(masks):
            bit = 1 << (width * i)
            cm = ~m
            mm = m
            while mm:
                b = mm & -mm
                e = b.bit_length() - 1
                elem_opts[e].append(cm)
                conflict[e] |= m
                ind[e] |= bit
                mm ^= b
    else:
        for m in masks:
            cm = ~m
            mm = m
            while mm:
                b = mm & -mm
                e = b.bit_length() - 1
                elem_opts[e].append(cm)
                conflict[e] |= m
                mm ^= b
    elem_opts = [tuple(o) for o in elem_opts]
    # ---- component splitting: closure of element 0 under conflict sets
    if COMP and U > 1:
        comp = conflict[0]
        frontier = comp
        seen = 1
        while frontier:
            b = frontier & -frontier
            e = b.bit_length() - 1
            frontier ^= b
            if seen >> e & 1:
                continue
            seen |= b
            new = conflict[e] & ~comp
            if new:
                comp |= new
                frontier |= new
        if comp != full:
            rest = full & ~comp
            U1, s1 = compact([m for m in masks if m & comp], comp)
            U2, s2 = compact([m for m in masks if m & rest], rest)
            a = solve_instance(U1, s1)
            if a < 0:
                return -1
            b_ = solve_instance(U2, s2)
            if b_ < 0:
                return -1
            return forced + a + b_
    sizes = sorted((m.bit_count() for m in masks), reverse=True)
    sp = [0]  # sp[r]: most elements any r subsets could cover
    for s in sizes:
        sp.append(sp[-1] + s)
    # greedy upper bound (ties broken by score order)
    ub = 0
    u = full
    while u:
        best = 0
        bg = 0
        for m in masks:
            g = (m & u).bit_count()
            if g > bg:
                bg = g
                best = m
        u &= ~best
        ub += 1
    # lower bound: packing number (rarest-first) and size bound
    lb = 0
    x = full
    while x:
        lb += 1
        x &= ~conflict[(x & -x).bit_length() - 1]
    r = 0
    while sp[r] < U:
        r += 1
    if r > lb:
        lb = r
    if lb >= ub:
        return forced + ub
    fail = {}  # uncovered mask -> largest r known infeasible
    sp1 = sp[1]
    sp2 = sp[2] if len(sp) > 2 else 10 ** 9
    sp3 = sp[3] if len(sp) > 3 else 10 ** 9
    nconf = [~c for c in conflict]
    # ---- combo config (read once per instance)
    gain_on = CFG['gain'] and ub - 1 >= CFG['gain_rmin']
    gain_rmin = CFG['gain_rmin']
    gain_first = CFG['gain_first']
    pack_rmax = CFG['pack_rmax']
    gain2 = gain_on and gain_rmin <= 2
    gain3 = gain_on and gain_rmin <= 3
    cp2 = gain_on and gain_rmin <= 2
    cp3 = gain_on and gain_rmin <= 3
    pack2 = pack_rmax >= 2
    pack3 = pack_rmax >= 3
    # SWAR packed gains: field i = |(mask i) & u| for current u;
    # packed(u) = sum of ind[e] over e in u, maintained incrementally
    # down the DFS by subtracting ind_sum[newly covered elements].
    highs = t_ones = None
    packed0 = 0
    cp_cache = {}
    if gain_on:
        ones = ((1 << (width * len(masks))) - 1) // ((1 << width) - 1)
        highs = ones << (width - 1)
        t_ones = [t * ones for t in range(sp1 + 2)]
        packed0 = sum(ind)

    def gain_ok(u, packed, r, us, highs=highs, t_ones=t_ones, sp1=sp1):
        # Sum of the r largest gains |(m & u)| must reach us.
        # cnt_t = #{m: gain >= t} via one SWAR subtraction; the top-r
        # sum is s = sum_t min(r, cnt_t).  Start at t0=ceil(us/r):
        # cnt_t0 >= r proves s >= us at once.  Otherwise cnt_t < r for
        # t >= t0, so the tail sum_{t>=t0} cnt_t is exact; then
        # descend from t0-1 until cnt_t >= r, where s = t*r + tail.
        # Bounds (t-1)*r + acc >= s >= (t-1)*cnt_t + acc decide early.
        ph = packed | highs
        t0 = -(-us // r)
        cnt0 = ((ph - t_ones[t0]) & highs).bit_count()
        if cnt0 >= r:
            return True
        tail = cnt0
        t = t0
        while t < sp1:
            t += 1
            cnt = ((ph - t_ones[t]) & highs).bit_count()
            if not cnt:
                break
            tail += cnt
            if (t0 - 1) * r + tail + (sp1 - t) * cnt < us:
                return False
            if (t0 - 1) * cnt0 + tail >= us:
                return True
        if (t0 - 1) * r + tail < us:
            return False
        if (t0 - 1) * cnt0 + tail >= us:
            return True
        acc = tail
        for t in range(t0 - 1, 0, -1):
            cnt = ((ph - t_ones[t]) & highs).bit_count()
            if cnt >= r:
                return t * r + acc >= us
            acc += cnt
            if (t - 1) * r + acc < us:
                return False
            if (t - 1) * cnt + acc >= us:
                return True
        return acc >= us

    def ind_sum(newly, cp_cache=cp_cache, ind=ind):
        # Cache-miss path for the inlined child_packed lookups:
        # sum of ind[e] over newly covered elements.
        s = 0
        x = newly
        while x:
            b = x & -x
            s += ind[b.bit_length() - 1]
            x ^= b
        cp_cache[newly] = s
        return s

    def cover1(v, nconf=nconf, elem_opts=elem_opts):
        # Can one subset cover v?  Only subsets covering its rarest
        # element (lowest set bit) can.
        e = (v & -v).bit_length() - 1
        if v & nconf[e]:
            return False
        for cm in elem_opts[e]:
            if not v & cm:
                return True
        return False

    def can2(u, us, packed, fail=fail, nconf=nconf, elem_opts=elem_opts,
             sp1=sp1, gain2=gain2, gain_first=gain_first,
             gain_ok=gain_ok, cover1=cover1, pack2=pack2):
        # u nonempty, us <= sp[2]: can 2 subsets cover u?
        if us <= 2:
            return True
        if fail.get(u, -1) >= 2:
            return False
        if gain_first and gain2 and not gain_ok(u, packed, 2, us):
            fail[u] = 2
            return False
        if pack2:
            x = u & nconf[(u & -u).bit_length() - 1]
            if x:
                x &= nconf[(x & -x).bit_length() - 1]
                if x:  # packing of 3 mutually exclusive elements
                    fail[u] = 2
                    return False
        if not gain_first and gain2 and not gain_ok(u, packed, 2, us):
            fail[u] = 2
            return False
        for cm in elem_opts[(u & -u).bit_length() - 1]:
            v = u & cm
            if not v:
                return True
            if v.bit_count() <= sp1 and cover1(v):
                return True
        fail[u] = 2
        return False

    def can3(u, us, packed, fail=fail, nconf=nconf, elem_opts=elem_opts,
             sp2=sp2, gain3=gain3, gain_first=gain_first,
             gain_ok=gain_ok, can2=can2, cp2=cp2, pack3=pack3,
             cache_get=cp_cache.get, ind_sum=ind_sum):
        if us <= 3:
            return True
        if fail.get(u, -1) >= 3:
            return False
        if gain_first and gain3 and not gain_ok(u, packed, 3, us):
            fail[u] = 3
            return False
        if pack3:
            x = u
            c = 0
            while x:
                c += 1
                if c > 3:
                    fail[u] = 3
                    return False
                x &= nconf[(x & -x).bit_length() - 1]
        if not gain_first and gain3 and not gain_ok(u, packed, 3, us):
            fail[u] = 3
            return False
        for cm in elem_opts[(u & -u).bit_length() - 1]:
            v = u & cm
            vs = v.bit_count()
            if vs > sp2:
                continue
            if not v:
                return True
            if cp2:
                newly = u ^ v
                s = cache_get(newly)
                p = packed - (s if s is not None else ind_sum(newly))
            else:
                p = 0
            if can2(v, vs, p):
                return True
        fail[u] = 3
        return False

    def can(u, r, us, packed, fail=fail, nconf=nconf, elem_opts=elem_opts,
            sp=sp, sp3=sp3, gain_on=gain_on, gain_rmin=gain_rmin,
            gain_first=gain_first, gain_ok=gain_ok, cover1=cover1,
            can2=can2, can3=can3, cp3=cp3, pack_rmax=pack_rmax,
            cache_get=cp_cache.get, ind_sum=ind_sum):
        # u nonempty, us = |u| <= sp[r]: can r subsets cover u?
        # Children are size-pruned in the parent, so no size check here.
        if r >= us:
            return True
        if r == 1:
            return cover1(u)
        if r == 2:
            return can2(u, us, packed)
        if fail.get(u, -1) >= r:
            return False
        if gain_first and r > 3 and gain_on and r >= gain_rmin and \
                not gain_ok(u, packed, r, us):
            fail[u] = r
            return False
        # packing bound: mutually exclusive elements need distinct sets
        if r <= pack_rmax:
            x = u
            c = 0
            while x:
                c += 1
                if c > r:
                    fail[u] = r
                    return False
                x &= nconf[(x & -x).bit_length() - 1]
        if r == 3:
            return can3(u, us, packed)
        if not gain_first and gain_on and r >= gain_rmin and \
                not gain_ok(u, packed, r, us):
            fail[u] = r
            return False
        opts = elem_opts[(u & -u).bit_length() - 1]
        if r == 4:
            for cm in opts:
                v = u & cm
                vs = v.bit_count()
                if vs > sp3:
                    continue
                if not v:
                    return True
                if cp3:
                    newly = u ^ v
                    s = cache_get(newly)
                    p = packed - (s if s is not None else ind_sum(newly))
                else:
                    p = 0
                if can3(v, vs, p):
                    return True
            fail[u] = 4
            return False
        spr = sp[r - 1]
        cp = gain_on and r - 1 >= gain_rmin
        for cm in opts:
            v = u & cm
            vs = v.bit_count()
            if vs > spr:
                continue
            if not v:
                return True
            if cp:
                newly = u ^ v
                s = cache_get(newly)
                p = packed - (s if s is not None else ind_sum(newly))
            else:
                p = 0
            if can(v, r - 1, vs, p):
                return True
        fail[u] = r
        return False

    for r in range(lb, ub):
        if can(full, r, U, packed0):
            return forced + r
    return forced + ub


BIT = [1 << i for i in range(64)]


def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    out = []
    pos = 1
    n = len(nums)
    bit = BIT
    append = out.append
    for _ in range(nums[0]):
        if pos >= n:
            break
        U = nums[pos]
        M = nums[pos + 1]
        pos += 2
        masks = []
        for _ in range(M):
            k = nums[pos]
            pos += 1
            m = 0
            for j in range(pos, pos + k):
                m |= bit[nums[j]]
            pos += k
            masks.append(m)
        append(str(solve_instance(U, masks)))
    return "\n".join(out) + "\n"


def main():
    inp = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    if os.path.isdir(inp):
        names = os.listdir(inp)
        if names:
            name = names[0]
            with open(os.path.join(inp, name), "rb") as f:
                data = f.read()
            result = solve(data)
            out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
            os.makedirs(out_dir, exist_ok=True)
            out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
            with open(os.path.join(out_dir, out_name), "w") as f:
                f.write(result)
            return
    data = sys.stdin.buffer.read()
    sys.stdout.write(solve(data))


if __name__ == "__main__":
    main()
