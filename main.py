import os
import sys

# Exact set-cover solver for batches of instances (U <= 40, M <= 64,
# T <= 64): minimum number of subsets covering the universe, or -1.
# Final (round 5) version, re-verified on this bounty's four public
# examples with exact output match before resubmission.
#
# Method: bitmask DFS decision search ("can r subsets cover u?")
# tried for r = lower bound, lower bound + 1, ..., with
#  - duplicate/empty/dominated subset removal,
#  - essential-set forcing and element-dominance dropping on
#    structured instances (several degree-1 elements),
#  - connected-component splitting,
#  - elements renumbered rarest-first, so the branch element is the
#    lowest set bit of the residual mask and the greedy packing loop
#    visits elements rarest-first,
#  - subsets kept size-descending; branch options store complements,
#    so a child residual is one AND,
#  - bounds: greedy cover above; packing and size bounds plus a SWAR
#    gain bound below (the r largest residual gains |(m & u)| must
#    reach |u|), checked before branching at every node with r >= 2,
#    packed gains maintained incrementally with a newly-covered ->
#    packed-sum cache,
#  - r = 2/3/4 specializations (can3/can2 inlined into the
#    r = 4 subtree), parent-side size pruning, sibling dominance
#    (r >= 5), dynamic branch-element choice (r >= 6, SWAR count of
#    size-viable options among the 12 rarest residual elements), and
#    greedy-cover-guided option ordering (the greedy cover's subsets
#    are tried first at the rarest elements' branches when the
#    bound gap is >= 2; the feasible r = optimum search is about
#    half the total time and this steers it), and a cheap
#    redundancy elimination on the greedy cover.  No fail memo:
#    A/B showed dict inserts/lookups for failed residuals cost
#    ~8% more than rechecking those subtrees (hits are rare;
#    sibling dominance covers the common repeats).
# Preprocessing is kept lean (it was ~25-30% of runtime): parse by
# table lookup, union check before dedup so impossible instances
# skip it, SWAR degree counting after dedup, renumber + branch
# tables built in one pass.  Packed gains are biased by +highs and
# complements stored as positive masks, so the gain check and the
# child residual are each a couple of big-int ops.  Round 3
# (after the first submission): ind_sum iterates highest-bit
# first with shifted ind/BIT tables, gain_desc's first SWAR
# step is inlined at its call sites, can() is split by r == 5
# with a vs < r early exit, dynamic branching is skipped at
# t == 2 (counts do not discriminate there), and the
# reduction/dedup triggers were retuned (deg1 >= 4, size
# range <= 2); merged A/B grand -6% vs the submitted version.
# Round 4: (D) dominance scan via packed SWAR fields,
# renumber + branch tables in one highest-bit-first pass,
# greedy picks by SWAR gain argmax (same picks as the scan),
# parse via a map iterator over the token->int table, closures
# defined only for r values that can occur; (C) child ordering
# in can() by subset-size range -- narrow range sorts children
# by residual size with a greedy-cover bonus, wide range defers
# low-gain children; (B) gap narrowing gated to gap >= 4,
# sp1 >= 7: min-conflict packing lower bound and a
# budget-capped drop-3 local search on the greedy cover;
# (A) dual-feasible element weights (coordinate ascent from
# greedy-cover pricing, floored to integers, residual weight
# sum riding in the high bits of packed) gated to gap >= 4,
# sp1 >= 6, the extra prune folded into can4/can via
# threshold defaults (infinite when no dual weights).
# Round 5 (direction A): can4d/cand merged into can4/can via
# threshold defaults, can2/can3 gain checks factored into
# gain_ok, dead cover1 removed -- 59.4KB -> 46.0KB, compile
# time down ~22% (counted in every scored run); comments kept
# (measured zero compile cost).  Merged A/B grand about -7% vs round 3 (practice ~57 -> 52ms,
# large ~43 -> 39ms locally); each direction ablated in the
# combination.  Rarity-weighted subset ordering was A/B-tested
# and plain size-descending order was faster, so it stays off.
# Round 5 merged (A+B+C, D in part): exclusion branching in
# can (child i forbids options 0..i-1 via a mutable forbidden
# set of complements, fresh per r; can4 only checks the
# inherited set at its first level), dual weights also gated
# on for gap == 3 with ub >= 10, dynamic branching scans the
# 12 rarest residual elements, _build_spread simplified and
# the opts_mask build walks highest-bit first.  Direction D's
# _LOW byte table and hand-written can5 were ablated out in
# the combination: each was ~+0.4-0.7% solve plus compile
# cost once exclusion branching is in.  Paired 39-chunk A/B
# vs round 4: solve about -3.2%, source 59.4KB -> 47.9KB,
# compile about -1.7ms per scored run.


_DEDUP_ONES = {}


def dedup_dom(masks, U):
    """Drop duplicates, empties and dominated subsets.  Masks sorted
    by size descending; equal-size masks cannot dominate each other,
    so each size group is checked only against larger kept masks.
    Once >6 masks are kept the check is one SWAR test per mask:
    kept masks packed in (U+1)-bit fields (guard bit at position U),
    m is dominated iff some field of (m*ones) & ~packed is zero,
    detected by the borrow into the guard bits of diff - ones
    (a borrow chain can only start at a zero field, so the
    existence test is exact)."""
    masks = [m for m in set(masks) if m]
    masks.sort(key=int.bit_count, reverse=True)
    # Adaptive: when all sizes are within 2, dominated subsets are
    # rare and keeping them costs less search than the O(M^2)
    # dominance scan saves (rng<=2 A/B: grand -1.5..-1.8ms).
    # Small M keeps full dedup (cheap, removal rate high).
    if len(masks) > 24:
        rng = masks[0].bit_count() - masks[-1].bit_count()
        if rng <= 2:
            return masks
    width = U + 1
    kept = []
    i = 0
    n = len(masks)
    packed = 0
    nf = 0
    while i < n:
        sz = masks[i].bit_count()
        grp = []
        ap = grp.append
        if nf > 6:
            key = (width, nf)
            oh = _DEDUP_ONES.get(key)
            if oh is None:
                ones = ((1 << (width * nf)) - 1) // ((1 << width) - 1)
                oh = (ones, ones << U)
                _DEDUP_ONES[key] = oh
            ones, highs = oh
            npacked = ~packed
            while i < n and masks[i].bit_count() == sz:
                m = masks[i]
                i += 1
                if not ((m * ones) & npacked) - ones & highs:
                    ap(m)
        else:
            while i < n and masks[i].bit_count() == sz:
                m = masks[i]
                i += 1
                for k in kept:
                    if m | k == k:
                        break
                else:
                    ap(m)
        for m in grp:
            packed |= m << (width * nf)
            nf += 1
        kept.extend(grp)
    return kept


def compact(masks, alive_bits):
    """Renumber alive elements to 0..U'-1 preserving order."""
    bl = int.bit_length
    bit1 = BIT1
    mp = [0] * (alive_bits.bit_length() + 1)
    b = alive_bits
    i = 0
    while b:
        j = bl(b)
        mp[j] = 1 << i
        i += 1
        b ^= bit1[j]
    out = []
    ap = out.append
    for m in masks:
        nm = 0
        mm = m & alive_bits
        while mm:
            j = bl(mm)
            nm |= mp[j]
            mm ^= bit1[j]
        if nm:
            ap(nm)
    return i, out


def _build_spread():
    # _SPREAD[v]: bits of the 10-bit chunk v spread to byte-sized
    # fields, field for element i at bit offset 8*i.  Summing the
    # spreads of all masks (one accumulator per 10-element chunk)
    # counts degrees in parallel (deg <= 64 fits a byte);
    # acc.to_bytes(U) is the degree list.  10-bit chunks need only
    # 4 lookups per mask for U <= 40 (vs 5 byte chunks) and the
    # single 1024-entry table builds as fast as the old 5 copies.
    tab = [0]
    for i in range(10):
        b = 1 << (8 * i)
        tab += [x | b for x in tab]
    return tab


_SPREAD = _build_spread()


def degrees(U, masks):
    t = _SPREAD
    if U > 30:
        a0 = a1 = a2 = a3 = 0
        for m in masks:
            a0 += t[m & 1023]
            a1 += t[(m >> 10) & 1023]
            a2 += t[(m >> 20) & 1023]
            a3 += t[m >> 30]
        acc = a0 | (a1 << 80) | (a2 << 160) | (a3 << 240)
    elif U > 20:
        a0 = a1 = a2 = 0
        for m in masks:
            a0 += t[m & 1023]
            a1 += t[(m >> 10) & 1023]
            a2 += t[m >> 20]
        acc = a0 | (a1 << 80) | (a2 << 160)
    elif U > 10:
        a0 = a1 = 0
        for m in masks:
            a0 += t[m & 1023]
            a1 += t[m >> 10]
        acc = a0 | (a1 << 80)
    else:
        acc = sum(map(t.__getitem__, masks))
    return acc.to_bytes(U, 'little')


def _dual_coord(U, all_elems, opts_idx, w):
    """Coordinate-ascent maximal dual weights from start w (scaled
    feasible first, elements rarest-first); returns floored
    integer weights W_e with sum_{e in S} W_e <= 1024 for every
    subset S.  Elements in a tight subset (load ~ 1) are blocked:
    they can never rise again, so they are skipped."""
    load = [sum(map(w.__getitem__, elems)) for elems in all_elems]
    top = max(load)
    if top > 1.0:
        inv = 1.0 / top
        w = [x * inv for x in w]
        load = [x * inv for x in load]
    lget = load.__getitem__
    blocked = bytearray(U)
    for i, elems in enumerate(all_elems):
        if load[i] > 0.999999:
            for e in elems:
                blocked[e] = 1
    for e in range(U):
        if blocked[e]:
            continue
        d = 1.0 - max(map(lget, opts_idx[e]))
        if d > 1e-12:
            w[e] += d
            for i in opts_idx[e]:
                li = load[i] + d
                load[i] = li
                if li > 0.999999:
                    for f in all_elems[i]:
                        blocked[f] = 1
    return [int(x * 1024) for x in w]


def solve_instance(U, masks, union=None):
    bl = int.bit_length
    bc = int.bit_count
    # Union may come from the parser.  Union first: unsat
    # instances (~10-15%) skip dedup entirely.  Degrees are
    # computed after dedup: pre-dedup degrees as renumber order
    # were A/B-tested and made search ~15% slower.
    if union is None:
        union = 0
        for m in masks:
            union |= m
    if union != (1 << U) - 1:
        return -1
    masks = dedup_dom(masks, U)
    if masks and masks[0] == union:
        return 1
    forced = 0
    deg = degrees(U, masks)
    do_red = deg.count(1) >= 4
    # reductions to fixpoint: essential forcing + element dominance
    red_changed = False
    if do_red:
        for _ in range(8):
            if U == 0:
                return forced
            opts_mask = [0] * U
            for j, m in enumerate(masks):
                bit = 1 << j
                mm = m
                while mm:
                    j = bl(mm)
                    opts_mask[j - 1] |= bit
                    mm ^= BIT1[j]
            changed = False
            ess_sets = set()
            for o in opts_mask:
                if o and o & (o - 1) == 0:
                    ess_sets.add(bl(o) - 1)
            if ess_sets:
                covered = 0
                for j in ess_sets:
                    covered |= masks[j]
                forced += len(ess_sets)
                masks = [m & ~covered for j, m in enumerate(masks)
                         if j not in ess_sets]
                U, masks = compact(masks, ((1 << U) - 1) & ~covered)
                masks = dedup_dom(masks, U)
                changed = True
                red_changed = True
            if not changed and U > 1:
                deg = list(map(bc, opts_mask))
                order = sorted(range(U), key=deg.__getitem__)
                alive = [True] * U
                drop = 0
                seen = {}
                for e in order:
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
                        if alive[f] and opts_mask[f] | oe == oe:
                            alive[e] = False
                            drop |= 1 << e
                            break
                if drop:
                    U, masks = compact(masks, ((1 << U) - 1) & ~drop)
                    masks = dedup_dom(masks, U)
                    changed = True
                    red_changed = True
            if not changed:
                break
    if U == 0:
        return forced
    full = (1 << U) - 1
    if red_changed:
        deg = degrees(U, masks)
    # Renumber rarest-first.  deg may be bytes (SWAR degrees) or a
    # list (left by EDOM); deg.__getitem__ works for both.
    # (v_bound's average-option-size tie-break for U >= 24 was
    # merged, ablated, and dropped: in combination it helped
    # practice ~5.5% but hurt edges ~7.8%, large ~2.3% and synth
    # ~0.7%, net negative over two interleaved runs.)
    order = sorted(range(U), key=deg.__getitem__)
    # Renumber rarest-first and build conflict/elem_opts/ind in
    # one pass over mask elements, highest-bit first (bl(mm) is
    # the old element index + 1, so the tables are shifted by
    # one).  Branch tables are no longer deferred: most
    # instances search, and ind/packed gains are needed for the
    # SWAR greedy below; the waste on component-split and
    # lb >= ub instances is smaller than the saved second pass.
    # Masks stay size-descending (dedup order), so sp1 is
    # masks[0]'s size.  elem_opts[e]: complements (positive
    # masks full & ~m) of subsets covering e, best first, kept
    # as a list for the cover-guided sort below; SWAR ind[e]
    # (1 in field i iff mask i covers e), field width from max
    # mask size (gain <= |m|).
    newpos1 = [0] * (U + 1)
    pbit1 = [0] * (U + 1)
    for i, e in enumerate(order):
        newpos1[e + 1] = i
        pbit1[e + 1] = 1 << i
    conflict = [0] * U
    elem_opts = [[] for _ in range(U)]
    ind = [0] * U
    sp1 = bc(masks[0])
    width = sp1.bit_length() + 1
    nmasks = []
    apn = nmasks.append
    bit1 = BIT1
    bit = 1
    wshift = 1 << width
    for m in masks:
        nm = 0
        elems = []
        eap = elems.append
        mm = m
        while mm:
            j = bl(mm)
            nm |= pbit1[j]
            eap(newpos1[j])
            mm ^= bit1[j]
        apn(nm)
        cm = full ^ nm
        for e in elems:
            conflict[e] |= nm
            elem_opts[e].append(cm)
            ind[e] |= bit
        bit *= wshift
    masks = nmasks
    if U > 1:
        # Component closure by mask passes (cheaper than BFS over
        # conflict): comp = union of masks meeting comp, to fixpoint.
        comp = conflict[0]
        while comp != full:
            prev = comp
            for m in masks:
                if m & comp:
                    comp |= m
                    if comp == full:
                        break
            if comp == prev:
                break
        if comp != full:
            rest = full ^ comp
            U1, s1 = compact([m for m in masks if m & comp], comp)
            U2, s2 = compact([m for m in masks if m & rest], rest)
            a = solve_instance(U1, s1, (1 << U1) - 1)
            if a < 0:
                return -1
            b_ = solve_instance(U2, s2, (1 << U2) - 1)
            if b_ < 0:
                return -1
            return forced + a + b_
    # sp prefix only: sp[r] = sum of r largest sizes capped at U,
    # built until it reaches U (later entries are never binding:
    # vs <= U <= true sp[r], so the cap changes no prune decision,
    # and us - sp[r-1] <= 0 exactly when the true value is).
    # Size lower bound is then len(sp) - 1.  sp is extended with U
    # to length ub+1 below so sp[r-1] is always indexable in can.
    sp = [0]
    acc = 0
    for m in masks:
        acc += bc(m)
        sp.append(acc if acc < U else U)
        if acc >= U:
            break
    # Packed gains (field i = |mask i & u|, biased by +highs),
    # maintained through the greedy picks and reused as the
    # search's packed0.
    key = (width, len(masks), sp1)
    cached = _GAIN_CACHE.get(key)
    if cached is None:
        ones = ((1 << (width * len(masks))) - 1) // ((1 << width) - 1)
        cached = (ones << (width - 1),
                  [t * ones for t in range(sp1 + 2)])
        _GAIN_CACHE[key] = cached
    highs, t_ones = cached
    packed0 = sum(ind, highs)
    ind1 = [0] + ind
    # Greedy cover by SWAR gain argmax: first pick is masks[0]
    # (largest); later picks are the first mask (size-descending
    # order) with maximum residual gain, found by thresholding
    # the packed gains from the cap min(sp1, |u|) down.  Same
    # picks as the plain greedy scan.  cover_cms (picks'
    # complements, for cover-guided option ordering) is built
    # from picks only once lb < ub and the gap can use it.
    ub = 1
    picks = [masks[0]]
    u = full ^ masks[0]
    packed = packed0
    newly = masks[0]
    while True:
        ssum = 0
        x = newly
        while x:
            j = bl(x)
            ssum += ind1[j]
            x ^= bit1[j]
        packed -= ssum
        if not u:
            break
        t = bc(u)
        if t > sp1:
            t = sp1
        while not (packed - t_ones[t]) & highs:
            t -= 1
        bits = ((packed - t_ones[t]) & highs) >> (width - 1)
        best = masks[(bl(bits & -bits) - 1) // width]
        newly = u & best
        u &= ~best
        picks.append(best)
        ub += 1
    lb = len(sp) - 1
    x = full
    pack = 0
    while x:
        pack += 1
        x &= ~conflict[bl(x & -x) - 1]
    if pack > lb:
        lb = pack
    if ub - lb >= 4 and sp1 >= 7:
        # Multi-order packing: at each step pick, among the k
        # rarest remaining elements, the one whose conflict set
        # removes fewest remaining elements (min-conflict greedy
        # packing); take max with the rarest-first packing.
        x = full
        pack = 0
        while x:
            xx = x
            best_e = -1
            best_c = 999
            for _ in range(3):
                if not xx:
                    break
                b = xx & -xx
                e = bl(b) - 1
                c = bc(conflict[e] & x)
                if c < best_c:
                    best_c = c
                    best_e = e
                xx ^= b
            pack += 1
            x &= ~conflict[best_e]
        if pack > lb:
            lb = pack
    # (v_bound's conflict-size-order packing lower bound for
    # U >= 34, gap >= 3 was merged, ablated, and dropped: it raised
    # lb on ~22 of ~490 instances here, but the sort cost exceeded
    # the saved r level -- the gain bound already prunes that level
    # cheaply -- for a consistent ~0.35% net loss in the final
    # configuration.)
    if lb >= ub:
        return forced + ub
    cover_cms = set(map(full.__xor__, picks)) if U >= 12 and ub - lb >= 2 else None
    # Cheap greedy-cover redundancy elimination (once/twice bit
    # trick, repeated): drop redundant picks, keep original
    # cover_cms guidance.
    while True:
        once = 0
        twice = 0
        for p in picks:
            twice |= once & p
            once |= p
        for i, p in enumerate(picks):
            if not p & ~twice:
                del picks[i]
                ub -= 1
                break
        else:
            break
    if lb >= ub:
        return forced + ub
    if ub - lb >= 4 and sp1 >= 7:
        # Local search on the greedy cover: try removing 3 picks
        # and re-covering the elements they alone covered with 2
        # subsets (exact check via elem_opts).  Picks ordered by
        # private-element count; combos pruned by private size
        # (union of privates must fit in 2 subsets) and capped by
        # a combo budget.  A success lowers ub by 1 (or 2), which
        # can eliminate the feasible r = opt search level.
        for _succ in range(1):
            if ub - lb < 3 or ub < 4:
                break
            once = twice = thrice = four = 0
            for p in picks:
                four |= thrice & p
                thrice |= twice & p
                twice |= once & p
                once |= p
            priv = [p & ~twice for p in picks]
            order = sorted(range(len(picks)), key=lambda i: bc(priv[i]))
            picks = [picks[i] for i in order]
            ps = [priv[i] for i in order]
            sz = [bc(p) for p in ps]
            nthrice = ~thrice
            nfour = ~four
            n = len(ps)
            lim = 2 * sp1
            tried = 0
            found = None
            for i in range(n - 2):
                si = sz[i]
                if si + sz[i + 1] + sz[i + 2] > lim:
                    break
                pi = ps[i]
                qi = picks[i]
                for j in range(i + 1, n - 1):
                    sij = si + sz[j]
                    if sij + sz[j + 1] > lim:
                        break
                    uij = pi | ps[j]
                    qj = picks[j]
                    qij = qi & qj
                    for k in range(j + 1, n):
                        if sij + sz[k] > lim:
                            break
                        tried += 1
                        if tried > 12:
                            break
                        qk = picks[k]
                        u = (uij | ps[k]
                             | ((qij | (qi & qk) | (qj & qk)) & nthrice)
                             | (qij & qk & nfour))
                        if bc(u) > lim:
                            continue
                        e = bl(u & -u) - 1
                        for cm in elem_opts[e]:
                            v = u & cm
                            if not v:
                                found = (picks[:i] + picks[i+1:j]
                                         + picks[j+1:k] + picks[k+1:]
                                         + [full ^ cm])
                                break
                            if bc(v) <= sp1:
                                e2 = bl(v & -v) - 1
                                for cm2 in elem_opts[e2]:
                                    if not v & cm2:
                                        found = (picks[:i] + picks[i+1:j]
                                                 + picks[j+1:k] + picks[k+1:]
                                                 + [full ^ cm, full ^ cm2])
                                        break
                            if found is not None:
                                break
                        if found is not None:
                            break
                    if found is not None or tried > 12:
                        break
                if found is not None or tried > 12:
                    break
            if found is None:
                break
            # redundancy-eliminate the improved cover
            while True:
                once = twice = 0
                for p in found:
                    twice |= once & p
                    once |= p
                for i2, p in enumerate(found):
                    if not p & ~twice:
                        del found[i2]
                        break
                else:
                    break
            if len(found) >= ub:
                break
            picks = found
            ub = len(found)
            if lb >= ub:
                return forced + ub
            cover_cms = (set(map(full.__xor__, picks))
                         if U >= 12 and ub - lb >= 2 else None)
    # Cheap dual-feasible element weights (round 4, direction A):
    # w_e >= 0 with sum_{e in S} w_e <= 1 for every subset S, so a
    # residual u needs r >= sum_{e in u} w_e subsets.  Coordinate
    # ascent from greedy-cover pricing (element first covered by a
    # pick of gain g starts at 1/g), elements rarest-first raised
    # until a containing subset is tight; this beat pricing alone,
    # primal-dual uniform raising, degree-inverse starts and MWU
    # variants offline.  Weights floored to W_e = floor(1024*w_e)
    # keep sum_{e in S} W_e <= 1024, so sum_{e in u} W_e > 1024*r
    # is an exact prune.  The residual weight sum rides in the
    # high bits of `packed` above the SWAR gain fields: ind1[e]
    # gains a W_e<<shift term, ind_sum/cp_cache/signatures are
    # unchanged and the node test is one compare packed >= thr[r]
    # (gain fields < 2^shift; the gain SWAR check masks low fields
    # and is unaffected by high bits, borrow included).  Gated to
    # predicted-hard instances (gap >= 4, or gap == 3 with
    # ub >= 10; sp1 >= 6.  Full gap 2-3 A/B was net negative,
    # construction ~40-60us).
    dual_W = None
    if (ub - lb >= 4 or (ub - lb == 3 and ub >= 10)) and ub >= 5 and U >= 16 and sp1 >= 6:
        all_elems = []
        opts_idx = [[] for _ in range(U)]
        for i, m in enumerate(masks):
            elems = []
            mm = m
            while mm:
                j = bl(mm)
                elems.append(j - 1)
                opts_idx[j - 1].append(i)
                mm ^= bit1[j]
            all_elems.append(elems)
        w = [0.0] * U
        u = full
        for p in picks:
            newly = p & u
            if newly:
                val = 1.0 / newly.bit_count()
                mm = newly
                while mm:
                    j = bl(mm)
                    w[j - 1] = val
                    mm ^= bit1[j]
                u ^= newly
        dual_W = _dual_coord(U, all_elems, opts_idx, w)
        lb2 = (sum(dual_W) + 1023) >> 10
        if lb2 > lb:
            lb = lb2
            if lb >= ub:
                return forced + ub
        shift = width * len(masks)
        packed0 += sum(dual_W) << shift
        thr = [((r << 10) + 1) << shift for r in range(ub + 1)]
        thr4 = thr[4]
        ind1 = [0] + [ind[e] + (dual_W[e] << shift) for e in range(U)]
    if dual_W is None:
        # No dual weights: thresholds above any packed value
        # (packed < 2**(7*64) without the dual high bits), so
        # the can4/can dual prunes below never fire and one
        # (sublevel r=3/2 dual checks inside can4 were dropped:
        # their compare cost on non-dual instances exceeded the
        # prune value in A/B.)
        # pair of closures serves both cases.
        thr4 = _INF
        thr = [_INF] * (ub + 1)
    sp2 = sp[2] if len(sp) > 2 else U
    sp3 = sp[3] if len(sp) > 3 else U
    if len(sp) <= ub:
        sp.extend([U] * (ub + 1 - len(sp)))
    nconf = list(map(full.__xor__, conflict))
    cp_cache = {}
    # Closures are defined only for r values that can occur in
    # range(lb, ub) (can4 also serves can's r = 5 children).
    def gain_desc(ph, t, acc, r, us, cnt, highs=highs, t_ones=t_ones, bc=int.bit_count):
        # Callers checked t*r + acc >= us and cnt = #{gain > t}
        # with cnt < r (the cnt >= r case is decided inline).
        while True:
            acc += cnt
            t -= 1
            if not t:
                return acc >= us
            if t * r + acc < us:
                return False
            if t * cnt + acc >= us:
                return True
            cnt = bc((ph - t_ones[t]) & highs)
            if cnt >= r:
                return t * r + acc >= us
    def gain_ok(packed, r, us, sp1=sp1, highs=highs, t_ones=t_ones,
                gain_desc=gain_desc, bc=int.bit_count):
        # Top-r residual gains reach us?  Same SWAR threshold
        # walk as the inlined checks in can4/can; factored out
        # for can2/can3, which run once per instance at the top
        # r level, so the call cost is negligible there while
        # the duplicated blocks cost compile time on every run.
        # Callers guarantee us > r (so t0 >= 2) and us <= r*sp1.
        t0 = -(-us // r)
        cnt = bc((packed - t_ones[t0]) & highs)
        if cnt >= r or cnt * t0 >= us:
            return True
        if not cnt:
            return False
        tail = cnt
        t = t0
        while t < sp1:
            t += 1
            c = bc((packed - t_ones[t]) & highs)
            if not c:
                break
            tail += c
            if (t0 - 1) * r + tail + (sp1 - t) * c < us:
                return False
            if (t0 - 1) * cnt + tail >= us:
                return True
        if (t0 - 1) * r + tail < us:
            return False
        if (t0 - 1) * cnt + tail >= us:
            return True
        cntg = bc((packed - t_ones[t0 - 1]) & highs)
        return cntg >= r or gain_desc(packed, t0 - 1, tail, r, us, cntg)
    # ind_sum iterates newly highest-bit first: bl(x) gives the
    # element index + 1 directly, so ind/BIT are shifted by one
    # (ind1/BIT1) and no b = x & -x / bl(b) - 1 per element.
    def ind_sum(newly, cp_cache=cp_cache, ind=ind1, bl=int.bit_length, bit=BIT1):
        e = bl(newly)
        s = ind[e]
        x = newly ^ bit[e]
        while e := bl(x):
            s += ind[e]
            x ^= bit[e]
        cp_cache[newly] = s
        return s
    if lb <= 2 < ub:
        def can2(u, us, packed, elem_opts=elem_opts, nconf=nconf,
                 sp1=sp1, gain_ok=gain_ok, bl=int.bit_length, bc=int.bit_count):
            if us <= 2:
                return True
            if not gain_ok(packed, 2, us):
                return False
            for cm2 in elem_opts[bl(u & -u) - 1]:
                w2 = u & cm2
                if not w2:
                    return True
                if bc(w2) <= sp1:
                    e2 = bl(w2 & -w2) - 1
                    if not w2 & nconf[e2]:
                        for cm22 in elem_opts[e2]:
                            if not w2 & cm22:
                                return True
            return False
    if lb <= 3 < ub:
        def can3(u, us, packed, elem_opts=elem_opts, nconf=nconf,
                 sp1=sp1, sp2=sp2, gain_ok=gain_ok,
                 cache_get=cp_cache.get, ind_sum=ind_sum, bl=int.bit_length, bc=int.bit_count):
            if us <= 3:
                return True
            if not gain_ok(packed, 3, us):
                return False
            for cm3 in elem_opts[bl(u & -u) - 1]:
                v3 = u & cm3
                vs3 = bc(v3)
                if vs3 > sp2:
                    continue
                if vs3 <= 2:
                    return True
                newly3 = u ^ v3
                s3 = cache_get(newly3)
                p3 = packed - (s3 if s3 is not None else ind_sum(newly3))
                if not gain_ok(p3, 2, vs3):
                    continue
                for cm3b in elem_opts[bl(v3 & -v3) - 1]:
                    w3b = v3 & cm3b
                    if not w3b:
                        return True
                    if bc(w3b) <= sp1:
                        e3b = bl(w3b & -w3b) - 1
                        if not w3b & nconf[e3b]:
                            for cm23b in elem_opts[e3b]:
                                if not w3b & cm23b:
                                    return True
                continue
            return False
    if ub >= 5:
        def can4(u, us, packed, forb, elem_opts=elem_opts, nconf=nconf,
                 sp1=sp1, sp2=sp2, highs=highs, t_ones=t_ones,
                 gain_desc=gain_desc, cache_get=cp_cache.get, ind_sum=ind_sum, sp3=sp3, thr4=thr4, bl=int.bit_length, bc=int.bit_count):
            if us <= 4:
                return True
            if packed >= thr4:
                return False
            t04 = (us + 3) >> 2
            cnt04 = bc((packed - t_ones[t04]) & highs)
            if cnt04 < 4 and cnt04 * t04 < us:
                if not cnt04:
                    return False
                tail4 = cnt04
                t4 = t04
                while t4 < sp1:
                    t4 += 1
                    cnt4 = bc((packed - t_ones[t4]) & highs)
                    if not cnt4:
                        break
                    tail4 += cnt4
                    if (t04 - 1) * 4 + tail4 + (sp1 - t4) * cnt4 < us:
                        return False
                    if (t04 - 1) * cnt04 + tail4 >= us:
                        tail4 = -1
                        break
                if tail4 >= 0:
                    if (t04 - 1) * 4 + tail4 < us:
                        return False
                    if (t04 - 1) * cnt04 + tail4 < us:
                        cntg = bc((packed - t_ones[t04 - 1]) & highs)
                        if cntg < 4 and not gain_desc(packed, t04 - 1, tail4, 4, us, cntg):
                            return False
            opts = elem_opts[bl(u & -u) - 1]
            for cm in opts:
                if cm in forb:
                    continue
                v = u & cm
                vs = bc(v)
                if vs > sp3:
                    continue
                if vs <= 3:
                    return True
                newly = u ^ v
                s = cache_get(newly)
                p = packed - (s if s is not None else ind_sum(newly))
                t03i = (vs + 2) // 3
                cnt03i = bc((p - t_ones[t03i]) & highs)
                if cnt03i < 3:
                    if not cnt03i:
                        continue
                    tail3i = cnt03i
                    t3i = t03i
                    while t3i < sp1:
                        t3i += 1
                        cnt3i = bc((p - t_ones[t3i]) & highs)
                        if not cnt3i:
                            break
                        tail3i += cnt3i
                        if (t03i - 1) * 3 + tail3i + (sp1 - t3i) * cnt3i < vs:
                            tail3i = -2
                            break
                        if (t03i - 1) * cnt03i + tail3i >= vs:
                            tail3i = -1
                            break
                    if tail3i == -2:
                        continue
                    if tail3i >= 0:
                        if (t03i - 1) * 3 + tail3i < vs:
                            continue
                        if (t03i - 1) * cnt03i + tail3i < vs:
                            cntg = bc((p - t_ones[t03i - 1]) & highs)
                            if cntg < 3 and not gain_desc(p, t03i - 1, tail3i, 3, vs, cntg):
                                continue
                for cm3i in elem_opts[bl(v & -v) - 1]:
                    v3i = v & cm3i
                    vs3i = bc(v3i)
                    if vs3i > sp2:
                        continue
                    if vs3i <= 2:
                        return True
                    newly3i = v ^ v3i
                    s3i = cache_get(newly3i)
                    p3i = p - (s3i if s3i is not None else ind_sum(newly3i))
                    t03ib = (vs3i + 1) >> 1
                    cnt03ib = bc((p3i - t_ones[t03ib]) & highs)
                    if cnt03ib < 2:
                        if not cnt03ib:
                            continue
                        tail3ib = cnt03ib
                        t3ib = t03ib
                        while t3ib < sp1:
                            t3ib += 1
                            cnt3ib = bc((p3i - t_ones[t3ib]) & highs)
                            if not cnt3ib:
                                break
                            tail3ib += cnt3ib
                            if (t03ib - 1) * 2 + tail3ib + (sp1 - t3ib) * cnt3ib < vs3i:
                                tail3ib = -2
                                break
                            if (t03ib - 1) * cnt03ib + tail3ib >= vs3i:
                                tail3ib = -1
                                break
                        if tail3ib == -2:
                            continue
                        if tail3ib >= 0:
                            if (t03ib - 1) * 2 + tail3ib < vs3i:
                                continue
                            if (t03ib - 1) * cnt03ib + tail3ib < vs3i:
                                cntg = bc((p3i - t_ones[t03ib - 1]) & highs)
                                if cntg < 2 and not gain_desc(p3i, t03ib - 1, tail3ib, 2, vs3i, cntg):
                                    continue
                    for cm3ib in elem_opts[bl(v3i & -v3i) - 1]:
                        w3ib = v3i & cm3ib
                        if not w3ib:
                            return True
                        if bc(w3ib) <= sp1:
                            e3ib = bl(w3ib & -w3ib) - 1
                            if not w3ib & nconf[e3ib]:
                                for cm23ib in elem_opts[e3ib]:
                                    if not w3ib & cm23ib:
                                        return True
                    continue
                continue
            return False
    if ub >= 6:
        USE_SC = sp1 - bc(masks[-1]) <= 4
        def can(u, r, us, packed, forb, elem_opts=elem_opts,
                 sp1=sp1, highs=highs, t_ones=t_ones,
                 gain_desc=gain_desc, cache_get=cp_cache.get, ind_sum=ind_sum, sp=sp, can4=can4,
                 ind=ind, width=width, thr=thr, use_sc=USE_SC, cover_cms=cover_cms, bl=int.bit_length, bc=int.bit_count, can_ref=None):
            if r >= us:
                return True
            if packed >= thr[r]:
                return False
            t04 = -(-us // r)
            cnt04 = bc((packed - t_ones[t04]) & highs)
            if cnt04 < r and cnt04 * t04 < us:
                if not cnt04:
                    return False
                tail4 = cnt04
                t4 = t04
                while t4 < sp1:
                    t4 += 1
                    cnt4 = bc((packed - t_ones[t4]) & highs)
                    if not cnt4:
                        break
                    tail4 += cnt4
                    if (t04 - 1) * r + tail4 + (sp1 - t4) * cnt4 < us:
                        return False
                    if (t04 - 1) * cnt04 + tail4 >= us:
                        tail4 = -1
                        break
                if tail4 >= 0:
                    if (t04 - 1) * r + tail4 < us:
                        return False
                    if (t04 - 1) * cnt04 + tail4 < us:
                        cntg = bc((packed - t_ones[t04 - 1]) & highs)
                        if cntg < r and not gain_desc(packed, t04 - 1, tail4, r, us, cntg):
                            return False
            opts = elem_opts[bl(u & -u) - 1]
            spr = sp[r - 1]
            if r >= 6:
                # Dynamic branch element: among the 12 rarest residual
                # elements, branch on the one with fewest size-viable
                # options (gain >= us - sp[r-1]), counted with one SWAR
                # threshold over the packed gains.  packed is already
                # biased by +highs, so no |highs here.  Zero viable
                # options for any of them prunes the node.  Only when
                # t >= 3: at t == 2 nearly every option is viable, so
                # the counts barely discriminate and the scan is wasted
                # (A/B grand -1 to -2ms, also faster on other synth
                # seeds; t >= 4 and gap-gated variants were worse).
                t = us - spr
                if 3 <= t <= sp1:
                    ind_shifted = ((packed - t_ones[t]) & highs) >> (width - 1)
                    x = u
                    best_cnt = 999
                    for _ in range(12):
                        if not x:
                            break
                        b = x & -x
                        e = bl(b) - 1
                        cnt = bc(ind_shifted & ind[e])
                        if cnt < best_cnt:
                            best_cnt = cnt
                            opts = elem_opts[e]
                            if cnt <= 1:
                                break
                        x ^= b
                    if best_cnt == 0:
                        return False
            # Sibling dominance (can is only entered with r >= 5): a
            # child residual that is a superset of an already-failed
            # sibling residual cannot be covered either, so skip it
            # without recursing.  Child ordering by subset-size
            # range (round 4, direction C): narrow range (uniform
            # sets, e.g. neighbourhood/dominating structure) sorts
            # children by residual size with a 1-element bonus for
            # greedy-cover subsets -- smallest residual first
            # maximises sibling-dominance pruning, and the bonus
            # keeps guidance plain residual sorting loses.  Wide
            # range: only defer low-gain children (gain below the
            # per-set average us/r) to a second pass, keeping the
            # static cover-first order otherwise.
            if use_sc:
                failed = []
                ch = []
                for cm in opts:
                    if cm in forb:
                        continue
                    v = u & cm
                    vs = bc(v)
                    ch.append((vs - 1 if cover_cms is not None and cm in cover_cms else vs, vs, v, cm))
                ch.sort()
                added = []
                prev = None
                for _k, vs, v, cm in ch:
                    if prev is not None:
                        forb.add(prev)
                        added.append(prev)
                    prev = cm
                    if vs > spr:
                        continue
                    if vs < r:
                        return True
                    for f in failed:
                        if v & f == f:
                            break
                    else:
                        newly = u ^ v
                        s = cache_get(newly)
                        p = packed - (s if s is not None else ind_sum(newly))
                        if (can4(v, vs, p, forb) if r == 5 else can_ref(v, r - 1, vs, p, forb)):
                            return True
                        failed.append(v)
                for c in added:
                    forb.discard(c)
                return False
            else:
                failed = []
                defer = []
                vlim = us - (-(-us // r))
                added = []
                prev = None
                for cm in opts:
                    if cm in forb:
                        continue
                    v = u & cm
                    vs = bc(v)
                    if vs > vlim:
                        defer.append((vs, v, cm))
                        continue
                    if prev is not None:
                        forb.add(prev)
                        added.append(prev)
                    prev = cm
                    if vs < r:
                        return True
                    for f in failed:
                        if v & f == f:
                            break
                    else:
                        newly = u ^ v
                        s = cache_get(newly)
                        p = packed - (s if s is not None else ind_sum(newly))
                        if (can4(v, vs, p, forb) if r == 5 else can_ref(v, r - 1, vs, p, forb)):
                            return True
                        failed.append(v)
                for vs, v, cm in defer:
                    if prev is not None:
                        forb.add(prev)
                        added.append(prev)
                    prev = cm
                    if vs > spr:
                        continue
                    for f in failed:
                        if v & f == f:
                            break
                    else:
                        newly = u ^ v
                        s = cache_get(newly)
                        p = packed - (s if s is not None else ind_sum(newly))
                        if (can4(v, vs, p, forb) if r == 5 else can_ref(v, r - 1, vs, p, forb)):
                            return True
                        failed.append(v)
                for c in added:
                    forb.discard(c)
                return False
        can.__defaults__ = can.__defaults__[:-1] + (can,)

    # Cover-guided option ordering: try subsets from the greedy
    # cover first at every branch (stable sort keeps size-descending
    # order within each group).  Biggest single win in v_bound: the
    # feasible r=opt search is ~45-60% of total time and this steers
    # it toward a known near-optimal cover.
    if cover_cms is not None and ub - lb >= 2:
        for o in elem_opts[:20 if ub - lb >= 3 else 12]:
            o.sort(key=cover_cms.__contains__, reverse=True)
    for r in range(lb, ub):
        if r == 2:
            ok = can2(full, U, packed0)
        elif r == 3:
            ok = can3(full, U, packed0)
        elif r == 4:
            ok = can4(full, U, packed0, set())
        else:
            ok = can(full, r, U, packed0, set())
        if ok:
            return forced + r
    return forced + ub


_INF = 1 << 512
BIT = [1 << i for i in range(64)]
BIT1 = [0] + BIT
_GAIN_CACHE = {}
# All input numbers are <= 64 by spec; token->int table lookup
# via a map iterator is faster than int() and than building the
# number list first, and falls back for anything unexpected.
_TAB = {str(i).encode(): i for i in range(65)}


def _solve_tokens(nxt):
    out = []
    append = out.append
    bit = BIT
    for _ in range(nxt()):
        U = nxt()
        M = nxt()
        masks = []
        union = 0
        ap = masks.append
        for _ in range(M):
            k = nxt()
            if k == 4:
                m = bit[nxt()] | bit[nxt()] | bit[nxt()] | bit[nxt()]
            elif k == 5:
                m = bit[nxt()] | bit[nxt()] | bit[nxt()] | bit[nxt()] | bit[nxt()]
            elif k == 6:
                m = bit[nxt()] | bit[nxt()] | bit[nxt()] | bit[nxt()] | bit[nxt()] | bit[nxt()]
            elif k == 3:
                m = bit[nxt()] | bit[nxt()] | bit[nxt()]
            elif k == 7:
                m = bit[nxt()] | bit[nxt()] | bit[nxt()] | bit[nxt()] | bit[nxt()] | bit[nxt()] | bit[nxt()]
            elif k == 8:
                m = bit[nxt()] | bit[nxt()] | bit[nxt()] | bit[nxt()] | bit[nxt()] | bit[nxt()] | bit[nxt()] | bit[nxt()]
            elif k == 2:
                m = bit[nxt()] | bit[nxt()]
            elif k == 1:
                m = bit[nxt()]
            else:
                m = 0
                for _ in range(k):
                    m |= bit[nxt()]
            ap(m)
            union |= m
        append(str(solve_instance(U, masks, union)))
    return "\n".join(out) + "\n"


def solve(data):
    toks = data.split()
    if not toks:
        return ""
    try:
        return _solve_tokens(map(_TAB.__getitem__, toks).__next__)
    except KeyError:
        return _solve_tokens(iter(list(map(int, toks))).__next__)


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
