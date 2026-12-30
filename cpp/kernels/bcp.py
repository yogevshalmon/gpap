"""The two Triton BCP kernels — the only execution path of the engine (packed sum-trick).

BUILD INPUT, NOT RUNTIME CODE: cpp/tools/build_kernels.py AOT-compiles every specialization into
libgpap.so, which then needs libcuda alone. Never import torch here; CI builds with triton alone.

One program per batch row, whose packed row and bitmap row are program-private (no cross-program
races; WAVE's in-row lane races are resolved by atomic return values). Each pops literals off a
trail of newly-TRUE ones — one at a time in scalar, up to W at once in WAVE — and walks their
occurrence lists. Only length>=3 clauses have a packed word, so M here is num_long; length-2
clauses are IMPLICATION EDGES in the binary prefix of each occ segment (payload = the other
literal) propagated by one bitmap push, and units live in the flush cache.

Both row states are single words updated by ONE op whose old value IS the detection logic:
  * PACKED clause word, one per (row, clause): low SHIFT bits = sat_count, the bits above =
    SUM of the non-falsified literal indices modulo their width. An int32 word takes its split
    as the SHIFT argument and an int64 word is split 32|32 (_fields; the engine picks the
    layout, gpap_packed_shift). Every
    removal is exact mod 2^F, so at sat_count==1 the sum field IS the last literal, and one
    falsified literal costs one subtraction st -= 1 + (neg << SHIFT) — the count never borrows,
    the sum wraps off the top. In WAVE that subtraction is a tl.atomic_add whose RETURN gives
    race-free detection: old count==1 means this lane emptied the clause, old count==2 means it
    made it unit and (old_sum - neg) & SUM_MASK is the forced literal.
  * Assignment BITMAP, bit l of (K, ceil(2N/32)) int32 words, where l and l^1 share a word, so
    ONE load answers free/duplicate/contradiction and in WAVE the push is a tl.atomic_or whose
    RETURN deduplicates (old bit l) and detects contradictions (old bit l^1).

Memory ordering under WAVE (the scalar kernels have no atomics and are not touched by this):
  * A row's words belong to its program, so its atomics need atomicity and their return
    values, never ordering against another program: they are `sem="relaxed"`. Triton's default
    (acq_rel) fences every atomic and empties the SM's L1, which also evicts the occurrence
    lists every lane reads (docs/findings/KERNEL_AB_FINDINGS.md, "Relaxed atomics").
  * The fences also ordered the threads of one row against each other, and a barrier does that
    now. Triton runs scalar code in every thread but stores a scalar from thread 0 alone, while
    the lanes each push their own literals: thread 0's seeds and decisions, the lanes' atomics
    and the lanes' trail slots all meet on the same words. `_wave_propagate` holds the
    barriers: one before every wave (seeds and decisions before the pushes onto their words: a
    push that missed a decision's bit would miss a contradiction; trail slots before the lanes
    read them) and one after the last wave (the atomics before whatever reads or rewrites their
    words next: a decision scan, the soft risk, a restore). After a barrier every thread of the
    program sees every write made before it, atomics included; one warp per program makes it
    cheap.
  * Between barriers, one thread loads a word another thread stored in two places. Inside one
    scalar phase (a seed after an earlier seed, the serial scan's next word): one warp's
    accesses to one address, which the hardware keeps in program order; the scalar kernels rely
    on the same throughout. And in the vector scan, whose next chunk may read a word an earlier
    take changed: harmless, since `order` names each variable once and a lane reads only its
    own variable's bits.
  * The queue's job counter is the one atomic rows share. It keeps acq_rel, which costs nothing
    once per job; the barrier after a job's restores is what orders them before the next job.
  * The probe kernel's marks are the one buffer a row reads while other rows write it. A stale
    read is harmless there, but a branch must see one value in every thread
    (`_bcp_probe_kernel` says how).
Remove a barrier and the tests still pass on most runs, while a lost bit gives a wrong answer.
So a change here gets the identity tests run many times over, on more than one GPU.

`_bcp_fixpoint_kernel` seeds a (K,B) decision tensor and BCPs to fixpoint;
`_bcp_trajectory_kernel` runs the whole randomized decide+propagate loop. Contract:
conflict/active flags are exact (fixpoints are confluent) and a non-conflicted row's assignment
and counters are the exact fixpoint, while a CONFLICTED row's partial state is unspecified.
"""
import triton
import triton.language as tl

@triton.jit
def _fields(st_row, SHIFT):
    """The packed word's split, in the word's own type (read off the pointer): the shift, the
    count mask and the sum mask. An int32 word takes its split from SHIFT, an argument read at
    run time, so one binary serves every split. An int64 word is split 32|32 and its build never
    reads SHIFT: these three fold to constants there, and the argument stays so that both
    layouts' kernels take the same list (cpp/tools/build_kernels.py). Marking SHIFT constexpr
    again would need a binary per split."""
    WT = st_row.dtype.element_ty
    BITS: tl.constexpr = WT.primitive_bitwidth
    if BITS == 64:
        sh = tl.cast(32, WT)
    else:
        sh = tl.cast(SHIFT, WT)
    one = tl.cast(1, WT)
    return sh, (one << sh) - 1, (one << (BITS - sh)) - 1


@triton.jit
def _propagate(st_row, ab_row, trail_row, occ_off_ptr, occ_mid_ptr, occ_cls_ptr,
               head, tail, conflict, nops, TRAIL_CAP, SHIFT, use_ptr=None, STAMP=None):
    """Pop literals off the trail and BCP to fixpoint (or conflict) on the packed row. Inlined by
    both kernels; returns the updated (head, tail, conflict, nops). Each occ[lit] segment is
    [BINARY | LONG], split at occ_mid[lit], and a binary entry's payload IS the forced literal —
    the clause (~lit | payload) just lost ~lit — so its whole update is the bitmap push, with no
    clause word. Binaries run first for cheap fail-fast; confluence makes the order
    unobservable on surviving rows. `use_ptr` and `STAMP` are _wave_propagate's."""
    sh, SAT_MASK, SUM_MASK = _fields(st_row, SHIFT)
    while (head < tail) & (conflict == 0):
        lit = tl.load(trail_row + head)
        head += 1
        neg = lit ^ 1
        start = tl.load(occ_off_ptr + lit)
        mid = tl.load(occ_mid_ptr + lit)
        end = tl.load(occ_off_ptr + lit + 1)
        nops += end - start
        o = start
        while (o < mid) & (conflict == 0):          # binary prefix: payload IS the forced lit
            forced = tl.load(occ_cls_ptr + o) & 0x7FFFFFFF     # strip the binary tag bit
            w = tl.load(ab_row + (forced >> 5))
            bit = 1 << (forced & 31)
            if (w & bit) == 0:
                if (w & (1 << ((forced ^ 1) & 31))) != 0:
                    conflict = 1
                elif tail < TRAIL_CAP:
                    tl.store(ab_row + (forced >> 5), w | bit)
                    tl.store(trail_row + tail, forced)
                    tail += 1
                else:
                    conflict = 1        # unreachable: a variable enters the trail once, cap >= N
            o += 1
        o = mid
        while (o < end) & (conflict == 0):          # long suffix: packed clause words
            c = tl.load(occ_cls_ptr + o).to(tl.int64)
            before = tail
            st = tl.load(st_row + c) - 1 - (neg.to(sh.dtype) << sh)
            tl.store(st_row + c, st)
            sat = st & SAT_MASK
            if sat == 0:
                conflict = 1
            elif sat == 1:                          # unit: remaining literal IS the sum field
                forced = ((st >> sh) & SUM_MASK).to(tl.int32)
                w = tl.load(ab_row + (forced >> 5))
                bit = 1 << (forced & 31)
                if (w & bit) == 0:
                    if (w & (1 << ((forced ^ 1) & 31))) != 0:
                        conflict = 1
                    elif tail < TRAIL_CAP:
                        tl.store(ab_row + (forced >> 5), w | bit)
                        tl.store(trail_row + tail, forced)
                        tail += 1
                    else:
                        conflict = 1
            if use_ptr is not None:
                if (STAMP != 0) & ((tail != before) | (conflict != 0)):
                    tl.store(use_ptr + c, STAMP)
            o += 1
    return head, tail, conflict, nops

@triton.jit
def _seg_lookup(cum_v, adj_v, t_v, lanes, W: tl.constexpr):
    """Map each lane's flattened index `t` to (segment, occ offset) for a frontier chunk. `cum_v`
    is the inclusive prefix sum of the segment lengths and `adj_v = s_v - (cum_v - len_v)` the
    per-segment offset correction, so entry `t` of segment `j` is at occ index `adj_j + t`. The
    segment is `#{j: cum_j <= t}`, a branchless lower_bound of log2(W) `tl.gather` probes, each
    one `shfl.sync` — this replaced a WxW compare-reduce that Triton lowered through SHARED
    memory with barriers (docs/findings/WAVE_SHUFFLE_FINDINGS.md). In range by construction: an
    active lane has `t < T <= cum_{f-1}`, so every probe index is `<= W-2`; inactive lanes
    saturate at `W-1`, masked off by every caller. W must be a power of two."""
    seg_v = lanes * 0
    step = W // 2
    while step >= 1:
        # `step` is a constexpr but triton still emits this loop; MLIR/LLVM unroll the constant
        # trip count, which is what makes the schedule log2(W) shuffles with no shared memory.
        # An optimizer outcome: if W or this body changes, re-check the PTX.
        probe_v = tl.gather(cum_v, seg_v + (step - 1), 0)
        seg_v += tl.where(probe_v <= t_v, step, 0)
        step //= 2
    return seg_v, t_v + tl.gather(adj_v, seg_v, 0)

@triton.jit
def _wave_propagate(st_row, ab_row, trail_row, occ_off_ptr, occ_mid_ptr, occ_cls_ptr,
                    head, tail, conflict, nops, TRAIL_CAP,
                    SHIFT, W: tl.constexpr, use_ptr=None, STAMP=None):
    """Warp-wide wavefront BCP (WAVE=1): pop up to W trail literals at once, flatten the union of
    their occ segments, and process W clause updates per step with masked vector ops — one
    warp-wide gather instead of a serial dependent chain. Both state updates are one atomic whose
    RETURN VALUE is the detection logic:
    * clause word: two frontier literals CAN share a clause, and the modular-sum packing makes
      the whole update a single tl.atomic_add of -(1 + (neg << SHIFT)). Old count==1 means this
      lane emptied the clause; old count==2 means it made it unit, and the forced literal is
      (old_sum - neg) & SUM_MASK, since the serialized old sum holds exactly the not-yet-removed
      literals, of which neg is one.
    * assignment BITMAP: pushing forced literal l is tl.atomic_or of bit l, and l / l^1 share a
      word — old bit(l) means duplicate, old bit(l^1) contradiction. Two lanes forcing l and ~l
      in one step serialize in the L2 atomic unit, so exactly one sees the other's bit.
    `occ_mid_ptr` is unused (the split is read from the payload tag) but stays in the signature so
    both variants take the same arguments. Order differs from the scalar kernel, but fixpoints
    are confluent, so non-conflicted rows reach the identical one.

    `use_ptr`, where a kernel passes it (the vivify kernels), is an int32 a long clause, shared by
    the rows, and a STAMP other than 0 goes on every clause that set a literal first or
    conflicted. So every literal the row holds, and the conflict it ends on, came from a stamped
    clause or a binary one: without the other long clauses it would get there all the same. Rows
    store it blind and never read it: they all write one value, and a load first costs what it
    saves. A kernel that passes none compiles to the code it had without it."""
    sh, SAT_MASK, SUM_MASK = _fields(st_row, SHIFT)
    lanes = tl.arange(0, W)
    while (head < tail) & (conflict == 0):
        tl.debug_barrier()          # what other threads wrote: seeds, decisions, trail slots
        f = tl.minimum(tail - head, W)
        lm = lanes < f
        lit_v = tl.load(trail_row + head + lanes, mask=lm, other=0)
        neg_v = lit_v ^ 1
        s_v = tl.load(occ_off_ptr + lit_v, mask=lm, other=0)
        e_v = tl.load(occ_off_ptr + lit_v + 1, mask=lm, other=0)
        len_v = tl.where(lm, e_v - s_v, 0)
        cum_v = tl.cumsum(len_v, 0)                       # inclusive prefix sum; T = its max
        T = tl.max(cum_v, 0)
        adj_v = s_v - (cum_v - len_v)                     # entry t of seg j is at adj_j + t
        head += f
        nops += T
        t0 = f * 0
        while (t0 < T) & (conflict == 0):
            t_v = t0 + lanes
            act = t_v < T
            seg_v, o_v = _seg_lookup(cum_v, adj_v, t_v, lanes, W)
            mneg_v = tl.gather(neg_v, seg_v, 0)
            pay_v = tl.load(occ_cls_ptr + o_v, mask=act, other=0)
            # A TAGGED (negative) payload is a BINARY entry: it IS the forced literal and has no
            # clause word, so it goes straight to the push block below (reading the tag off the
            # loaded value is free; gathering occ_mid would be a third shuffle gather).
            binm = act & (pay_v < 0)
            lngm = act & (pay_v >= 0)
            c_v = pay_v.to(tl.int64)
            mnegw_v = mneg_v.to(sh.dtype)
            old_v = tl.atomic_add(st_row + c_v, -(1 + (mnegw_v << sh)), mask=lngm,
                                  sem="relaxed")
            oldsat_v = old_v & SAT_MASK
            # ---- forced pushes: ONE atomic_or per literal; old word = dedup + contradiction,
            #      binary lanes joining the long-unit lanes, race-free by L2 serialization.
            fm = binm | (lngm & (oldsat_v == 2))
            forced_v = tl.where(
                fm, tl.where(binm, pay_v & 0x7FFFFFFF,
                             (((old_v >> sh) - mnegw_v) & SUM_MASK).to(tl.int32)), 0)
            bit_v = 1 << (forced_v & 31)
            oldw_v = tl.atomic_or(ab_row + (forced_v >> 5), bit_v, mask=fm, sem="relaxed")
            contra_v = fm & ((oldw_v & (1 << ((forced_v ^ 1) & 31))) != 0)
            conf_v = contra_v | (lngm & (oldsat_v == 1))   # pushed both polarities | emptied a clause
            keep = fm & ((oldw_v & bit_v) == 0) & ~contra_v
            k32 = keep.to(tl.int32)
            pos_v = tail + tl.cumsum(k32, 0) - k32
            tl.store(trail_row + pos_v, forced_v, mask=keep)
            tail += tl.sum(k32, 0)
            conflict = conflict | (tl.sum(conf_v.to(tl.int32), 0) > 0)
            if use_ptr is not None:
                tl.store(use_ptr + c_v, STAMP, mask=lngm & (keep | conf_v) & (STAMP != 0))
            t0 += W
    tl.debug_barrier()              # the atomics before what follows: a scan, a risk, a restore
    return head, tail, conflict, nops

@triton.jit
def _propagate_any(st_row, ab_row, trail_row, occ_off_ptr, occ_mid_ptr, occ_cls_ptr,
                   head, tail, conflict, nops, TRAIL_CAP,
                   SHIFT, WAVE: tl.constexpr, W: tl.constexpr, use_ptr=None, STAMP=None):
    """The kernel's own propagate, wave or scalar: every kernel propagates through one call
    of this, so a WAVE kernel holds _wave_propagate's two barriers once, which
    tests/engine/test_kernel_table.py counts against the scalar twin."""
    if WAVE:
        head, tail, conflict, nops = _wave_propagate(
            st_row, ab_row, trail_row, occ_off_ptr, occ_mid_ptr, occ_cls_ptr,
            head, tail, conflict, nops, TRAIL_CAP, SHIFT, W, use_ptr, STAMP)
    else:
        head, tail, conflict, nops = _propagate(
            st_row, ab_row, trail_row, occ_off_ptr, occ_mid_ptr, occ_cls_ptr,
            head, tail, conflict, nops, TRAIL_CAP, SHIFT, use_ptr, STAMP)
    return head, tail, conflict, nops


@triton.jit
def _seed(ab_row, trail_row, dec_ptr, r, B):
    """Assign the literals of row `r` of an (R, B) int32 matrix of literal indices, -1 = padding,
    and queue them on the trail: a fixpoint row's decisions (r = the row) or a queued job's
    (r = the job). Returns (tail, conflict); the literals assigned ARE the decisions. A literal
    already true is skipped, one already false conflicts."""
    conflict = B * 0            # runtime-typed int32 scalars (loop-carried)
    tail = B * 0
    for j in range(0, B):
        lit = tl.load(dec_ptr + r * B + j)
        if (lit >= 0) & (conflict == 0):
            w = tl.load(ab_row + (lit >> 5))        # lit / lit^1 share this word
            if (w & (1 << ((lit ^ 1) & 31))) != 0:  # contradicts existing / earlier seed
                conflict = 1
            elif (w & (1 << (lit & 31))) == 0:
                tl.store(ab_row + (lit >> 5), w | (1 << (lit & 31)))
                tl.store(trail_row + tail, lit)
                tail += 1
    return tail, conflict


@triton.jit
def _seed_and_propagate(st_row, ab_row, trail_row, dec_ptr, k,
                        occ_off_ptr, occ_mid_ptr, occ_cls_ptr,
                        active_ptr, conflict_ptr, nprops_ptr, nops_ptr, ndecs_ptr,
                        B, TRAIL_CAP,
                        SHIFT, WAVE: tl.constexpr, W: tl.constexpr):
    """The body of entry point 1: seed row k's decisions, propagate to fixpoint, write the row's
    flags and its three counters. Returns `tail`, the trail depth the CLEAN tail needs. Shared by
    _bcp_fixpoint_kernel and _bcp_fixpoint_clean_kernel, which must agree EXACTLY: CLEAN mode's
    gate (tests/engine/test_clean_mode.py) is that a clean launch reaches state identical to a plain
    one, so a divergence here is a wrong answer, not a slowdown."""
    tail, conflict = _seed(ab_row, trail_row, dec_ptr, k, B)
    ndecs = tail                # seeds assigned so far ARE the decisions
    head = B * 0                # runtime-typed int32 scalars (loop-carried)
    nops = B * 0

    head, tail, conflict, nops = _propagate_any(
        st_row, ab_row, trail_row, occ_off_ptr, occ_mid_ptr, occ_cls_ptr,
        head, tail, conflict, nops, TRAIL_CAP, SHIFT, WAVE, W)

    if conflict != 0:
        tl.store(conflict_ptr + k, 1)
        tl.store(active_ptr + k, 0)
    tl.store(nprops_ptr + k, tail)
    tl.store(nops_ptr + k, nops)
    tl.store(ndecs_ptr + k, ndecs)
    return tail


@triton.jit
def _bcp_fixpoint_kernel(
    st_ptr,        # (K, M)  packed clause state (row-private per program)
    ab_ptr,        # (K, NW) int32 assignment BITMAP (bit l = literal l TRUE)
    active_ptr,    # (K,) int8 flags
    conflict_ptr,
    dec_ptr,       # (K, B)  int32 literal indices, -1 = padding
    occ_off_ptr,   # (2N+1,) int32 CSR offsets (occ[l] = entries where ~l appears); occ_mid ends
    occ_mid_ptr,   #   the binary prefix of occ[l]; occ_cls payloads the other literal (binary)
    occ_cls_ptr,   #   or the long clause id
    trail_ptr,     # (K, TRAIL_CAP) int32 workspace
    nprops_ptr,    # (K,) int32 out: literals set TRUE (seeds + forced), occ entries processed,
    nops_ptr,      #   and DECISION literals; implications = nprops - ndecs
    ndecs_ptr,
    M, NW, B, TRAIL_CAP,
    SHIFT,
    WAVE: tl.constexpr,                   # 1 = warp-wide wavefront propagate, W lanes wide
    W: tl.constexpr,
):
    k = tl.program_id(0).to(tl.int64)
    if tl.load(active_ptr + k) != 0:
        _seed_and_propagate(st_ptr + k * M, ab_ptr + k * NW, trail_ptr + k * TRAIL_CAP,
                            dec_ptr, k, occ_off_ptr, occ_mid_ptr, occ_cls_ptr,
                            active_ptr, conflict_ptr, nprops_ptr, nops_ptr, ndecs_ptr,
                            B, TRAIL_CAP, SHIFT, WAVE, W)

@triton.jit
def _risk(st_row, ab_row, occ_off_ptr, occ_mid_ptr, occ_cls_ptr, lit, SHIFT):
    """SOFT conflict-avoidance risk of setting `lit` TRUE: the weighted cost of the clauses it
    falsifies, over occ[lit]. One definition of the weights, called once per polarity. Binary
    entries are scored exactly from the bitmap (other literal true => satisfied, 0; false =>
    would empty the clause, 1e6; free => would force it, 4), sharper than a sat_count read since
    a count cannot see satisfaction. Long entries use the packed-word weights."""
    sh, SAT_MASK, SUM_MASK = _fields(st_row, SHIFT)
    r = lit * 0
    o = tl.load(occ_off_ptr + lit)
    mid = tl.load(occ_mid_ptr + lit)
    end = tl.load(occ_off_ptr + lit + 1)
    while o < mid:
        oth = tl.load(occ_cls_ptr + o) & 0x7FFFFFFF
        w = tl.load(ab_row + (oth >> 5))
        sat = (w >> (oth & 31)) & 1
        fal = (w >> ((oth ^ 1) & 31)) & 1
        r += tl.where(sat != 0, 0, tl.where(fal != 0, 1000000, 4))
        o += 1
    o = mid
    while o < end:
        c = tl.load(occ_cls_ptr + o).to(tl.int64)
        sc = tl.load(st_row + c) & SAT_MASK
        r += tl.where(sc == 1, 1000000, tl.where(sc == 2, 4, tl.where(sc == 3, 1, 0)))
        o += 1
    return r

@triton.jit
def _bcp_trajectory_kernel(
    st_ptr, ab_ptr, active_ptr, conflict_ptr,
    order_ptr,                            # (P,) int32 decision order: support vars first
    occ_off_ptr, occ_mid_ptr, occ_cls_ptr,
    trail_ptr, nrounds_ptr, nops_ptr, nprops_ptr, ndecs_ptr,   # (K,) workspace and outputs
    M, NW, P, NSUP, B, TRAIL_CAP, MAX_ROUNDS, seed,
    SOFT: tl.constexpr,                   # 1 = in-kernel soft risk-polarity (see below)
    SHIFT,
    WAVE: tl.constexpr,                   # 1 = warp-wide wavefront propagate; W = its lane
    W: tl.constexpr,                      #     width (a power of two)
    VSCAN: tl.constexpr,                  # 1 = warp-wide decision scan; read only under WAVE
                                          # and not SOFT (build_kernels.py::vscan_is_read)
):
    """The whole trajectory in one launch: repeatedly pick the next B still-free variables in
    `order`, assign each a hash-random polarity, and propagate to fixpoint. NSUP is the number of
    leading `order` entries that are phase-1 (support) vars, and a decision group must never
    straddle that boundary — phase 1 must reach fixpoint over the support first, or the group
    decides variables propagation would have determined and conflicts explode."""
    k = tl.program_id(0).to(tl.int64)
    if tl.load(active_ptr + k) != 0:
        st_row = st_ptr + k * M
        ab_row = ab_ptr + k * NW
        trail_row = trail_ptr + k * TRAIL_CAP

        conflict = B * 0
        head = B * 0
        tail = B * 0
        nops = B * 0
        rounds = B * 0
        decs = B * 0                        # decisions; implications = tail - decs
        ptr = B * 0
        while (ptr < P) & (conflict == 0) & (rounds < MAX_ROUNDS):
            # --- decision group: next B free vars, hash-random polarity, ending at the
            #     support/completion boundary (see docstring). ---
            phase_end = NSUP if ptr < NSUP else P
            picked = B * 0
            if WAVE and VSCAN and not SOFT:
                # Warp-wide decision SCAN, bit-identical picks (the first B still-free vars in
                # `order`, same per-(chunk,k,v) polarity hash): each step screens W entries with
                # ONE bitmap-word gather, since var v's bits 2v/2v+1 sit in word v>>4. WAVE-only,
                # since the bitmap makes the serial scan win in scalar mode. The take is an
                # atomic_or because two taken vars can share a bitmap word.
                lanes_d = tl.arange(0, W)
                while (picked < B) & (ptr < phase_end):
                    am = ptr + lanes_d < phase_end
                    v_v = tl.load(order_ptr + ptr + lanes_d, mask=am, other=0)
                    w_v = tl.load(ab_row + (v_v >> 4), mask=am, other=-1)
                    free_v = am & (((w_v >> ((v_v & 15) * 2)) & 3) == 0)
                    rank_v = tl.cumsum(free_v.to(tl.int32), 0)
                    need = B - picked
                    take_v = free_v & (rank_v <= need)
                    # entries consumed: through the need-th free pick, else the whole chunk
                    hitpos = tl.min(tl.where(free_v & (rank_v == need), lanes_d, W), 0)
                    chunkw = tl.minimum(phase_end - ptr, W)
                    consumed = tl.minimum(hitpos + 1, chunkw)
                    h_v = (seed + k * -7046029254386353131
                           + v_v.to(tl.int64) * -4658895280553007687)
                    h_v = (h_v ^ (h_v >> 30)) * -4658895280553007687
                    h_v = (h_v ^ (h_v >> 27)) * -7723592293110705685
                    pol_v = ((h_v >> 13) & 1).to(tl.int32)
                    lit_v = 2 * v_v + pol_v
                    tl.atomic_or(ab_row + (lit_v >> 5), 1 << (lit_v & 31), mask=take_v,
                                 sem="relaxed")
                    tl.store(trail_row + tail + rank_v - 1, lit_v, mask=take_v)
                    n_take = tl.sum(take_v.to(tl.int32), 0)
                    tail += n_take
                    picked += n_take
                    ptr += consumed
            while (picked < B) & (ptr < phase_end):
                v = tl.load(order_ptr + ptr)
                ptr += 1
                wp = tl.load(ab_row + (v >> 4))
                if ((wp >> ((v & 15) * 2)) & 3) == 0:
                    # stateless per-(chunk,k,v) polarity bit (splitmix64 mix, signed literals)
                    h = seed + k * -7046029254386353131 + v.to(tl.int64) * -4658895280553007687
                    h = (h ^ (h >> 30)) * -4658895280553007687
                    h = (h ^ (h >> 27)) * -7723592293110705685
                    pol = ((h >> 13) & 1).to(tl.int32)
                    if SOFT:
                        # Lower-risk polarity, hash bit breaking ties; weights live in _risk.
                        r0 = _risk(st_row, ab_row, occ_off_ptr, occ_mid_ptr, occ_cls_ptr,
                                   2 * v, SHIFT)
                        r1 = _risk(st_row, ab_row, occ_off_ptr, occ_mid_ptr, occ_cls_ptr,
                                   2 * v + 1, SHIFT)
                        # ε-greedy (25% hash-forced random): pure risk-argmin is
                        # row-deterministic when risks never tie, so all K trajectories would
                        # replicate ONE path. ε keeps the conflict-avoidance and diverges.
                        risky = tl.where(r0 < r1, 0, tl.where(r1 < r0, 1, pol))
                        pol = tl.where(((h >> 17) & 7) == 0, pol, risky)
                    lit = 2 * v + pol
                    tl.store(ab_row + (lit >> 5), wp | (1 << (lit & 31)))
                    tl.store(trail_row + tail, lit)
                    tail += 1
                    picked += 1
            if picked > 0:
                rounds += 1
                decs += picked
            head, tail, conflict, nops = _propagate_any(
                st_row, ab_row, trail_row, occ_off_ptr, occ_mid_ptr, occ_cls_ptr,
                head, tail, conflict, nops, TRAIL_CAP, SHIFT, WAVE, W)

        if conflict != 0:
            tl.store(conflict_ptr + k, 1)
            tl.store(active_ptr + k, 0)
        tl.store(nrounds_ptr + k, rounds)
        tl.store(nops_ptr + k, nops)
        tl.store(nprops_ptr + k, tail)    # literals assigned; decisions only in ndecs
        tl.store(ndecs_ptr + k, decs)

@triton.jit
def _clean_packed(st_row, init_ptr, trail_row, occ_off_ptr, occ_mid_ptr, occ_cls_ptr, tail, M,
                  W: tl.constexpr):
    """Rewrite every packed word this row can have touched back to the baseline row (`init_ptr` =
    the post-units-flush packed state) — the CLEAN-mode tail.

    Soundness (docs/findings/CLEAN_MODE_FINDINGS.md): packed writes only ever happen in the occ
    walk of literals POPPED FROM THE TRAIL, so the damage is a subset of the union of occ[l] over
    trail[0..tail) for surviving and conflicted rows alike, and every store writes the baseline
    value, so over-covering is idempotent — no atomics, benign lane races. Only the LONG
    sub-ranges are walked. Deep-row guard: a row whose occ work exceeds M/8 streams instead."""
    lanes = tl.arange(0, W)
    total = tail * 0
    t = tail * 0
    while t < tail:
        m = t + lanes < tail
        lit_v = tl.load(trail_row + t + lanes, mask=m, other=0)
        s_v = tl.load(occ_mid_ptr + lit_v, mask=m, other=0)
        e_v = tl.load(occ_off_ptr + lit_v + 1, mask=m, other=0)
        total += tl.sum(tl.where(m, e_v - s_v, 0), 0)
        t += W
    if total > M // 8:
        j = tail * 0
        while j < M:
            jm = j + lanes < M
            v = tl.load(init_ptr + j + lanes, mask=jm, other=0)
            tl.store(st_row + j + lanes, v, mask=jm)
            j += W
    else:
        t = tail * 0
        while t < tail:
            # flatten up to W trail literals' occ segments — the _wave_propagate idiom
            f = tl.minimum(tail - t, W)
            lm = lanes < f
            lit_v = tl.load(trail_row + t + lanes, mask=lm, other=0)
            s_v = tl.load(occ_mid_ptr + lit_v, mask=lm, other=0)
            e_v = tl.load(occ_off_ptr + lit_v + 1, mask=lm, other=0)
            len_v = tl.where(lm, e_v - s_v, 0)
            cum_v = tl.cumsum(len_v, 0)
            T = tl.max(cum_v, 0)
            adj_v = s_v - (cum_v - len_v)
            t += f
            t0 = f * 0
            while t0 < T:
                t_v = t0 + lanes
                act = t_v < T
                _, o_v = _seg_lookup(cum_v, adj_v, t_v, lanes, W)
                c_v = tl.load(occ_cls_ptr + o_v, mask=act, other=0).to(tl.int64)
                v = tl.load(init_ptr + c_v, mask=act, other=0)
                tl.store(st_row + c_v, v, mask=act)
                t0 += W

@triton.jit
def _bcp_fixpoint_clean_kernel(
    st_ptr, ab_ptr, active_ptr, conflict_ptr, dec_ptr, occ_off_ptr, occ_mid_ptr, occ_cls_ptr,
    init_ptr,      # (M,) packed_flushed: the baseline the clean tail restores
    trail_ptr, nprops_ptr, nops_ptr, ndecs_ptr,
    M, NW, B, TRAIL_CAP,
    SHIFT,
    WAVE: tl.constexpr,
    W: tl.constexpr,
):
    """CLEAN-mode batched assumption check: seed and propagate exactly as _bcp_fixpoint_kernel,
    emit the same flags and counters, then restore this row's packed words to the baseline before
    exiting, so the next chunk's reset needs no K·M broadcast (this cleans PACKED only; abits and
    flags come back through the cheap reset-lite). A caller that reads post-apply STATE must use
    the plain kernel — after this one the state IS the baseline, and only the flags and (K,)
    counters survive. Seed and propagate are _seed_and_propagate, the plain kernel's own code."""
    k = tl.program_id(0).to(tl.int64)
    if tl.load(active_ptr + k) != 0:
        st_row = st_ptr + k * M
        trail_row = trail_ptr + k * TRAIL_CAP
        tail = _seed_and_propagate(st_row, ab_ptr + k * NW, trail_row,
                                   dec_ptr, k, occ_off_ptr, occ_mid_ptr, occ_cls_ptr,
                                   active_ptr, conflict_ptr, nprops_ptr, nops_ptr, ndecs_ptr,
                                   B, TRAIL_CAP, SHIFT, WAVE, W)
        _clean_packed(st_row, init_ptr, trail_row, occ_off_ptr, occ_mid_ptr, occ_cls_ptr,
                      tail, M, W)


@triton.jit
def _clean_bitmap(ab_row, ab_init_ptr, trail_row, tail, NW, W: tl.constexpr):
    """Rewrite every bitmap word this row's job can have set back to the baseline row
    (`ab_init_ptr` = the post-units-flush bitmap) — the queue's second restore, beside
    _clean_packed.

    Complete because the baseline is a BCP fixpoint: no clause can force a literal that is false
    there (the flush already took it out of every count and sum, and a binary edge onto it has
    made its other end false too). So a bit set during a job is a literal on the job's trail, or
    the negation of one — the lane that found a contradiction sets its bit before it looks — and
    a literal shares its word with its negation. Every store writes the baseline value, so lanes
    writing one word race benignly. A job that assigned more literals than the bitmap has words
    streams the row instead."""
    lanes = tl.arange(0, W)
    if tail >= NW:
        j = tail * 0
        while j < NW:
            jm = j + lanes < NW
            v = tl.load(ab_init_ptr + j + lanes, mask=jm, other=0)
            tl.store(ab_row + j + lanes, v, mask=jm)
            j += W
    else:
        t = tail * 0
        while t < tail:
            m = t + lanes < tail
            wd = tl.load(trail_row + t + lanes, mask=m, other=0) >> 5
            tl.store(ab_row + wd, tl.load(ab_init_ptr + wd, mask=m, other=0), mask=m)
            t += W


@triton.jit
def _restore_row(st_row, ab_row, init_ptr, ab_init_ptr, trail_row, occ_off_ptr, occ_mid_ptr,
                 occ_cls_ptr, tail, M, NW, W: tl.constexpr):
    """Put a row back at the baseline from its trail: the two restores of a queued job, and the
    barrier that orders their vector stores before the next loads of the same words."""
    _clean_packed(st_row, init_ptr, trail_row, occ_off_ptr, occ_mid_ptr, occ_cls_ptr, tail, M, W)
    _clean_bitmap(ab_row, ab_init_ptr, trail_row, tail, NW, W)
    tl.debug_barrier()


@triton.jit
def _clock(x):
    """The device clock, `%globaltimer` (nanoseconds), read on every lane of `x`. Not pure: two
    reads are two reads."""
    return tl.inline_asm_elementwise("mov.u64 $0, %globaltimer;", "=l,r", [x], dtype=tl.int64,
                                     is_pure=False, pack=1)


@triton.jit
def _header(next_ptr, STOP: tl.constexpr):
    """A queued launch's `start` and `deadline` (_claim), read from its header where the kernel
    is built to stop (STOP), and 0 and 0 where it is not, which then reads nothing past the
    counter."""
    if STOP:
        start = tl.load(next_ptr + 1)
        deadline = tl.load((next_ptr + 2).to(tl.pointer_type(tl.int64)))
    else:
        start = 0
        deadline = 0
    return start, deadline


@triton.jit
def _claim(next_ptr, start, deadline, lanes, N_JOBS, STOP: tl.constexpr):
    """A queued row's next job, or N_JOBS when the row stops (QueuedCall::launch, issue 94).

    Each queued kernel is built twice (issue 99). Without STOP, for a launch with no deadline,
    a claim is the bare atomic add it was before issue 94, and the kernel reads neither the
    clock nor the header past the counter: its claim loop is the one it had then, instruction
    for instruction. With STOP the counter buffer is the launch's header: int32 [0] the next
    job, [1] `start`, the launch's first job, and at bytes 8..15 an int64 `deadline` on the
    device clock, none at 0 or below. Before each claim a row reads the clock; past the
    deadline it may take only the launch's first job, by a compare-and-swap of the counter from
    `start` that one row alone can win, and every other claim ends the row. So a launch
    finishes at least one job (exactly one when the deadline had passed before it began), and
    the jobs it finished are [start, min(counter, N_JOBS)): rows check only between jobs, and
    every job a row took it finishes. The host reads the counter back for that prefix.

    The clock is read on every lane and reduced, so the whole warp branches on one value: the
    claim is a scalar atomic, which one thread runs and a barrier broadcasts, and a per-thread
    read of a clock can split the warp around that barrier. Reduce it some other way, or read
    it once into a branch, and a row's threads can disagree on whether they stopped."""
    if STOP:
        late = deadline != deadline              # False, as a value both branches can set
        if deadline > 0:
            late = tl.max(_clock(lanes), axis=0) >= deadline
        if late:
            old = tl.atomic_cas(next_ptr, start, start + 1)
            job = tl.where(old == start, start, N_JOBS)
        else:
            job = tl.atomic_add(next_ptr, 1)
    else:
        job = tl.atomic_add(next_ptr, 1)
    return job.to(tl.int64)


@triton.jit
def _bcp_queue_kernel(
    st_ptr,        # (R, M)  packed clause state: every row at the baseline, in and out
    ab_ptr,        # (R, NW) int32 assignment bitmap: likewise
    dec_ptr,       # (N_JOBS, B) int32 literal indices, -1 = padding: one row per job
    occ_off_ptr, occ_mid_ptr, occ_cls_ptr,
    init_ptr,      # (M,)  packed_flushed and (NW,) int32 abits_flushed: the baseline the
    ab_init_ptr,   #   two restores read
    trail_ptr,     # (R, TRAIL_CAP) int32 workspace
    next_ptr,      # (4,) int32 the launch's header (_claim): the next job, the first job, and
                   #   at bytes 8..15 the int64 deadline on the device clock (0 = none)
    conf_ptr,      # (N_JOBS,) int8 out: the job conflicted
    impl_ptr,      # (N_JOBS,) int32 out: literals BCP implied beyond the job's own
    rowsum_ptr,    # (R, 3) int64 out: the row's occ entries walked, literals set, decisions
    M, NW, B, TRAIL_CAP, N_JOBS,
    SHIFT,
    WAVE: tl.constexpr,
    W: tl.constexpr,
    STOP: tl.constexpr,  # built to stop at the header's deadline (_claim); 0 for no deadline
):
    """Entry point 1 as a QUEUE: N_JOBS assumption sets over R rows of state, one launch. A row
    takes the next job from a shared counter, seeds and propagates it exactly as
    _bcp_fixpoint_clean_kernel does a row, writes the job's flag and implied count, puts back
    every word it touched (packed and bitmap), and takes another, until the jobs run out. So no
    row waits for the launch's deepest job, and nothing is reset between jobs.

    Contract: conf[job] is exact, and impl[job] is the exact fixpoint's on a job that did not
    conflict (unspecified on one that did), whichever row ran it: a job starts from the
    baseline and BCP is confluent. Both are written for the jobs the launch finished, the prefix
    [start, min(counter, N_JOBS)) where a deadline stopped it (_claim), and only for those. Every
    row is at the baseline when the launch ends. R may exceed what the device runs at once; the
    rows that start late find no job and write zero sums. The barrier after the restores orders
    their vector stores before the next job's loads of the same words."""
    k = tl.program_id(0).to(tl.int64)
    st_row = st_ptr + k * M
    ab_row = ab_ptr + k * NW
    trail_row = trail_ptr + k * TRAIL_CAP
    lanes = tl.arange(0, W)
    start, deadline = _header(next_ptr, STOP)
    sum_ops = k * 0
    sum_props = k * 0
    sum_decs = k * 0
    job = _claim(next_ptr, start, deadline, lanes, N_JOBS, STOP)
    while job < N_JOBS:
        tail, conflict = _seed(ab_row, trail_row, dec_ptr, job, B)
        ndecs = tail
        head = B * 0
        nops = B * 0
        head, tail, conflict, nops = _propagate_any(
            st_row, ab_row, trail_row, occ_off_ptr, occ_mid_ptr, occ_cls_ptr,
            head, tail, conflict, nops, TRAIL_CAP, SHIFT, WAVE, W)
        tl.store(conf_ptr + job, (conflict != 0).to(tl.int8))
        tl.store(impl_ptr + job, tail - ndecs)
        sum_ops += nops
        sum_props += tail
        sum_decs += ndecs
        _restore_row(st_row, ab_row, init_ptr, ab_init_ptr, trail_row, occ_off_ptr, occ_mid_ptr,
                     occ_cls_ptr, tail, M, NW, W)
        job = _claim(next_ptr, start, deadline, lanes, N_JOBS, STOP)
    tl.store(rowsum_ptr + k * 3, sum_ops)
    tl.store(rowsum_ptr + k * 3 + 1, sum_props)
    tl.store(rowsum_ptr + k * 3 + 2, sum_decs)


@triton.jit
def _bcp_probe_kernel(
    st_ptr,        # (R, M)  packed clause state: every row at the baseline, in and out
    ab_ptr,        # (R, NW) int32 assignment bitmap: likewise
    lit_ptr,       # (N_JOBS,) int32 literal indices: one probe per job, each free at the baseline
    occ_off_ptr, occ_mid_ptr, occ_cls_ptr,
    init_ptr,      # (M,)  packed_flushed and (NW,) int32 abits_flushed: the baseline the
    ab_init_ptr,   #   two restores read
    trail_ptr,     # (R, TRAIL_CAP) int32 workspace
    next_ptr,      # (4,) int32 the launch's header, as the queue kernel's (_claim)
    verdict_ptr,   # (N_JOBS,) int8 out: 1 = the literal fails from the baseline; 0 = it does not,
                   #   shown by a propagation; 2 = it does not, shown by a mark
    rowsum_ptr,    # (R, 3) int64 out: the row's occ entries walked, literals set, probes run.
                   #   Its first word is the row's scratch while the launch runs.
    mark_ptr,      # (2N,) int32 in/out, shared by the rows: VER at a literal that was true in a
                   #   state that did not conflict, so it does not fail from this baseline
    M, NW, TRAIL_CAP, N_JOBS,
    VER,           # the baseline's version: marks of an older one read as no mark
    KEEP_FROM,     # rows from this one on may keep their state; the rows before it start every
                   #   probe from the baseline (0 = every row keeps, R = none does)
    SHIFT,
    WAVE: tl.constexpr,
    W: tl.constexpr,
    STOP: tl.constexpr,  # built to stop at the header's deadline (_claim); 0 for no deadline
):
    """Width-1 probes for the failed-literal fixpoint (cpp/src/fixpoint.cpp): N_JOBS literals over
    R rows, one launch, each literal's verdict exact. Two things make a probe cost less than a
    queued job (_bcp_queue_kernel) of one literal, and neither changes a verdict:

    MARKS. A literal that is true in a state which did not conflict cannot fail: unit
    propagation from it alone derives a subset of that state. So a row that ends a propagation
    without a conflict stamps VER on every literal it added to its trail, and a row about to
    probe a stamped literal answers 2 and takes the next job. Marks are shared and unordered
    between rows: a row that misses a stamp probes a literal it could have skipped, and a stamp
    is only ever written for a literal that is known not to fail, so a race loses time, never a
    verdict. A fold moves the baseline and the host moves VER with it.

    KEPT STATES. A row keeps the state of its last probe and sets the next literal on top of it,
    for as many probes as its budget allows, so what several probes imply in common is
    propagated once. The state is the baseline plus literals that were set one after another
    without a conflict, so every literal in it is marked. What a verdict needs:
      * no conflict on top of a kept state: the literal does not fail (the argument above);
      * a conflict on top of a kept state says nothing about the literal alone, so the row
        restores itself and probes it again from the baseline, which is exact;
      * a literal whose negation is true in the kept state cannot be set on it: the row
        restores itself first and probes it from the baseline.
    A budget of one is a probe from the baseline, restored when the next job comes, and a row
    below KEEP_FROM stays there. In a row that keeps states, a state that used its whole budget
    without a conflict doubles the budget, and one that conflicts sets it back to one and
    doubles the number of clean states the row waits for before it grows again: where states
    clash, a row probes from the baseline nearly always, and where they do not, it soon keeps
    one state for the launch. Both kinds of row take jobs from the one queue, so a launch with
    some of each measures them on the same literals (the row sums say what each walked).

    Every row is at the baseline when the launch ends, a launch a deadline stopped included
    (_claim: a row stops only between jobs, and restores its last state on the way out), and
    verdicts are written for the jobs it finished alone. The row's kept state is its trail: the
    bound on one job's trail (gpap_trail_cap) holds for it, since both are one consistent
    assignment and the wave that conflicts.

    Memory order (the rules at the top of this file): the packed words and the bitmap are the
    row's own, read after the barrier that ends a propagation or a restore. The mark is the one
    word another program writes while this one reads it, and a scalar load runs in every
    thread: thread 0's value goes through the row's scratch word and a barrier, so the whole
    warp branches on one value. Load the mark straight into the branch and the threads of a
    row can disagree on which job they are running."""
    k = tl.program_id(0).to(tl.int64)
    st_row = st_ptr + k * M
    ab_row = ab_ptr + k * NW
    trail_row = trail_ptr + k * TRAIL_CAP
    scratch = rowsum_ptr + k * 3
    lanes = tl.arange(0, W)
    sum_ops = k * 0
    sum_props = k * 0
    sum_run = k * 0
    tail = M * 0                      # the kept state: the literals on the row's trail,
    head = M * 0                      #   how many of them are propagated,
    taken = M * 0                     #   and the probes it has taken (0 = the row is at the baseline)
    budget = M * 0 + 1                # probes a state may take
    penalty = M * 0                   # clean states to wait for after a conflict, and those left
    wait = M * 0
    start, deadline = _header(next_ptr, STOP)
    job = _claim(next_ptr, start, deadline, lanes, N_JOBS, STOP)
    while job < N_JOBS:
        lit = tl.load(lit_ptr + job)
        tl.store(scratch, tl.load(mark_ptr + lit).to(tl.int64))
        tl.debug_barrier()
        if tl.load(scratch) == VER:
            tl.store(verdict_ptr + job, (lit * 0 + 2).to(tl.int8))
        else:
            w = tl.load(ab_row + (lit >> 5))
            spent = taken >= budget
            if (taken > 0) & (spent | ((w & (1 << ((lit ^ 1) & 31))) != 0)):
                # The state has taken its budget, or holds the literal's negation: back to the
                # baseline, where the literal is free.
                if spent & (k >= KEEP_FROM):
                    if wait > 0:
                        wait -= 1
                    else:
                        budget = tl.minimum(budget * 2, 1 << 24)
                sum_props += tail
                _restore_row(st_row, ab_row, init_ptr, ab_init_ptr, trail_row, occ_off_ptr,
                             occ_mid_ptr, occ_cls_ptr, tail, M, NW, W)
                tail = tail * 0
                head = head * 0
                taken = taken * 0
            # One propagation site, so the wave kernel has its two barriers once: a conflict on
            # a kept state says nothing about the literal alone, and the loop runs once more,
            # from the baseline, where a conflict is the literal's own.
            fails = M * 0
            base = tail                              # the state's literals before this probe
            again = M * 0 + 1
            while again != 0:
                again = again * 0
                base = tail
                w = tl.load(ab_row + (lit >> 5))
                if (w & (1 << (lit & 31))) == 0:     # else the kept state already holds it
                    tl.store(ab_row + (lit >> 5), w | (1 << (lit & 31)))
                    tl.store(trail_row + tail, lit)
                    tail += 1
                conflict = M * 0
                nops = M * 0
                head, tail, conflict, nops = _propagate_any(
                    st_row, ab_row, trail_row, occ_off_ptr, occ_mid_ptr, occ_cls_ptr,
                    head, tail, conflict, nops, TRAIL_CAP, SHIFT, WAVE, W)
                sum_ops += nops
                if conflict != 0:
                    on_state = taken
                    sum_props += tail
                    _restore_row(st_row, ab_row, init_ptr, ab_init_ptr, trail_row, occ_off_ptr,
                                 occ_mid_ptr, occ_cls_ptr, tail, M, NW, W)
                    tail = tail * 0
                    head = head * 0
                    taken = taken * 0
                    if on_state > 0:
                        # And the row's budget goes back to one, for longer each time.
                        budget = budget * 0 + 1
                        penalty = tl.minimum(tl.maximum(penalty * 2, 8), 1 << 20)
                        wait = penalty
                        again = again + 1
                    else:
                        fails = fails + 1
            sum_run += 1
            if fails == 0:
                # The state did not conflict: what this probe added to it cannot fail either.
                # A literal on many trails is stamped once, not once a trail: a load of a word
                # that already holds VER costs less than another store of it.
                t = base
                while t < tail:
                    m = t + lanes < tail
                    lits = tl.load(trail_row + t + lanes, mask=m, other=0)
                    old = tl.load(mark_ptr + lits, mask=m, other=0)
                    tl.store(mark_ptr + lits, lits * 0 + VER, mask=m & (old != VER))
                    t += W
                taken += 1
            tl.store(verdict_ptr + job, fails.to(tl.int8))
        job = _claim(next_ptr, start, deadline, lanes, N_JOBS, STOP)
    if tail > 0:                      # the last state: every row leaves at the baseline
        sum_props += tail
        _restore_row(st_row, ab_row, init_ptr, ab_init_ptr, trail_row, occ_off_ptr, occ_mid_ptr,
                     occ_cls_ptr, tail, M, NW, W)
    tl.store(rowsum_ptr + k * 3, sum_ops)
    tl.store(rowsum_ptr + k * 3 + 1, sum_props)
    tl.store(rowsum_ptr + k * 3 + 2, sum_run)


@triton.jit
def _bcp_rebase_kernel(
    st_ptr,        # (R, M)  packed rows: at the OLD baseline in, at the new one out
    ab_ptr,        # (R, NW) int32 bitmap rows: likewise
    trail_ptr,     # (tail,) int32 the fold's trail: the literals it set true, popped to the end
    tail_ptr,      # (1,) int32 its length (the fold's nprops[0]), read here: no host round trip
    occ_off_ptr, occ_mid_ptr, occ_cls_ptr,
    init_ptr,      # (M,)  packed_flushed and (NW,) int32 abits_flushed: the NEW baseline
    ab_init_ptr,
    M, NW,
    W: tl.constexpr,
):
    """Move every row from the old baseline to the new one after a fold (QueuedCall::fold): rewrite
    from the new baseline every packed word in the long occurrence lists of the fold's trail, and
    every bitmap word holding one of its literals. One program per row.

    Complete: the fold propagated the units from the old baseline without a conflict, so it
    popped every literal on its trail, and propagation writes packed words only in the occ walk
    of a popped literal and bitmap words only at its trail's literals. The two baselines differ
    in those words alone, which is CLEAN mode's argument (_clean_packed, _clean_bitmap) run with
    the fold's trail instead of a job's. Every store writes the new baseline's value, so the row
    that holds the trail being read is rewritten to what it already holds."""
    k = tl.program_id(0).to(tl.int64)
    tail = tl.load(tail_ptr)
    _clean_packed(st_ptr + k * M, init_ptr, trail_ptr, occ_off_ptr, occ_mid_ptr, occ_cls_ptr,
                  tail, M, W)
    _clean_bitmap(ab_ptr + k * NW, ab_init_ptr, trail_ptr, tail, NW, W)


@triton.jit
def _bcp_clock_kernel(next_ptr, W: tl.constexpr):
    """A stamp of the device clock (_clock) at int64 index 1 of a queued call's counter buffer,
    bytes 8..15, where the call reads it back: the host maps its deadlines onto the clock from
    it (QueuedCall). One program."""
    tl.store(next_ptr + 1, tl.max(_clock(tl.arange(0, W)), axis=0))


@triton.jit
def _bcp_vivify_kernel(
    st_ptr,        # (R, M)  packed clause state: every row at the baseline, in and out
    ab_ptr,        # (R, NW) int32 assignment bitmap: likewise
    dec_ptr,       # (N_JOBS, B) int32 literal indices, -1 = padding: one clause per job, each
                   #   implied by the formula
    occ_off_ptr, occ_mid_ptr, occ_cls_ptr,
    init_ptr,      # (M,)  packed_flushed and (NW,) int32 abits_flushed: the baseline the
    ab_init_ptr,   #   two restores read
    trail_ptr,     # (R, TRAIL_CAP) int32 workspace
    next_ptr,      # (4,) int32 the launch's header (_claim)
    keep_ptr,      # (N_JOBS, B) int8 out: 1 = the literal stays in its clause, 0 = it goes (or
                   #   padding)
    rowsum_ptr,    # (R, 3) int64 out: the row's occ entries walked, literals set, and those of
                   #   them the tests assumed
    use_ptr,       # (M,) int32 out, shared by the rows: STAMP at the clauses used
    M, NW, B, TRAIL_CAP, N_JOBS,
    STAMP,         #   (_wave_propagate); 0 = no stamps, and use_ptr is not read
    SHIFT,
    WAVE: tl.constexpr,
    W: tl.constexpr,
    STOP: tl.constexpr,  # built to stop at the header's deadline (_claim); 0 for no deadline
):
    """Batched vivification (the walk): N_JOBS clauses over R rows, one launch, a clause per job.
    A row takes the next clause from the shared counter and walks its literals in order. At
    position p it sets the literal there TRUE and every other literal still in the clause FALSE,
    and propagates from the baseline: a conflict means the literal goes. Then it restores itself
    and moves to the next position, so every test sees the clause as it now stands.

    Soundness: the clause C is implied, and the test shows that C's other literals false force
    the literal at p false too, so C without it is implied. Each removal is checked on the
    clause left by the removals before it, so the walk is sound step by step. A clause stops
    at one literal, which is then an implied unit. The result is the clause minus the literals
    whose keep flag is 0, and it depends on nothing but the clause's literal order and the
    baseline (BCP is confluent), not on which row ran it.

    Rows across clauses are the parallel work; within a clause the tests run in order, since
    each depends on the removals before it. A test seeds its literals one at a time in thread 0
    as _seed does, so a literal whose negation is already true conflicts the test.

    Memory order: the keep flags are the job's own words, stored by thread 0 and read by every
    thread at the next position, after the barrier that ends the restore (or, for the first
    position, the one after the flags are set). Every row is at the baseline when the launch
    ends."""
    k = tl.program_id(0).to(tl.int64)
    st_row = st_ptr + k * M
    ab_row = ab_ptr + k * NW
    trail_row = trail_ptr + k * TRAIL_CAP
    sum_ops = k * 0
    sum_props = k * 0
    sum_decs = k * 0
    lanes = tl.arange(0, W)
    start, deadline = _header(next_ptr, STOP)
    job = _claim(next_ptr, start, deadline, lanes, N_JOBS, STOP)
    while job < N_JOBS:
        row_dec = dec_ptr + job * B
        row_keep = keep_ptr + job * B
        alive = B * 0
        for j in range(0, B):
            lit = tl.load(row_dec + j)
            ok = (lit >= 0).to(tl.int32)
            tl.store(row_keep + j, ok.to(tl.int8))
            alive += ok
        nl = alive                  # the clause's own length: the padding is at the row's end
        tl.debug_barrier()          # the flags before any thread reads them
        for p in range(0, nl):
            litp = tl.load(row_dec + p)
            kp = tl.load(row_keep + p).to(tl.int32)
            if (litp >= 0) & (kp != 0) & (alive >= 2):
                conflict = B * 0
                tail = B * 0
                for j in range(0, nl):
                    lj = tl.load(row_dec + j)
                    kj = tl.load(row_keep + j).to(tl.int32)
                    if (lj >= 0) & (kj != 0) & (conflict == 0):
                        s = lj ^ (j != p).to(tl.int32)      # p's literal true, the others false
                        w = tl.load(ab_row + (s >> 5))       # s / s^1 share this word
                        if (w & (1 << ((s ^ 1) & 31))) != 0:
                            conflict = conflict * 0 + 1
                        elif (w & (1 << (s & 31))) == 0:
                            tl.store(ab_row + (s >> 5), w | (1 << (s & 31)))
                            tl.store(trail_row + tail, s)
                            tail += 1
                sum_decs += tail
                head = B * 0
                nops = B * 0
                head, tail, conflict, nops = _propagate_any(
                    st_row, ab_row, trail_row, occ_off_ptr, occ_mid_ptr, occ_cls_ptr,
                    head, tail, conflict, nops, TRAIL_CAP, SHIFT, WAVE, W, use_ptr, STAMP)
                sum_ops += nops
                sum_props += tail
                if conflict != 0:
                    tl.store(row_keep + p, (B * 0).to(tl.int8))
                    alive -= 1
                _restore_row(st_row, ab_row, init_ptr, ab_init_ptr, trail_row, occ_off_ptr,
                             occ_mid_ptr, occ_cls_ptr, tail, M, NW, W)
        job = _claim(next_ptr, start, deadline, lanes, N_JOBS, STOP)
    tl.store(rowsum_ptr + k * 3, sum_ops)
    tl.store(rowsum_ptr + k * 3 + 1, sum_props)
    tl.store(rowsum_ptr + k * 3 + 2, sum_decs)


@triton.jit
def _seed_set(ab_row, trail_row, row_dec, row_keep, lo, hi, p, B, tail):
    """Seed the job's kept literals onto a row's trail, from `tail` on. With p >= 0: inside
    [lo, hi) the literal at p TRUE and the others FALSE (a test). With p < 0: every kept literal
    OUTSIDE [lo, hi) FALSE (a window's base). Thread 0 alone, as _seed: a literal whose
    negation is already true conflicts. Returns (tail, conflict)."""
    conflict = B * 0
    for j in range(0, B):
        lj = tl.load(row_dec + j)
        kj = tl.load(row_keep + j).to(tl.int32)
        inside = (j >= lo) & (j < hi)
        mine = ((p < 0) & (j < lo)) | ((p < 0) & (j >= hi)) | ((p >= 0) & inside)
        if (lj >= 0) & (kj != 0) & (conflict == 0) & mine:
            s = lj ^ (j != p).to(tl.int32)
            w = tl.load(ab_row + (s >> 5))
            if (w & (1 << ((s ^ 1) & 31))) != 0:
                conflict = conflict * 0 + 1
            elif (w & (1 << (s & 31))) == 0:
                tl.store(ab_row + (s >> 5), w | (1 << (s & 31)))
                tl.store(trail_row + tail, s)
                tail += 1
    return tail, conflict


@triton.jit
def _kept_in(row_dec, row_keep, lo, hi, B):
    """How many literals of positions [lo, hi) are still in the clause."""
    n = B * 0
    for j in range(0, B):
        lj = tl.load(row_dec + j)
        kj = tl.load(row_keep + j).to(tl.int32)
        n += ((lj >= 0) & (kj != 0) & (j >= lo) & (j < hi)).to(tl.int32)
    return n


@triton.jit
def _bcp_vivify_win_kernel(
    st_ptr,        # (2R, M)  packed clause state: rows 2k (work) and 2k+1 (base) are
    ab_ptr,        # (2R, NW) int32 bitmap             program k's; every row at the baseline
    dec_ptr,       # (N_JOBS, B) int32 literal indices, -1 = padding: one implied clause per job
    occ_off_ptr, occ_mid_ptr, occ_cls_ptr,
    init_ptr, ab_init_ptr,   # the baseline: packed_flushed (M,) and abits_flushed (NW,)
    trail_ptr,     # (2R, TRAIL_CAP) int32 workspace, one per row
    next_ptr,      # (4,) int32 the launch's header (_claim)
    keep_ptr,      # (N_JOBS, B) int8 out: 1 = the literal stays in its clause
    rowsum_ptr,    # (R, 3) int64 out: the program's occ entries walked, literals set, assumed
    use_ptr,       # (M,) int32 out: STAMP at the clauses used, as the walk's
    M, NW, B, TRAIL_CAP, N_JOBS, WIN,
    STAMP,
    SHIFT,
    WAVE: tl.constexpr,
    W: tl.constexpr,
    STOP: tl.constexpr,  # built to stop at the header's deadline (_claim); 0 for no deadline
):
    """The walk of _bcp_vivify_kernel with what a window's tests share propagated once. The
    positions go in windows of WIN. For a window, the BASE row propagates "every literal still in
    the clause outside the window false" from the baseline; the WORK row is brought to that state
    (the words the base's trail touched, copied from the base row); then each position of the
    window is tested on the work row exactly as in the walk (its literal true, the window's other
    kept literals false), and the work row goes back to the base after each test: the restores of
    a queued job with the base row in place of the baseline. A base that conflicts on its own
    makes every test of its window conflict, so the window's literals go, in order, as the walk
    takes them. Every test is the walk's own set on the walk's own clause, so the flags are the
    walk's. A clause of one window has nothing outside it, so its base is the baseline: its tests
    run with no base step and go back to the baseline's own arrays, which every row reads, so
    they are in the cache where a base row is not.

    Why restoring from the base is complete: the base is a fixpoint, so a literal false in it is
    out of every packed sum and cannot be forced, and a binary edge onto it has its other end
    false already; a test therefore sets bits only on its own trail's literals or their
    negations, and writes packed words only in its trail's occurrence lists. That is
    _clean_bitmap's and _clean_packed's argument with the base as the baseline.

    Both rows are at the baseline when a window ends. Memory order: the keep flags as in
    _bcp_vivify_kernel; every copy and restore ends with a barrier (_restore_row) before the
    next seeding reads those words.

    A window is a run of steps on ONE propagation site: step lo - 1 is the base, on the base
    row (none for a clause of one window), and steps lo..hi-1 are its tests, on the work row.
    Two sites would inline the WAVE propagate twice, and test_kernel_table.py counts a WAVE
    kernel's barriers as one propagate's more than its scalar twin's, which is what catches a
    dropped barrier."""
    k = tl.program_id(0).to(tl.int64)
    st_w = st_ptr + (2 * k) * M
    st_b = st_ptr + (2 * k + 1) * M
    ab_w = ab_ptr + (2 * k) * NW
    ab_b = ab_ptr + (2 * k + 1) * NW
    tr_w = trail_ptr + (2 * k) * TRAIL_CAP
    tr_b = trail_ptr + (2 * k + 1) * TRAIL_CAP
    sum_ops = k * 0
    sum_props = k * 0
    sum_decs = k * 0
    lanes = tl.arange(0, W)
    start, deadline = _header(next_ptr, STOP)
    job = _claim(next_ptr, start, deadline, lanes, N_JOBS, STOP)
    while job < N_JOBS:
        row_dec = dec_ptr + job * B
        row_keep = keep_ptr + job * B
        nl = B * 0                  # the clause's own length: the padding is at the row's end
        for j in range(0, B):
            lit = tl.load(row_dec + j)
            tl.store(row_keep + j, (lit >= 0).to(tl.int8))
            nl += (lit >= 0).to(tl.int32)
        tl.debug_barrier()          # the flags before any thread reads them
        alive = nl
        own = (nl > WIN).to(tl.int32)       # 0: a clause of one window
        src = tl.where(own != 0, st_b, init_ptr)
        ab_src = tl.where(own != 0, ab_b, ab_init_ptr)
        lo = B * 0
        while (lo < nl) & (alive >= 2):
            hi = tl.minimum(lo + WIN, nl)
            if _kept_in(row_dec, row_keep, lo, hi, nl) > 0:
                tb = B * 0                  # the base's trail length
                live = B * 0 + 1            # 0 once the base conflicts: no test runs then
                p = lo - own
                while (p < hi) & (live != 0):
                    base = (p < lo).to(tl.int32)
                    q = tl.maximum(p, lo)
                    lq = tl.load(row_dec + q)
                    kq = tl.load(row_keep + q).to(tl.int32)
                    if (base != 0) | ((lq >= 0) & (kq != 0) & (alive >= 2)):
                        r = 2 * k + base.to(tl.int64)        # the base row or the work row
                        st_r = st_ptr + r * M
                        ab_r = ab_ptr + r * NW
                        tr_r = trail_ptr + r * TRAIL_CAP
                        # the base: every kept literal outside [lo, hi) false; a test: p's
                        # literal true and the window's other kept literals false
                        t, c = _seed_set(ab_r, tr_r, row_dec, row_keep, lo, hi,
                                         p * (1 - base) - base, nl, B * 0)
                        sum_decs += t
                        h = B * 0
                        nops = B * 0
                        h, t, c, nops = _propagate_any(st_r, ab_r, tr_r, occ_off_ptr,
                                                       occ_mid_ptr, occ_cls_ptr, h, t, c, nops,
                                                       TRAIL_CAP, SHIFT, WAVE, W, use_ptr,
                                                       STAMP)
                        sum_ops += nops
                        sum_props += t
                        if base != 0:
                            tb = t
                            if c != 0:
                                # every test of the window conflicts: its kept literals go, in
                                # order
                                for j in range(lo, hi):
                                    kj = tl.load(row_keep + j).to(tl.int32)
                                    lj = tl.load(row_dec + j)
                                    if (lj >= 0) & (kj != 0) & (alive >= 2):
                                        tl.store(row_keep + j, (B * 0).to(tl.int8))
                                        alive -= 1
                                _restore_row(st_b, ab_b, init_ptr, ab_init_ptr, tr_b, occ_off_ptr,
                                             occ_mid_ptr, occ_cls_ptr, tb, M, NW, W)
                                live = live * 0
                            else:
                                # the work row to the base: the words the base's trail touched
                                _restore_row(st_w, ab_w, st_b, ab_b, tr_b, occ_off_ptr,
                                             occ_mid_ptr, occ_cls_ptr, tb, M, NW, W)
                        else:
                            if c != 0:
                                tl.store(row_keep + p, (B * 0).to(tl.int8))
                                alive -= 1
                            # back to the base: from the base row, or from the baseline
                            _restore_row(st_w, ab_w, src, ab_src, tr_w, occ_off_ptr, occ_mid_ptr,
                                         occ_cls_ptr, t, M, NW, W)
                    p += 1
                if (live != 0) & (own != 0):
                    # both rows back to the baseline, over the base's trail
                    _restore_row(st_w, ab_w, init_ptr, ab_init_ptr, tr_b, occ_off_ptr,
                                 occ_mid_ptr, occ_cls_ptr, tb, M, NW, W)
                    _restore_row(st_b, ab_b, init_ptr, ab_init_ptr, tr_b, occ_off_ptr,
                                 occ_mid_ptr, occ_cls_ptr, tb, M, NW, W)
            lo = hi
        job = _claim(next_ptr, start, deadline, lanes, N_JOBS, STOP)
    tl.store(rowsum_ptr + k * 3, sum_ops)
    tl.store(rowsum_ptr + k * 3 + 1, sum_props)
    tl.store(rowsum_ptr + k * 3 + 2, sum_decs)


@triton.jit
def _bcp_vivify_prefix_kernel(
    st_ptr,        # (R, M)  packed clause state: every row at the baseline, in and out
    ab_ptr,        # (R, NW) int32 assignment bitmap: likewise
    dec_ptr,       # (N_JOBS, B) int32 literal indices, -1 = padding: one implied clause per job
    occ_off_ptr, occ_mid_ptr, occ_cls_ptr,
    init_ptr, ab_init_ptr,   # the baseline the restore reads
    trail_ptr,     # (R, TRAIL_CAP) int32 workspace
    next_ptr,      # (4,) int32 the launch's header (_claim)
    keep_ptr,      # (N_JOBS, B) int8 out: 1 = the literal stays in its clause
    rowsum_ptr,    # (R, 3) int64 out: the row's occ entries walked, literals set, and those of
                   #   them assumed, one a propagation
    use_ptr,       # (M,) int32 out: STAMP at the clauses used, as the walk's
    M, NW, B, TRAIL_CAP, N_JOBS,
    STAMP,
    SHIFT,
    WAVE: tl.constexpr,
    W: tl.constexpr,
    STOP: tl.constexpr,  # built to stop at the header's deadline (_claim); 0 for no deadline
):
    """Batched vivification, the prefix rule: one propagation a clause instead of the walk's one
    a literal. A row takes a clause and sets its literals FALSE one at a time, each on top of
    the ones before, and reads the next literal's value under them before it sets it:
      - already FALSE: the literals kept so far, false, force it false, so it goes;
      - already TRUE: they force it true, so the clause ends here: the kept literals and this
        one, and every later literal goes;
      - free: it is kept, set false and propagated; a conflict ends the clause at this literal,
        and every later literal goes.
    The row restores itself once, after the clause. A clause keeps at least one literal: when
    every literal is false at the baseline, the first stays.

    Soundness: with K the literals kept so far, "K false forces l false" makes C without l
    implied (C is); "K false forces l true" and "K false conflicts" make K + l and K implied on
    their own. The kept set only grows, so each step's premise still holds at the end. A clause
    whose every literal is false at the baseline is implied only by an unsatisfiable formula,
    which implies every clause, so keeping its first literal is sound too. The flags depend on
    the clause's order and the baseline alone (BCP is confluent). The result is weaker than the
    walk's: a literal is tested against the ones before it only.

    Memory order: each value is read after the barrier that ends the propagate or the restore
    before it; the seed is thread 0's store, ordered before the lanes by the barrier that opens
    the next wave."""
    k = tl.program_id(0).to(tl.int64)
    st_row = st_ptr + k * M
    ab_row = ab_ptr + k * NW
    trail_row = trail_ptr + k * TRAIL_CAP
    sum_ops = k * 0
    sum_props = k * 0
    sum_decs = k * 0
    lanes = tl.arange(0, W)
    start, deadline = _header(next_ptr, STOP)
    job = _claim(next_ptr, start, deadline, lanes, N_JOBS, STOP)
    while job < N_JOBS:
        row_dec = dec_ptr + job * B
        row_keep = keep_ptr + job * B
        head = B * 0
        tail = B * 0
        done = B * 0
        nkept = B * 0
        for p in range(0, B):
            litp = tl.load(row_dec + p)
            kp = B * 0
            if (litp >= 0) & (done == 0):
                w = tl.load(ab_row + (litp >> 5))            # litp / litp^1 share this word
                if (w & (1 << (litp & 31))) != 0:
                    kp = kp + 1                              # forced true: the clause ends here
                    done = done + 1
                elif (w & (1 << ((litp ^ 1) & 31))) == 0:
                    s = litp ^ 1
                    tl.store(ab_row + (s >> 5), w | (1 << (s & 31)))
                    tl.store(trail_row + tail, s)
                    tail += 1
                    conflict = B * 0
                    nops = B * 0
                    head, tail, conflict, nops = _propagate_any(
                        st_row, ab_row, trail_row, occ_off_ptr, occ_mid_ptr, occ_cls_ptr,
                        head, tail, conflict, nops, TRAIL_CAP, SHIFT, WAVE, W, use_ptr, STAMP)
                    sum_ops += nops
                    sum_decs += 1
                    kp = kp + 1
                    if conflict != 0:
                        done = done + 1
            tl.store(row_keep + p, kp.to(tl.int8))
            nkept += kp
        if (nkept == 0) & (tl.load(row_dec) >= 0):
            tl.store(row_keep, (B * 0 + 1).to(tl.int8))   # every literal false at the root
        sum_props += tail
        _restore_row(st_row, ab_row, init_ptr, ab_init_ptr, trail_row, occ_off_ptr, occ_mid_ptr,
                     occ_cls_ptr, tail, M, NW, W)
        job = _claim(next_ptr, start, deadline, lanes, N_JOBS, STOP)
    tl.store(rowsum_ptr + k * 3, sum_ops)
    tl.store(rowsum_ptr + k * 3 + 1, sum_props)
    tl.store(rowsum_ptr + k * 3 + 2, sum_decs)
