"""Helper Triton kernels the C core needs around the two BCP kernels.

These exist so the toolchain stays nvcc-free: everything that runs on the GPU, including the
state broadcast, the completion test and the readout gathers, is Triton, AOT-compiled into the
library by cpp/tools/build_kernels.py.

Conventions shared with cpp/kernels/bcp.py:
  * assignment bitmap: bit l of (K, NW) int32 words = literal l TRUE; l and l^1 share a word.
  * packed clause word: low SHIFT bits = sat_count, high bits = modular literal sum.
  * one program owns one row wherever a row is the unit of work.
  * a kernel tiled along its columns (grid axis 1) strides over its column blocks by the
    programs launched along that axis, so it covers every column whatever their number: CUDA
    launches at most 65,535 there (gpu_cuda.cpp), fewer than the blocks of a wide formula. It
    counts its blocks as (n - 1) // BLOCK + 1 and offsets its columns in int64: a column count
    can come within a block of INT32_MAX (2N near kMaxVars, a caller's var_bits request), where
    tl.cdiv's n + BLOCK - 1 wraps and the loop would run no block. n > 0: a plug launches no
    empty extent. What the loop and the int64 offsets cost where rows are short:
    docs/findings/PACKED_WORD_FINDINGS.md §7.

Do not use a scalar atomic here: Triton executes scalar code redundantly on every thread of the
program, which is benign for a store of a uniform value but multiplies an atomic counter by the
thread count. Counts come from a separate single-program reduction over a per-row flag array.
"""
import triton
import triton.language as tl


@triton.jit
def bcast_rows(dst_ptr, src_ptr, n_cols, BLOCK: tl.constexpr):
    """dst (K, n_cols) int32 <- src (n_cols,) int32 broadcast over rows. grid = (K, up to
    ceil(n_cols/BLOCK)), the column blocks strided (above). This is `reset(K)`: the
    post-units-flush row restored into every row of the chunk. The rows of a column block are
    neighbours in launch order, so a wide src is read once and served from cache: a refactor
    that walks a row's blocks together reads it once a row."""
    r = tl.program_id(0).to(tl.int64)
    for cb in range(tl.program_id(1), (n_cols - 1) // BLOCK + 1, tl.num_programs(1)):
        offs = cb.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = offs < n_cols
        v = tl.load(src_ptr + offs, mask=m, other=0)
        tl.store(dst_ptr + r * n_cols + offs, v, mask=m)


@triton.jit
def fill_i8(dst_ptr, value, n, BLOCK: tl.constexpr):
    """dst (n,) int8 <- value. grid = (ceil(n/BLOCK),). (cuMemsetD8 covers 0/1 fills, but the
    active/conflict flags are set from a runtime flag, so one kernel keeps it on-stream.)"""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(dst_ptr + offs, value.to(tl.int8), mask=offs < n)


@triton.jit
def complete_mask(ab_ptr, pm_ptr, act_ptr, out_ptr, NW, BLOCK: tl.constexpr):
    """Per row: out = active AND no free variable among the pair mask. grid = (K,).

    A variable pair (2v, 2v+1) is free iff both bits are 0, i.e. the even bit of ~(w | w>>1);
    `pm_ptr` carries the even bit of every selected variable (padding pairs stay 0, which is
    why the mask is required rather than a raw even-bits constant). This is `active & ~any_free`
    from the torch engine, in one pass over the bitmap words."""
    k = tl.program_id(0).to(tl.int64)
    sel = tl.load(act_ptr + k) != 0
    if sel:
        offs = tl.arange(0, BLOCK)
        free = offs < 0                          # all-False vector
        i = 0
        while i < NW:
            m = (i + offs) < NW
            w = tl.load(ab_ptr + k * NW + i + offs, mask=m, other=-1)
            pm = tl.load(pm_ptr + i + offs, mask=m, other=0)
            free = free | (((~(w | (w >> 1))) & pm) != 0)
            i += BLOCK
        sel = tl.sum(free.to(tl.int32), 0) == 0
    tl.store(out_ptr + k, sel.to(tl.int8))


@triton.jit
def sound_rows(st_ptr, ab_ptr, rows_ptr, M, NW, pairs_ptr, n_pairs, bad_ptr,
               SHIFT, BLOCK: tl.constexpr):
    """Per selected row i: bad[i] = 1 iff SOME clause is EMPTIED (every literal falsified).
    grid = (n_rows,).

    LONG (len>=3) clauses have a packed word: emptied <=> sat_count == 0 (M = num_long here).
    Binary and unit clauses have NO per-row word — they are checked from the assignment BITMAP
    through `pairs_ptr`, (n_pairs, 2) literal-index pairs holding every binary clause plus each
    unit clause u as the degenerate pair (u, u): emptied <=> both literals' negations are set.
    At a FULLY-assigned row, non-falsified <=> TRUE, so "no clause emptied" <=> satisfied —
    the same soundness contract as before, now covering every clause kind independently of the
    propagate kernels' own bookkeeping."""
    r = tl.load(rows_ptr + tl.program_id(0)).to(tl.int64)
    # The count field, as bcp.py's _fields reads it: SHIFT bits of an int32 word, 32 of an int64.
    WT = st_ptr.dtype.element_ty
    BITS: tl.constexpr = WT.primitive_bitwidth
    if BITS == 64:
        SAT_MASK = tl.cast(0xFFFFFFFF, WT)
    else:
        SAT_MASK = (tl.cast(1, WT) << tl.cast(SHIFT, WT)) - 1
    offs = tl.arange(0, BLOCK)
    bad = offs < 0
    i = 0
    while i < M:
        m = (i + offs) < M
        st = tl.load(st_ptr + r * M + i + offs, mask=m, other=1)
        bad = bad | ((st & SAT_MASK) == 0)
        i += BLOCK
    j = 0
    while j < n_pairs:
        m = (j + offs) < n_pairs
        a = tl.load(pairs_ptr + 2 * (j + offs), mask=m, other=0)
        b = tl.load(pairs_ptr + 2 * (j + offs) + 1, mask=m, other=0)
        wa = tl.load(ab_ptr + r * NW + ((a ^ 1) >> 5), mask=m, other=0)
        wb = tl.load(ab_ptr + r * NW + ((b ^ 1) >> 5), mask=m, other=0)
        fa = (wa >> ((a ^ 1) & 31)) & 1
        fb = (wb >> ((b ^ 1) & 31)) & 1
        bad = bad | (m & ((fa & fb) != 0))
        j += BLOCK
    tl.store(bad_ptr + tl.program_id(0), (tl.sum(bad.to(tl.int32), 0) > 0).to(tl.int8))


@triton.jit
def var_bits(ab_ptr, rows_ptr, cols_ptr, out_ptr, n_cols, NW, BLOCK: tl.constexpr):
    """out (n_rows, n_cols) int8 = 1 iff variable cols[j] is TRUE in row rows[i].
    grid = (n_rows, up to ceil(n_cols/BLOCK)), the column blocks strided (above). Direct bit
    gather — no (K, N) materialization."""
    i = tl.program_id(0).to(tl.int64)
    r = tl.load(rows_ptr + i).to(tl.int64)
    for cb in range(tl.program_id(1), (n_cols - 1) // BLOCK + 1, tl.num_programs(1)):
        offs = cb.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = offs < n_cols
        c = tl.load(cols_ptr + offs, mask=m, other=0)
        w = tl.load(ab_ptr + r * NW + (c >> 4), mask=m, other=0)
        tl.store(out_ptr + i * n_cols + offs, (((w >> ((c & 15) * 2)) & 1)).to(tl.int8), mask=m)


@triton.jit
def unpack_rows(ab_ptr, rows_ptr, out_ptr, two_n, NW, BLOCK: tl.constexpr):
    """out (n_rows, 2N) int8 = the historical byte-per-literal assignment for selected rows.
    grid = (n_rows, up to ceil(2N/BLOCK)), the column blocks strided (above). Contiguous writes
    (the strided variant measured 16x sector RMW amplification)."""
    i = tl.program_id(0).to(tl.int64)
    r = tl.load(rows_ptr + i).to(tl.int64)
    for cb in range(tl.program_id(1), (two_n - 1) // BLOCK + 1, tl.num_programs(1)):
        offs = cb.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = offs < two_n
        w = tl.load(ab_ptr + r * NW + (offs >> 5), mask=m, other=0)
        tl.store(out_ptr + i * two_n + offs, ((w >> (offs & 31)) & 1).to(tl.int8), mask=m)


@triton.jit
def sum_i8_to(src_ptr, n, out_ptr, BLOCK: tl.constexpr):
    """out[0] (int32) = sum(src[0:n] as int8 flags). ONE program, grid = (1,)."""
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=tl.int32)
    i = 0
    while i < n:
        acc += tl.load(src_ptr + i + offs, mask=(i + offs) < n, other=0).to(tl.int32)
        i += BLOCK
    tl.store(out_ptr, tl.sum(acc, 0))


@triton.jit
def sum_i32_acc(src_ptr, n, acc_ptr, BLOCK: tl.constexpr):
    """acc[0] (int64) += sum(src[0:n] as int64). ONE program, grid = (1,): the per-launch work
    counters are (K,) int32 and must accumulate without a host sync (as the torch engine's
    0-d GPU accumulators did)."""
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=tl.int64)
    i = 0
    while i < n:
        acc += tl.load(src_ptr + i + offs, mask=(i + offs) < n, other=0).to(tl.int64)
        i += BLOCK
    tl.store(acc_ptr, tl.load(acc_ptr) + tl.sum(acc, 0))


# ---------------------------------------------------------------- a change of the clauses
#
# A formula that loses a few clauses and takes a few (cpp/src/splice.cpp): the new device arrays
# are the old ones with some items out and some in. A new array is described by RUNS: run j says
# "from output item start[j] on, copy from source item from[j] on", where the source is the old
# array followed by the added items. The starts never decrease; where several runs start at one
# item the last of them counts (the others are empty). Run 0 starts at item 0.


@triton.jit
def _below(ptr, lo, hi, x):
    """lo + how many of ptr[lo:hi], which never decrease, are below `x`, given that every item
    before `lo` is. Scalar: every thread of the program finds the same number."""
    while lo < hi:
        c = lo + (hi - lo) // 2
        ok = tl.load(ptr + c) < x
        lo = tl.where(ok, c + 1, lo)
        hi = tl.where(ok, hi, c)
    return lo


@triton.jit
def _count_below(ptr, lo, hi, x_v, mask):
    """_below for a lane each, under `mask`. Halving steps: log2(hi - lo) loads a lane, none where
    hi == lo, so a block of lanes first cuts [lo, hi) to what its ends allow (_below)."""
    n_v = (x_v * 0 + lo).to(tl.int32)
    step = (hi > lo).to(tl.int32)
    while (step > 0) & (step * 2 <= hi - lo):     # a step of 0 would double for ever
        step *= 2
    while step > 0:
        ok = mask & (n_v + step <= hi)
        v = tl.load(ptr + n_v + step - 1, mask=ok, other=0)
        n_v = tl.where(ok & (v < x_v), n_v + step, n_v)
        step //= 2
    return n_v


@triton.jit
def occ_runs(off_ptr, mid_ptr, cls_ptr, delta_ptr, runs_ptr, n_runs, at, BLOCK: tl.constexpr):
    """Where each run of the new occurrence lists starts: runs_ptr gets start (n_runs,), then
    from (n_runs,), then one int32 that turns 1 if a long entry was not in the list the host
    said (the host zeroes it). grid = (ceil(n_runs/BLOCK),).

    The host knows a run by its list, not by its position. Record j, five int32 at delta_ptr + at
    + 5 j: `what`, the literal of the list, `key`, `shift` (entries added less entries taken out
    before it) and `source`. With P the position in the old lists that `what` names,
    start = P + shift, and from = `source` where that is >= 0 (added entries), else P, or P + 1
    where the entry at P goes:
      0  the first run: P = 0
      1  the end of the list's binary part
      2  the end of the list
      3  a binary entry that goes: the key-th before the end of the binary part (0 = the last)
      4  a long entry that goes: the clause number `key` in the list's long part, which ascends"""
    j = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = j < n_runs
    q = delta_ptr + at + 5 * j
    what = tl.load(q, mask=m, other=0)
    lit = tl.load(q + 1, mask=m, other=0)
    key = tl.load(q + 2, mask=m, other=0)
    shift = tl.load(q + 3, mask=m, other=0)
    source = tl.load(q + 4, mask=m, other=0)
    mid = tl.load(mid_ptr + lit, mask=m & (what > 0), other=0)
    end = tl.load(off_ptr + lit + 1, mask=m & (what > 0), other=0)
    seek = m & (what == 4)
    lo = mid
    hi = end
    while tl.max((seek & (lo < hi)).to(tl.int32), 0) > 0:
        go = seek & (lo < hi)
        c = lo + (hi - lo) // 2
        v = tl.load(cls_ptr + c, mask=go, other=0)
        lo = tl.where(go & (v < key), c + 1, lo)
        hi = tl.where(go & (v >= key), c, hi)
    found = tl.load(cls_ptr + lo, mask=seek & (lo < end), other=-1)
    if tl.max((seek & (found != key)).to(tl.int32), 0) > 0:
        tl.store(runs_ptr + 2 * n_runs, 1)
    p = tl.where(what == 2, end, tl.where(what == 3, mid - 1 - key,
                                          tl.where(seek, lo, mid)))
    skip = (what >= 3).to(tl.int32)
    tl.store(runs_ptr + j, p + shift, mask=m)
    tl.store(runs_ptr + n_runs + j, tl.where(source >= 0, source, p + skip), mask=m)


@triton.jit
def occ_shift(off_ptr, mid_ptr, new_off_ptr, new_mid_ptr, delta_ptr, two_n, n_lists, at,
              BLOCK: tl.constexpr):
    """The new lists' bounds: new_off (2N+1,) and new_mid (2N,) are the old ones moved by the
    entries that went in and out before them. At delta_ptr + at: the literals whose lists change
    (n_lists,), ascending; the shift before each of them and after the last (n_lists + 1,); and
    each one's change of its binary part (n_lists,). grid = (1, up to ceil((2N+1)/BLOCK)), the
    blocks strided (above)."""
    lists = delta_ptr + at
    shift = lists + n_lists
    own = shift + n_lists + 1
    for cb in range(tl.program_id(1), two_n // BLOCK + 1, tl.num_programs(1)):
        base = cb.to(tl.int64) * BLOCK
        l_v = base + tl.arange(0, BLOCK)
        m = l_v <= two_n
        lo = _below(lists, n_lists * 0, n_lists, base)
        hi = _below(lists, lo, n_lists, base + BLOCK - 1)
        r_v = _count_below(lists, lo, hi, l_v, m)          # changed lists before l
        s_v = tl.load(shift + r_v, mask=m, other=0)
        tl.store(new_off_ptr + l_v, tl.load(off_ptr + l_v, mask=m, other=0) + s_v, mask=m)
        lm = l_v < two_n
        here = lm & (r_v < n_lists)
        here = here & (tl.load(lists + r_v, mask=here, other=-1) == l_v)
        b_v = tl.load(own + r_v, mask=here, other=0)
        tl.store(new_mid_ptr + l_v, tl.load(mid_ptr + l_v, mask=lm, other=0) + s_v + b_v, mask=lm)


@triton.jit
def splice(dst_ptr, old_ptr, delta_ptr, runs_ptr, n_new, n_old, n_runs, runs_at, add_at, gone_at,
           n_gone, wide, BLOCK: tl.constexpr):
    """dst (n_new items) <- the old array (n_old items) and the added items (delta_ptr + add_at)
    by the runs at runs_ptr + runs_at (start, then from, n_runs each). An item is 1 << wide
    int32. With n_gone > 0 the items are entries of the occurrence lists: the long clauses with
    the numbers at delta_ptr + gone_at (n_gone,), ascending, are gone, and an old entry's clause
    number closes up by those below it (binary entries are negative and stay as they are; the
    added ones come with their new numbers). grid = (1, up to ceil(n_new * item / BLOCK)), the
    blocks strided (above)."""
    start = runs_ptr + runs_at
    source = start + n_runs
    add = delta_ptr + add_at
    gone = delta_ptr + gone_at
    n_ints = n_new.to(tl.int64) << wide
    n_blocks = ((n_ints - 1) // BLOCK + 1).to(tl.int32)
    for cb in range(tl.program_id(1), n_blocks, tl.num_programs(1)):
        base = cb.to(tl.int64) * BLOCK
        i_v = base + tl.arange(0, BLOCK)
        m = i_v < n_ints
        x_v = (i_v >> wide).to(tl.int32)
        first = (base >> wide).to(tl.int32)
        last = tl.minimum((base + BLOCK - 1) >> wide, n_new.to(tl.int64) - 1).to(tl.int32)
        # the lane's run: the last that starts at or before its item (run 0 starts at item 0)
        lo = _below(start, n_runs * 0, n_runs, first + 1)
        hi = _below(start, lo, n_runs, last + 1)
        r_v = _count_below(start, lo, hi, x_v + 1, m) - 1
        f_v = (tl.load(source + r_v, mask=m, other=0) + x_v
               - tl.load(start + r_v, mask=m, other=0)).to(tl.int64)
        part = i_v & ((1 << wide) - 1)
        kept = m & (f_v < n_old)
        o_v = tl.load(old_ptr + (f_v << wide) + part, mask=kept, other=0)
        a_v = tl.load(add + ((f_v - n_old) << wide) + part, mask=m & (f_v >= n_old), other=0)
        if n_gone > 0:
            moved = kept & (o_v > tl.load(gone))
            if tl.max(moved.to(tl.int32), 0) > 0:
                o_v -= _count_below(gone, n_gone * 0, n_gone, o_v, moved)
        tl.store(dst_ptr + i_v, tl.where(kept, o_v, a_v), mask=m)
