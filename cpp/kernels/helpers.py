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
