# The OpenCL backend — the GPU socket and the OpenCL kernels

> **Reader:** contributors and researchers — what was built to run the engine through OpenCL,
> what was checked and measured, and what is open. A dated research log; the guide is
> [OPENCL.md](../OPENCL.md).
>
> **Status:** current. Correct on CPU OpenCL devices, through PoCL's CUDA driver and on NVIDIA's
> own driver. The current rates are §17 and §18 (formulas past one buffer, an A100; §18 explains
> §17's two slower cells), §12 (an L4, before the row state was split) and §13 (a laptop CPU);
> §14 shows the CUDA path lost nothing. §7 to §10 are the steps that led there. §15 and §16: why
> the `cpu` mode installs PoCL 7.2, not PyPI's 3.0.
> **Measured:** 2026-11-13 to 2026-11-16, 2026-11-26 for §17, and 2026-11-30 to 2026-12-02 for
> §18. A WSL2 laptop with an RTX 4080
> Laptop (12 GB) and an i7-13800H: CUDA, PoCL 3.0 and 7.2 (CPU and CUDA drivers), Oclgrind
> 21.10, and Intel SDE 10.13 for §15. Colab L4s with NVIDIA's driver 580.82 (OpenCL 3.0) for §8,
> §9, §10 and §12. An Athena A100-SXM4-40GB with NVIDIA's driver 595.71.05 for §17 and §18.
> **Rule lives in:** `cpp/include/gpap/gpu_api.hpp` (the socket), `cpp/src/gpu_cuda.cpp` and
> `cpp/src/gpu_opencl.cpp` (the plugs), `cpp/kernels/bcp.cl` (the kernels).
> **Gated by:** `tests/engine/test_opencl_backend.py`, `tests/engine/test_opencl_pieces.py`, and
> every `engine` test under `GPAP_BACKEND=opencl` (in CI on PoCL's CPU driver, with no NVIDIA
> driver).

Origin: running entailed-clause mining inside a host that loads OpenCL C source and cannot load
Triton's binaries. [PORTABILITY.md](PORTABILITY.md) §6 had proposed the interface.

## 1. What was built (2026-11-13)

- **The socket.** Every device operation of the engine goes through `gpap::Gpu`: allocate,
  copy, launch a kernel by key with the Triton signature's arguments, and the rest. The CUDA
  plug holds what the engine used to call directly and is the only file that includes `cuda.h`.
- **The OpenCL plug** opens the OpenCL library at run time, so the build needs nothing new. Its
  first version had the scalar fixpoint kernel and the support kernels; WAVE and CLEAN followed
  the same day (§9). The trajectory (sampling) kernel is not ported and is refused by name.

## 2. The refactor changed nothing on CUDA

The no-change gate of [BENCHMARKING.md](../BENCHMARKING.md) §3, baseline build against this
one: `gpap_sample`, batch pinned at 20,000, one configuration, 20,000 models, seeds 5 and 6, on
`10.sk_1_46`, `27.sk_3_32`, `55.sk_3_46` and `7.sk_4_50`. All eight model files are
byte-identical, and the tests that passed before pass unchanged. Nor did it cost speed (§14).

## 3. The OpenCL kernels give the reference's answers, and CUDA's

On PoCL's CPU driver, compared exactly: conflict flags on every row and, on rows without a
conflict, the assignment and per-clause counts against the pure-Python reference; the raw
packed words and implication counts against the CUDA backend; the conflicting tuples of widths
1 and 2 against a brute-force enumeration; and the mined clause sets of `mine_entailed` and
`gpap mine` on both backends. A conflicted row may differ in its implication count, as the
kernel contract allows: only its flag is defined.

## 4. The tests can fail

Of thirteen bugs planted in `bcp.cl` one at a time (the sum field not updated, a contradiction
missed, a row offset dropped, a reduction that drops partial sums, and others), twelve fail a
test. The thirteenth, skipping the long clauses in `sound_rows`, cannot be caught here: the
scalar kernel never empties a long clause (it turns unit first, and pushing its last literal
conflicts).

## 5. Platform facts

- **WSL2 exposes no NVIDIA OpenCL**; the card is reachable through PoCL's CUDA driver (§7).
- **PoCL 3.0's CPU device:** OpenCL C 1.2, largest work group 4096, largest buffer 16 GiB of
  45 GiB, no sub-groups. The first engine of a process takes about 0.7 s, compiling `bcp.cl`.
- **The OpenCL constants** declared by hand in `gpu_opencl.cpp` equal the headers' values (all
  fifteen, checked against PyOpenCL's build).

## 6. Open

- The bit gathers' shape (64 columns per work item) is unmeasured.
- Sampling has no OpenCL kernel.
- No host other than libgpap's plug has loaded `bcp.cl`.
- Three WAVE details differ from Triton, unmeasured: a conflict stops the other lanes at the
  end of the wave, not at the next round; lanes find their segment by a linear search of the
  published bounds; the CLEAN restore deals whole trail literals to lanes where Triton flattens
  their segments.

## 7. On the GPU through PoCL's CUDA driver, and under Oclgrind (2026-11-13)

Three things had to change before a kernel ran on the card, none in `bcp.cl`'s logic:

- *A second LLVM in the process breaks PoCL's compiler.* With Oclgrind (LLVM 13) registered
  beside PoCL (LLVM 19), PoCL aborts on every kernel; `scripts/setup_opencl.sh` gives the
  loader a directory with PoCL alone.
- *PoCL's CUDA driver needs NVIDIA's `libdevice`,* which GPAP takes from the triton wheel.
- *A launch dimension past the first holds at most 65,535 groups.* The sampler's default batch
  failed; every launch is now one-dimensional (`GPAP_GRID_ITEM`). The CPU device had hidden it.

With CUDA pinned to its scalar kernel, the two scalar kernels do the same work on every row,
conflicted ones included, so implications per second is the same quantity on both backends.
Oclgrind with race detection reports nothing, and reports a removed row guard when one is
planted; its uninitialized-value plugin aborts on LLVM's `freeze`.

## 8. NVIDIA's own OpenCL: the first rates (2026-11-13, Colab L4)

NVIDIA's driver reports the L4 as OpenCL C 1.2, largest work group 1024, largest buffer 5.5 GiB
of 22 GiB. Method (`eval/profiling/backend_ab.py`): probing work, the same random literal pairs
at one pinned batch for every arm, best of three with the order alternated; 89 instances from
the five families unrolled 10 cycles, every arm reporting the same conflicting pairs. Geometric
means. Data: `$GPAP_RESULTS/opencl_l4_20261113/`.

- **The broadcast copies 4 columns per work item.** OpenCL scalar over CUDA scalar: 0.68 with
  16 columns, 0.92 with 4; 1, 2 and 4 are equal and 8 loses (0.88, 0.91, 0.88, 0.68 on 12
  instances). The reset was the difference: 2.10 of CUDA's time with 16, 0.93 with 4.
- **The work-group size does not matter** (256 against 64: 1.01).
- **CLEAN before WAVE.** The scalar-only backend ran at 0.40 of CUDA with WAVE and CLEAN (0.17
  past 100k clauses). On CUDA, CLEAN was worth 1.4 to 1.6 overall and 2.2 to 2.8 from 20k
  clauses; WAVE 1.4 overall and 1.9 past 100k.
- The scalar launch fell behind past 100k clauses (1.73 of CUDA's time); explained in §9.

## 9. The CLEAN and WAVE kernels (2026-11-13, Colab L4)

`bcp.cl` got the eight fixpoint kernels of `bcp.py`: scalar and WAVE, plain and CLEAN, both
packed splits. A WAVE row is a work group of 32 with Triton's atomics; what replaces the warp
shuffles is in `bcp.cl`. Its lanes race for the trail's order, so a conflicted row's counters
are not repeatable; the contract leaves that row unspecified. Of 16 planted bugs, 15 fail a
test; the last (not flagging the lane that empties a clause) cannot be caught, because the
lane that made the clause unit conflicts first.

§8's method on 15 of its instances across the size range (data:
`$GPAP_RESULTS/opencl_l4_wave_20261113/`):

- **OpenCL with WAVE and CLEAN ran at 0.73 of CUDA with both** (parity below 2k clauses, 0.56
  past 100k), against 0.33 for the scalar kernel alone. The ports are worth on OpenCL nearly
  what they are on CUDA: 2.2 against 2.8 times the plain scalar kernel.
- **A scalar row gets one work item, not a warp.** A warp per row brings the scalar launch past
  100k clauses from 1.58 to 1.07 of CUDA's time, so sharing a warp was §8's gap; but it loses
  below 2k clauses, where the scalar kernel is dispatched, and WAVE beats it above.
- **The dispatch threshold holds:** with CLEAN, WAVE is 1.5 to 2.8 times the scalar kernel from
  2k clauses up, and level below.
- The WAVE launch still took about 1.5 times CUDA's (2 past 100k clauses); found in §10.

## 10. Probing big formulas: where the time goes, and two changes (2026-11-14, Colab L4)

Widths 1 to 3 on formulas of 100k to 1.75M clauses, random tuples over the free literals, each
backend at its own batch. Data and scripts: `$GPAP_RESULTS/opencl_probe_ideas_20261114/`.

- **A chunk waits for its deepest row.** At width 1 the median probe implies 3 to 14 literals,
  the deepest 1,300 to 51,000, and the deepest 1% do 16% to 43% of the work. Sorting the tuples
  by a depth the host can compute (the sum of the literals' width-1 depths; rank correlation
  0.98 or more) gains up to 5.5 on OpenCL and 2.4 on CUDA, the most on the largest formulas.
- **OpenCL's batch is about half of CUDA's from 300k clauses up:** one buffer's size limit caps
  the trail (§12).
- **Change 1, kept: the lanes take their entries in step.** Lane i takes entries i, i + 32, ...
  of the flattened frontier, so all lanes issue their accesses together; before, they walked
  the segments one after the other, a memory round trip each. OpenCL over CUDA, geometric mean
  of six instances at each one's own batch: 0.47 to 0.81 (0.93 at one shared batch). Barriers
  cost nothing measurable (two extra per wave: 1.00).
- **Change 2, taken out: a probe queue.** A row pulls its next tuple as it finishes one and
  restores what it touched, so no row waits for a chunk. 2.0 to 3.2 times CUDA in chunks
  (geometric means by width), up to 9 on the largest; the rate levels off at about 1,000 rows.
  Removed on 2026-11-15 because `bcp.cl` follows the Triton kernels and Triton has no queue:
  GitHub issue 58 holds the design and the numbers, and the prototype is a patch in the data
  directory. *(2026-11-19: built in the Triton kernels and brought back here,
  [PROBE_QUEUE_FINDINGS.md](PROBE_QUEUE_FINDINGS.md). The "about 1,000 rows" came from arms that
  ran a quarter of the tuples, so it mixed rows with work per row; §3 there has the row count.)*

## 11. The review of the branch, and the gates it adds (2026-11-15)

A review of kernels, plugs, engine, tests and CI against the rule that `bcp.cl` matches the
Triton kernels in what a caller gets and in each kernel's logic. What it changed:

- **Launch shapes are declared:** the WAVE kernels carry `reqd_work_group_size(32, 1, 1)`.
- **The plug's three launch levers are gone,** their values settled by §8 and §9; one of them
  gave wrong answers without an error.
- **No NVIDIA driver needed:** libgpap opens libcuda at run time, so it builds and loads without
  it, and the Python faces and `gpap mine` / `gpap info` run on OpenCL without CUDA.
- **One automatic kernel choice per engine,** shared by reset and the sampler's pin.
- **CI can no longer pass without running a kernel:** a `bcp.cl` that does not compile fails the
  OpenCL tests instead of skipping them, and CI runs every `engine` test on PoCL's CPU driver.

Checked on the WSL2 laptop:

| check | result |
|---|---|
| `gpap mine --width 1 2 3` on s386, b03, b09 unrolled 25 cycles, CUDA against OpenCL | byte-identical clause files (193, 2,558 and 9,563 clauses) |
| widths 2 and 3 on s386 and b03 unrolled 5 cycles, both splits, WAVE and CLEAN (a new test) | the same conflicting tuples |
| the no-change gate on CUDA against the base commit (`gpap sample`, `gpap mine`) | identical model files and mined clauses |
| `pytest`, CUDA | 625 passed, 39 skipped |
| `GPAP_BACKEND=opencl pytest` | 508 passed, 156 skipped (104 sampling refused by name, 39 for want of `abc`, 13 `cuda_only`) |
| as CI: no CUDA, PoCL's CPU driver, `-m "(engine or opencl or core) and not slow"` | 179 passed |
| Oclgrind, every engine and mining test that needs no CUDA | 122 passed, no report |

Each new test was seen to fail on a planted bug.

## 12. Probing widths 1 to 3 past 100k clauses, after the review (2026-11-15, Colab L4)

The tree of §11 on an L4 with NVIDIA's own OpenCL, CUDA against OpenCL, both with WAVE and
CLEAN (`eval/profiling/backend_ab.py`): the same random tuples of 1, 2 and 3 free literals on
both, best of three. Fifteen formulas from 103k to 1.75M clauses: b14, b15, s15850.1, s35932,
s38584 (10 cycles), s35932 at 30 and b14 at 40 cycles; EPFL div, hyp, mem_ctrl; HWMCC 6s215rb0,
bj08amba2g4f3, bobsynthor, pdtswvibs8x8p0, texasparsesysp3 (10 cycles). Each backend at its own
batch, sized on a fresh engine (GitHub issue 56), then both at one shared batch. All 90 rows
reported the same conflicting tuples on both backends.

OpenCL's rate over CUDA's, tuples per second, geometric mean over the 15:

| batch | width 1 | width 2 | width 3 | the two past 1M clauses |
|---|---|---|---|---|
| each backend's own | 0.83 | 0.85 | 0.86 | 0.65 to 0.70 |
| one shared batch | 0.96 | 0.95 | 0.95 | 0.94 to 0.97 |

**The kernel is at parity; the batch is the gap.** At its own batch OpenCL has 0.59 of CUDA's
rows (0.45 to 0.52 on the sequential circuits, 0.67 or 0.68 on the rest): on all fifteen the
device's single-buffer limit (5.5 GiB, a quarter of the L4) caps the trail, the widest per-row
buffer at 4 bytes per variable. CUDA run at that batch keeps 0.86 to 0.90 of its rate.

**Kept as is (decided 2026-11-15).** Two ways past the gap are untried: the trail in more than
one buffer, and the probe queue (issue 58), after which the batch matters little (§10).
*2026-11-26: both are built. The row state is held in pieces (§17), and on formulas past one
buffer the queue's rows were still the limit's: 1.55× on 16 SAT Competition formulas.*

Data, scripts and logs: `$GPAP_RESULTS/opencl_l4_perf_20261115/`.

## 13. On the laptop's CPU, against its GPU (2026-11-15)

The tree of §11 on the WSL2 laptop: OpenCL through PoCL 7.2's CPU driver on the i7-13800H (20
threads; its device memory is WSL's 43 GiB of RAM) and through PoCL 7.2's CUDA driver on the
RTX 4080, each against CUDA on that GPU. §12's fifteen formulas, widths 1 to 3, one shared
batch (the GPU's), best of three; all 131 rows passed the checks.

OpenCL's rate over CUDA's on the laptop GPU, tuples per second, geometric mean over the 15:

| OpenCL on | kernel | width 1 | width 2 | width 3 |
|---|---|---|---|---|
| the GPU, PoCL's CUDA driver | WAVE + CLEAN | 0.87 | 0.89 | 0.89 |
| the CPU | SCALAR + CLEAN | 0.27 | 0.25 | 0.25 |
| the CPU | WAVE + CLEAN, the automatic choice | 0.13 | 0.11 | 0.11 |

- **The CPU probes at a quarter of the laptop GPU** with SCALAR (0.15 to 0.53 by formula).
- **On the CPU SCALAR is the faster kernel at every size**, but the automatic choice, made for
  GPUs, takes WAVE from 2,048 clauses: WAVE runs at 0.43 to 0.48 of SCALAR on the fifteen, and
  at 0.24 to 0.49 on each of the 24 seq formulas at width 2 (942 to 587k clauses).
- **More rows buy the CPU little, and its budget is the host's RAM.** Uncapped, the core
  budgets 0.8 of the device's memory; this run capped it (`GPAP_VRAM_BUDGET_MIB=16384`). At its
  own batch under that cap, twice the GPU's rows, SCALAR gains 4%.
- **PoCL's CUDA driver** gives 0.87 to 0.89 of CUDA at equal rows, below NVIDIA's own OpenCL
  on the L4 (§12).
- **Kept as advice (decided 2026-11-15).** The automatic choice and the budget stay as they
  are; [OPENCL.md](../OPENCL.md) tells a CPU user to pin SCALAR and cap the budget.

Data, scripts and logs: `$GPAP_RESULTS/opencl_local_cpu_20261115/`.

## 14. The CUDA path is as fast as before the socket (2026-11-16)

The base commit (9bb462d) against the tree of §13, each with its own libgpap, on the CUDA
backend of the WSL2 laptop's RTX 4080; the two arms back to back with the order alternated
([BENCHMARKING.md](../BENCHMARKING.md) §1b), each scored by its best repetition.

| work | cells | branch over base | check |
|---|---|---|---|
| probing, widths 1 and 2, WAVE + CLEAN, 65,536 random tuples at a pinned batch | div, bobsynthor, s35932 (10 cycles), b14 (40 cycles): 172k to 1.69M clauses | geometric mean 1.001 (0.980 to 1.014), 3 reps | the same conflicting tuples on both |
| sampling, `gpap bench`, `--portfolio b8`, seed 5, `--k-cap 49152`, 20,000 models | 10.sk_1_46, 27.sk_3_32, 55.sk_3_46, 7.sk_4_50; b03 and b12 at 25 cycles | geometric mean 1.03 (0.86 to 1.17), 3 reps | the same model counts on both |

The sampling cells are short, and one arm's own repetitions spread by up to 40%. The two
farthest from 1, b03 (0.86) and 7.sk_4_50 (1.17), were run eight more times each: best of eight,
0.99 and 0.94; median of eight, 1.17 and 1.06. The sign changes with the statistic, so neither
is a difference. Data, scripts and logs: `$GPAP_RESULTS/cuda_nochange_perf_20261116/`.

## 15. PoCL 3.0 miscompiles the WAVE kernels for AVX-512 processors (2026-11-16)

The first CI run of the OpenCL job died with a segmentation fault at the first WAVE test
(`test_clean_mode.py::test_state_identity_fuzz[16-wave]`), after 21 tests on the scalar kernels
passed. Its runner was an Intel Xeon Platinum 8573C, for which PoCL 3.0 (pip's, LLVM 14)
compiles `icelake-client` code, with AVX-512. The next run drew an AMD EPYC 9V74, compiled as
`znver3`, without AVX-512, and passed: the job's outcome depended on the runner's processor.

On the laptop, whose processor has no AVX-512, the crash reproduces under Intel's emulator (SDE
10.13) posing as an Ice Lake client: the process writes 4-byte words through an unmapped
128-byte block, 32 words, the size of one of the WAVE kernels' local arrays. Oclgrind reports no
out-of-bounds access on the same tests (§11). The WAVE tests of `test_clean_mode.py` under SDE:

| PoCL | emulated processor | work-group method | result |
|---|---|---|---|
| 3.0 (pip) | Ice Lake client (AVX-512) | default (the loop vectorizer) | crash |
| 3.0 (pip) | Haswell (AVX2) | default | the fuzz test passes |
| 3.0 (pip) | Ice Lake client | `repl` (work-item replication) | 4 of 4 pass |
| 7.2 (conda-forge), CPU driver | Ice Lake client | default | 4 of 4 pass |

**Rule:** `scripts/setup_opencl.sh env cpu` sets `POCL_WORK_GROUP_METHOD=repl`. PoCL 7.2, which
the `cuda` mode installs and §13 measured, needs nothing. *(Superseded the same day by §16: the
`cpu` mode installs PoCL 7.2.)*

Data and logs, CI's included: `$GPAP_RESULTS/pocl_avx512_20261116/`.

## 16. PoCL 3.0 cannot compile for a processor newer than its LLVM (2026-11-16)

With §15's setting, CI passed on an AMD EPYC 7763 (`znver3`), then failed when the same job ran
again on an AMD EPYC 9V45 (Zen 5): PoCL 3.0's LLVM 14 does not know the processor, `bcp.cl`
does not compile ("unknown target CPU 'generic'"), and no engine opens. GitHub's runners mix
Intel Xeons with AVX-512 and AMD EPYCs of several generations, so PoCL 3.0 passes or fails by
the runner drawn, and PyPI has no newer PoCL.

conda-forge's PoCL 7.2 compiles the kernels for the nearest of a few processor variants built
into it (`haswell` on the laptop) rather than for the exact processor. On the laptop, installed
by the new `cpu` mode, it passes CI's selection (204 passed, 22 skipped); under SDE as an
AVX-512 processor it passes the WAVE tests with its default settings (§15).

**Rule:** `scripts/setup_opencl.sh cpu` installs PoCL 7.2's CPU driver and the ICD loader from
conda-forge, and `env cpu` sets nothing else.

Data and logs: `$GPAP_RESULTS/pocl_avx512_20261116/`.

## 17. The row state in pieces (2026-11-26, issue 68, Athena A100)

**What changed.** A device limits one buffer's size, and NVIDIA's limit is a quarter of the
card, so the OpenCL batch was the rows one buffer holds of the widest per-row buffer, often far
below what memory holds (§12). The row state (packed words, bitmap, trail) is now allocated as
row buffers (`Gpu::alloc_rows`), which the plug holds in up to as many buffers of whole rows as
it takes to hold the whole device, at most 16 (4 on NVIDIA). A kernel takes every piece and
finds a row's piece once, before any loop. Every other buffer stays one buffer under the limit:
a caller's per-row buffers bound the batch at one buffer's rows, a readout slice and a queued
launch's job matrix are cut to fit. The Triton kernels and the CUDA plug are unchanged.
*2026-12-02: the bitmap is one buffer again, since it never needed a second (§18).*

Two costs showed on the first runs and were removed. A 64-bit division to find a row's piece
cost 8 to 19% on chunked sweeps whose batch did not change, where a row is one short probe and
every reset's broadcast pays it once per work item: the piece is now found by compares the
compiler unrolls. The kernels built for four pieces still cost 2 to 9% there, so the plug
builds bcp.cl twice when it first opens the device: for one piece, which every launch whose row
buffers are each one buffer runs, and for the device's pieces (a device where that build fails
takes one piece).

**Same answers.** On the final code: on the A100 (NVIDIA's driver 595.71.05) the host
suite (664 passed), CUDA (892 passed, 1 skipped), NVIDIA's OpenCL (735 passed, 158 skipped) and
the pieces and backend tests three more times (45 passed each); on the laptop PoCL 7.2's CPU
driver (CI's selection, 369 passed) and Oclgrind (the pieces and backend tests, 26 passed, no
report). `tests/engine/test_opencl_pieces.py` lowers the limit (`GPAP_OPENCL_MAX_BUFFER`) until
a batch spans many pieces and compares every answer with the same calls in one buffer; planted
bugs in the kernels' piece arithmetic, the plug's transfers, its kernel-argument marks and slots
and its choice of program each fail it. Its children run in processes of their own, and
Oclgrind empties its report whenever a process creates a context, so each child writes a report
of its own, which the test reads: a planted off-by-one in the piece arithmetic is reported
there as an invalid write. Every rate comparison below also compared the conflicts of the first
16,384 tuples across the arms: identical in all of them.

**Probing on the queue** (the default; `$GPAP_RESULTS/rowpieces_20261126/`, `perf68.py`). The
16 SAT Competition 2024 formulas where the one-buffer bound left OpenCL's queue fewer rows than
memory, estimated from the census of issue 68. Random tuples of the free literals, width 1 and
2, an 8 s budget after a 1 s warm-up, OpenCL main against the branch and CUDA (branch) beside,
2 runs each alternated (dev profile); medians:

| formula | long clauses | OpenCL rows, main → branch | branch / main (w1, w2) | branch / CUDA (w1, w2) |
|---|---:|---|---|---|
| REGRandom-K4-L3-Seed40 | 11.15M | 237 → 733 | 2.90, 2.70 | 0.95, 0.93 |
| test_v7_r17_vr5_c1_s25451 | 1.56M | 1,694 → 3,794 | 1.22, 1.26 | 0.82, 0.86 |
| bmc_QICE_snp_vld_30 | 9.50M | 279 → 488 | 1.43, 1.42 | 0.56, 0.54 |
| Timetable_C_392_E_62_Cl_26_S_28 | 1.36M | 1,951 → 4,096 | 1.34, 1.34 | 1.01, 0.92 |
| REGRandom-K4-L2-Seed35 | 2.79M | 949 → 2,925 | 2.60, 2.25 | 0.96, 0.96 |
| g2-T93.2.1 | 6.72M | 394 → 789 | 1.68, 1.04 | 0.66, 0.41 |
| circuit_32in32out_with_500gates | 2.02M | 1,314 → 4,058 | 2.12, 2.08 | 0.44, 0.50 |
| FmlaEquivChain_4_8_8 | 1.87M | 1,419 → 3,810 | 1.26, 1.20 | 1.01, 1.03 |
| oisc-subrv-sll-nested-11 | 17.46M | 151 → 324 | 2.05, 2.01 | (a few thousand tuples) |
| hwmcc17miters-oski15a08b00s | 1.72M | 1,539 → 2,507 | 1.30, 1.21 | 0.81, 0.91 |
| T105.2.0 | 5.97M | 443 → 884 | 1.82, 1.59 | 0.69, 0.63 |
| Nb13T165 | 3.45M | 767 → 1,662 | 1.25, 1.20 | 0.96, 0.98 |
| hwmcc17miters-6s281b35 | 6.67M | 397 → 916 | 2.13, 2.10 | 0.75, 0.76 |
| Kakuro-easy-097 | 16.65M | 159 → 488 | 2.39, 2.40 | 0.77, 0.78 |
| spg_200_316 | 1.59M | 1,663 → 4,096 | **0.63, 0.54** | 0.23, 0.12 |
| 64_25 | 4.08M | 547 → 886 | 1.44, 1.05 | 0.62, 0.47 |

The branch over main: geometric mean **1.55×** over the 32, from 1.04 to 2.90 on 15 of the 16
formulas. Main's rows were bounded by one buffer on all 16, the branch's by memory, or by the
queue's 4,096 rows where OpenCL cannot say how many the device runs.

**spg_200_316 is the exception, and an OpenCL one.** Pinning the queue's rows on the branch
(width 1, then 2): 3,072 rows 2.75M and 0.42M tuples/s, 3,456 3.35M and 0.48M, 3,840 3.41M and
0.53M, 4,096 1.15M and 0.57M; 4,096 rows with a 5 GiB limit (5 smaller pieces of the packed
words, 2 of the trail) 2.79M and 0.57M; main at 1,663 rows 1.81M and 1.06M. CUDA at the same
3,072 and 4,096 rows runs 3.0M at width 1 and 3.4M to 3.8M at width 2. So at width 2 NVIDIA's OpenCL queue slows on
this formula once about 3,000 rows run, and at width 1 only at 4,096 rows in the default
layout; the pieces themselves cost nothing there (3,072 rows in 4 pieces ran as in 2). No
smaller row count is a general fix: at 2,048 rows `circuit_32in32out` and
`REGRandom-K4-L2` run 0.67 and 0.75 of their memory batch (campaign `r68_diag`). Not explained;
open as GitHub issue 89.
*2026-11-30: explained, and not an OpenCL one: the queue stopped growing its blocks at 50 ms,
and each launch waited on one deep tuple (§18).*

**Chunks** (`GPAP_QUEUE=0`, the path of checks that read row state), 11 cells of
`relaxed_20261126/cnf/`: where main's batch was bound by one buffer (the `seq` and `hw` cells,
`epfl_mem_ctrl`) the branch's is bound by memory, at 1.01 to 1.45× main's rate (b14 1.41 and
1.40, b15 1.45 and 1.31); where the cap bound both (`comb_c6288`, `texasifetch1p8`,
`ProcessBean`), 1.00 but for `comb_c6288` at width 1: 0.94 in each of three campaigns (1.00 at
width 2), though it runs the one-piece kernels, which compute as main's do; the cause is not
found. Geometric mean 1.10×. *2026-11-30: the spread of its runs; the one-piece kernels compile
to main's code (§18).*

OpenCL against CUDA on the queue is now 0.72 (geometric mean, 0.47 on main): what is left is
the kernel on these formulas, not the rows.

**Bigger formulas.** The row state no longer bounds the batch at one buffer on a device whose
total is at most 16 times its limit. In order, what stops a bigger formula next: the packed
envelope (issue 49: 2N up to 2^24, 8.4M variables, with clauses up to 255 literals); the memory
a row takes (issue 50: the trail is its largest term on many formulas); one row in one piece
(4 bytes a long clause: 1.47 billion on an L4); and the formula's own buffers, still one buffer
each: the occurrence lists at 4 bytes an entry (1.47 billion on an L4, 1 billion on a T4), under
the int32 CSR's 2^31 on every card, where a formula leaves room for about ten rows.

Data, scripts and logs: `$GPAP_RESULTS/rowpieces_20261126/` (campaigns `r68_smoke`, `r68_main`,
`r68_diag`, `r68_final`, `r68_last`, `r68_last2`; the rates above are `r68_final`'s unless
marked, and `r68_last2` ran the suites and six of them again on the final code, within 3% of
them).


## 18. The two slower cells, and the row state after issue 89 (2026-11-30 to 2026-12-02, A100)

**The one-piece program is the kernels' code before the split.** NVIDIA's compiler (driver
595.71.05) turned each of the 21 kernels of the one-piece build into PTX with main's
instruction mix and register count, and no stack: with one piece `gpap_row` is the base pointer
plus the row's offset, and its struct folds away. The builds for four and sixteen pieces add the
compares and, in some kernels, registers; the queue's WAVE kernel keeps main's 64 registers and
spills 8 bytes to the stack at four.
So `comb_c6288`'s 0.94 at width 1 (§17) was not the code: in six alternated runs of three
timings each the branch ran 0.993 of main at width 1 and 1.001 at width 2, and both arms' runs
spread from 65M to 77M tuples a second at width 1. (Campaign `r68_why`, `scripts/ptx68.py`.)

**`spg_200_316` was the queue's block rule, not OpenCL** (issue 89). Each of its launches took
about as long as its deepest tuple, whatever its size, so §5's rule stopped growing blocks once
a launch took 50 ms, at the second block, and every launch then waited on one tuple. The
branch's larger batch changed where the blocks stopped, which is what showed it; main and CUDA
paid it too. With the rule's stop raised to 1 s (tuples a second, the §17 harness, two runs of
two, campaign `r68_why2`):

| formula, width | OpenCL main | OpenCL branch | CUDA (branch) |
|---|---|---|---|
| spg_200_316, 1 | 1.81M → 11.8M | 1.15M → 11.9M | 4.97M → 12.6M |
| spg_200_316, 2 | 1.06M → 9.46M | 0.57M → 10.6M | 4.76M → 11.1M |
| 64_25, 2 | 1.13M → 1.20M | 1.25M → 1.68M | 2.60M → 2.68M |
| g2-T93.2.1, 2 | 0.89M → 0.97M | 0.97M → 1.58M | 2.29M → 2.37M |

With that stop the branch ran 1.00 to 2.23 times main on all five formulas of the run, both
widths: §17's two width-2 losses were the same rule. The fix is issue 89's
([PROBE_QUEUE_FINDINGS.md](PROBE_QUEUE_FINDINGS.md) §13): a call without a time budget now
launches full blocks; one with a budget keeps §5's rule until a stop inside the kernel lands.

**Two split paths could never run, and are gone (2026-12-02).** A trail row (4 bytes a variable
and the trail's slack) is wider than sixteen bitmap rows (a bit a literal), and a row buffer
spans at most sixteen pieces, so every batch the trail's pieces allow keeps the bitmap in one
buffer; and the engine moves a row buffer's bytes a row at a time, so no transfer crossed a
piece. The bitmap is one buffer again, counted whole by the batch rule, which leaves every batch
as it was, and the plug refuses a transfer across pieces rather than stitching one that nothing
ran. The queue's job blocks, cut to one buffer, are now tested, and the constants the plug and
`bcp.cl` share are checked against each other.

**On the full-block queue (2026-12-02).** Main `0647097`, with issue 89's fix, against the
branch with the fixes above, on the A100 of §17:
- Same answers: the host suite (707 passed), CUDA (935 passed, 2 skipped), NVIDIA's OpenCL (778
  passed, 159 skipped), and the pieces and backend tests three more times (48 passed each).
  Every comparison below found the same conflicts in every arm.
- Without a time budget (`qt_ab.py`: random tuples of up to 8,192 free literals, a call that
  ends on its count; 262,144 tuples, 16,384 on the four formulas past 13M clauses, and two runs,
  and 4,194,304 tuples and five runs on the six formulas whose calls were shortest, where a
  stall of a few milliseconds set the median): the
  branch ran **1.52×** main over the 32 cells of §17's table (geometric mean), 0.99 to 2.22;
  `spg_200_316` 1.17 at width 1 and 1.43 at width 2. OpenCL against CUDA: 0.80.
- Under §17's 8 s budget, where §5's rule still holds launches to 50 ms: 1.53× (§17: 1.55), and
  `spg_200_316` still 0.63 and 0.54, the rule's cost. A budgeted call is freed by a stop inside
  the kernel (issue 94), not by the pieces. OpenCL against CUDA: 0.72, main 0.47, counted over
  all 32 cells as §17 counts it.
- Chunks: 1.10× over §17's 22 cells. `comb_c6288` at width 1 read 0.94 again there, and 0.994
  and 1.000 in two cells of its own with the arms' order changed. Its rate at width 1 moves
  between about 64M and 77M tuples a second from run to run on both arms, while the control,
  `hw_texasifetch1p8`, holds within 1%; over 18 runs of each arm in five campaigns the branch's
  mean is 0.98 of main's. It runs the one-piece kernels, which compile to main's code; the swing
  itself is not explained.

**Wider probes and checks (2026-12-02).** The same formulas, main against the branch at
`1d47aa3`, probe tuples and flags-only checks of 5, 10, 20 and 50 literals, no time budget
(131,072 tuples or 8,192 checks a call, three runs; `qt_ab.py` items p5 to p50 and c5 to c50):
- The same answers in every cell, on all three arms.
- Probes ran 1.49 to 1.52× main by width, checks 1.20 to 1.34× (geometric means over 15
  formulas), 1.37× over their 120 cells. `oisc-subrv-sll-nested-11`, at about a thousand tuples
  a second, ran out of its cell's time after one run of main and two of the branch: 1.89 to
  2.00× at every width, with the same answers, and is left out of the means.
- By medians 18 cells ran below main. Two were probe cells whose fastest run beat main's. The
  other 16 were checks: 0.74 to 0.90 where a call took 1 to 5 ms on `FmlaEquivChain_4_8_8`,
  `spg_200_316` and `Timetable_C_392_E_62_Cl_26_S_28` (widths 5 to 20), and 0.93 to 0.99 on
  `Nb13T165`, `circuit_32in32out_with_500gates` (widths 20 and 50), `test_v7_r17_vr5_c1_s25451`
  and `hwmcc17miters-xits-iso-oski15a08b00s`.
- The queue's rows are the cause, not the pieces. A queued call starts by copying the bitmap
  into each of its rows, a cost per call that grows with them, and on these seven formulas the
  branch's batch gives the queue 1.6 to 3.1 times main's rows. Pinned to main's rows, the
  branch's checks ran as main's
  or faster: on `FmlaEquivChain_4_8_8` at width 5, 2.39 ms a call against main's 2.38, and 2.76
  at its own rows; on `Nb13T165` 5.29 against 5.29, and 5.69 (`rowcost.py`, 15 calls a point,
  campaign `r90r`). A call of hundreds of thousands of sets, like the probes here, earns the
  copy back.

Data, scripts and logs: `$GPAP_RESULTS/rowpieces_20261126/` (campaigns `r68_why`, `r68_why2`,
`r90`, `r90b`, `r90w`, `r90r`; `scripts/athena90.sh`, `scripts/qab_cmp.py`, `scripts/rowcost.py`,
and `scripts/qt_ab.py`, a copy of issue 89's harness).
