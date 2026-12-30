# Changelog

> **Reader:** users and packagers of GPAP — what each release adds, changes or breaks.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The C library
follows the rule in [CONTRIBUTING.md](CONTRIBUTING.md): an ABI break moves its soname, an additive
change to its C ABI does not.

## Unreleased

libgpap 0.6.0 moves the soname to 3: rebuild C and C++ callers, and host plugs, against it.

### Engine
- ABI break, soname 3 (libgpap 0.6.0): the packed word's layout follows from the formula
  (issue 49). An int32 word's split is derived from the variable count and passed to the kernels
  at launch, where two splits were compiled in, and a formula whose longest clause does not fit
  runs on an int64 word instead of being refused. `gpap_packed_shift` replaces
  `gpap_packed_envelope` (Python: `packed_shift` for `packed_envelope` and `clauses_envelope`;
  C++: `packed_shift` for `is_supported`; `BCPEngine(force_shift=)` for `force_wide=`);
  `gpap_row_bytes` and `gpap_compute_k_safe` take the layout (no default in C++, keyword-only in
  Python: a 0.5 call fails); `gpap_packed_rows` fills int64 words; `force_shift` takes any int32
  split or 32, the int64 word, and `GPAP_SHIFT` pins one for every engine. A host plug updates
  its launches: kernel keys name the word (`.p32`, `.p64`), every kernel that reads one takes the
  split last, and `bcp.cl` compiles a second time for the int64 word (`-D GPAP_WORD64`). Measured:
  [docs/findings/PACKED_WORD_FINDINGS.md](docs/findings/PACKED_WORD_FINDINGS.md).
- `gpap_engine_update_clauses` removes clauses from a live engine and adds others in one step, for
  example to put a shortened clause in place of its original (issue 131). A clause is named by its
  id, which never changes and is never given again; `gpap_engine_clause_ids` lists them in the
  column order of the per-clause readouts, and `gpap_engine_clauses_from` those from an id on, with
  their marks. C++ `Engine::update_clauses`, `clause_ids` and `next_clause_id`, and
  `Prober::update_clauses`; Python `LiteralProbe.update_clauses`, `clause_ids`, `next_clause_id`.
- A change of an engine's clauses, `gpap_engine_add_clauses` included, uploads the change and not
  the formula: the device makes the new lists from the old ones (issue 131), where the host built
  the whole formula again on one core. Same results. Three support kernels more (`occ_runs`,
  `occ_shift`, `splice`), which a host plug finds in `opencl_launch.hpp`; a plug without them gets
  the rebuild. `GPAP_SPLICE=0` always rebuilds.
- `gpap_vivify` can act on the engine's own clauses (issue 131), off by default: `replace` puts each
  shortened clause in place of the one it came from, and `mark` puts the caller's number on every
  clause of three or more literals the call used, which `gpap_engine_clause_marks` reads, so a
  caller can drop the clauses no call uses any more. `gpap_vivify_stats` gains `assumed`, the
  literals set by assumption, which now also count as `gpap_counters::decs`. Both structs grew, and
  the vivify kernels take one more buffer and one more scalar, which a host plug passes on. C++
  `VivifyOptions::mark` and `replace`, `Engine::clause_marks`; Python `BCPEngine.vivify(mark=,
  replace=)`, `clause_marks`, `clause_ids`, `next_clause_id` and `update_clauses`.
- In `gpap_vivify` a clause no longer than the window shares no propagation, so it runs without the
  shared step, and a launch of such clauses takes one row a clause where it took two. Same results.
- Under a memory limit, a queued call (a probe sweep, a flags-only check, `gpap_vivify`) keeps the
  rows of a bigger call before it, where it gave them back and filled its own again, and
  `gpap_assume_units` keeps them too. Only while no other engine of GPAP's own holds memory on the
  device: trim an engine (`gpap_engine_trim`) before creating another, and reset it before a
  `gpap_engine_apply` that follows a queued call. And a limit lowered below what an engine holds no
  longer refuses its every later call.

### Command line
- `gpap gate`, in a checkout: builds an old and a new version, gives both the same inputs, and
  compares every answer of the library, on real formulas fetched by hash and on random ones, which
  are also held to a pure-Python propagator (issue 135).

### Repository
- The TACAS 2027 evaluation and the comparison with other samplers moved to a repository of their
  own (issue 105; [docs/papers/README.md](docs/papers/README.md)): `eval/`, the `eval` extra,
  `scripts/fetch_benchmarks.sh`, and the benchmarks no test, example or gate reads. The releases up
  to 0.5.0 keep them.
- The README and the guides present GPAP as a library, with sampling as one of its uses; the sampler's
  options and recording are in [docs/SAMPLING.md](docs/SAMPLING.md).
- `gpap.circuits.abc_backend` loses `simplify_bench_abc`, `write_bench_from_aig` and
  `bench_equiv_check`, which only the evaluation used.

## 0.5.0 — 2026-12-14

libgpap 0.5.0 moves the soname to 2: rebuild C and C++ callers against it. gpap no longer
depends on torch. New: a memory limit, a job queue for probe sweeps and flags-only checks, the
width-1 failed-literal fixpoint and vivification in the core, and embedding in a host's build.

### Engine
- ABI break, soname 2 (libgpap 0.5.0): entry point 1's decision matrix is int32, as every other
  literal input (issue 47). `gpap_engine_apply_dev` and `gpap_engine_trajectory_dev` take a typed
  `const int32_t *`, so an int64 caller fails to compile in C++ and warns in C. A chunked check
  or probe sweep counts 4 bytes a literal for it, not 8. C++ `Engine::apply` takes
  `std::vector<std::int32_t>`; Python converts any integer dtype, and refuses a libgpap of
  another version than its bindings.
- Queued probe sweeps and flags-only checks with no time budget give every launch all the sets
  one launch may take, instead of growing launches until one takes 50 ms: a launch waits once
  for its slowest set, so on formulas with deep sets every short launch waited on it (issue 89).
  Same results; their launches no longer depend on the clock, so a call repeats them. On an
  A100 these calls ran 1.06 to 1.41 times as fast as before (geometric means over circuits and
  SAT Competition formulas, CUDA and OpenCL), and up to 17 times on the issue's formula
  ([docs/findings/PROBE_QUEUE_FINDINGS.md](docs/findings/PROBE_QUEUE_FINDINGS.md) §13). One
  launch on a formula with deep sets can now run for minutes.
- A queued launch stops itself at its deadline where the device has a clock that passes a check
  when the device is first opened: every CUDA device and, on OpenCL, NVIDIA's driver, whose
  `%globaltimer` counts nanoseconds (issue 94). Only a clock whose rate is stated counts, so
  other OpenCL devices, PoCL's CPU driver among them, have none (issue 100). So a call
  with a `seconds` budget, mining at its default budget among them, and every call on a GPU
  whose kernel watchdog kills long launches (CUDA's report, NVIDIA's OpenCL extension) take full
  launches too. A budget ends a call within a set of its deadline, with the sets that
  finished; on a watchdog GPU a launch runs for a slice (1 s, half of Windows' 2 s TDR) and the
  next resumes it. Same results. A call whose launches cannot stop (any other OpenCL device,
  where another vendor's GPU also counts as having a watchdog, or `GPAP_QUEUE_CLOCK=0`) keeps
  the 50 ms rule. `gpap_engine_clock_hz` (C++ `Engine::clock_hz`, Python `Engine.clock_hz`) and
  a line of `gpap info` say whether an engine's launches can stop (issue 100). Each
  queued kernel is built twice, and a launch with no deadline runs the plain build, whose
  machine code is the kernel's before the stop, so calls with no deadline pay nothing for it
  (issue 99). On an A100, sweeps under a 1 s budget ran 1.05 (CUDA) and 1.07 (OpenCL) times as
  fast (geometric means over 21 formulas), up to 2.2 and 2.6 times on formulas with deep sets
  ([docs/findings/PROBE_QUEUE_FINDINGS.md](docs/findings/PROBE_QUEUE_FINDINGS.md) §14). `GPAP_QUEUE_WATCHDOG=0|1` overrides
  what the device reports, `GPAP_QUEUE_CLOCK=0|1` whether it has a clock (0 also compiles the
  OpenCL kernels without one, for the whole process), and `GPAP_QUEUE_SLICE` sets the slice; a
  malformed value refuses the call, or on OpenCL a malformed `GPAP_QUEUE_CLOCK` the engine.
- On OpenCL the packed words and the trail are held in as many buffers of whole rows as the
  device's one-buffer limit requires, up to 16, so memory, not that limit, sets the batch on big
  formulas (issue 68); the bitmap, always narrower, stays one buffer. Probe sweeps on 16 SAT
  Competition formulas past the limit run 1.52 times as fast on an A100 without a time budget
  (geometric mean, 0.99 to 2.22) and 1.53 times under one, where one formula, spg_200_316, stays
  slower until a budgeted launch can stop inside the kernel; chunked sweeps 1.10 times; probes
  and checks of 5 to 50 literals 1.37 times; the same results. A queued call of a few
  milliseconds on a formula with a large bitmap can run up to a quarter slower: each call copies
  the bitmap into all of the queue's rows, which are now more
  ([docs/findings/OPENCL_FINDINGS.md](docs/findings/OPENCL_FINDINGS.md) §17, §18).
  Every other buffer stays under the limit, the queue's job blocks and readout slices included.
  Where nothing is split, the kernels are the one-piece build, as before.
  `GPAP_OPENCL_MAX_BUFFER` lowers the limit, for tests. CUDA is unchanged.
- `gpap_probe_fixpoint` runs the width-1 failed-literal fixpoint in the core (issue 74): every
  free literal probed and the negation of each failed one folded into the baseline, until no
  free literal fails. A fold happens between launches, in place on the queue's rows (a new
  `rebase` kernel rewrites what the fold changed), and is followed by the literals it can have
  made fail. Same root as the old rounds on 47 formulas, 1.45 times as fast over them (geometric
  mean): 26 times on `1-ZC-1024-K-117` and 23 on `rook-42-0-1`, where chains of failed literals
  took a round per link; up to half as fast where many small folds, or one large one, cost more
  than the probes they save
  ([docs/findings/FIXPOINT_FINDINGS.md](docs/findings/FIXPOINT_FINDINGS.md) §5). The failed list is
  a function of the formula, the same on every device, batch and memory limit unless a budget
  cuts the call. C++
  `Prober::fixpoint`, Python `LiteralProbe.fixpoint`; `gpap_probe_fixpoint_stats_get` reports
  passes and folds. On OpenCL it folds on the queue's rows too (the `rebase` kernel is in
  `bcp.cl`), three times as fast as in chunks there
  ([docs/findings/FIXPOINT_FINDINGS.md](docs/findings/FIXPOINT_FINDINGS.md) §9), and marks and
  keeps states as below (§10).
- The fixpoint's probes mark and keep states (a new probe kernel): a literal that was true
  in a state which did not conflict is not probed again at that root, and in a pass a row sets
  the next literal on the state it already has, where each call's own test launch shows that
  pays. Same root and same failed list on every formula measured; how much faster, per GPU, is
  in [docs/findings/FIXPOINT_FINDINGS.md](docs/findings/FIXPOINT_FINDINGS.md) §7, and less on a
  GPU whose kernel watchdog keeps launches short (§8).
  `gpap_fixpoint_stats` gains `marked`, the probes a mark answered (Python
  `FixpointResult.marked`); `GPAP_MARKS=0` and `GPAP_PACK=0` switch the two off for A/Bs.
- Mining's width 1 is that call. Its units are a different list than the rounds found (the same
  root), so a run's mined counts change; `rounds[1]` counts passes, and `candidates[1]` equals
  `probed[1]`.
- The WAVE kernel's atomics are relaxed, and two barriers per propagate order a row's threads
  instead of a GPU-wide fence around every atomic. With WAVE running, the sampler is 1.4 to 1.5
  times as fast on an A100 and 1.2 times on a T4, and the queued sweeps 1.1 times on the A100;
  every result is the same ([docs/findings/KERNEL_AB_FINDINGS.md](docs/findings/KERNEL_AB_FINDINGS.md),
  issue 51). The scalar kernels and the dispatch rule are unchanged.
- Probe sweeps (`gpap_probe_*`, `LiteralProbe`, mining) and flags-only assumption checks
  (`gpap_check_sets` without assignments or sat counts) run on a job queue, on both backends: a
  few rows of state, each taking set after set and restoring what it touched, so a launch no
  longer waits for its deepest set. Same results in the same order, 1.8 to 3.8 times the
  chunked sweep at widths 1 to 3 (geometric means over four benchmark sets;
  [docs/findings/PROBE_QUEUE_FINDINGS.md](docs/findings/PROBE_QUEUE_FINDINGS.md), issue 58).
  Mining, which has a time budget, can prove more clauses in it.
- The queue runs the WAVE kernel unless `GPAP_KERNEL` or `gpap_engine_set_mode` pins one.
  `GPAP_QUEUE=0`, or `GPAP_CLEAN=0`, runs the sweeps in chunks as before.
- Changed meanings: `seconds` in `gpap_probe_options` is checked between launches, and `batch`
  (like `chunk` of `gpap_check_sets`) is the rows of state a launch uses. After a queued call
  the engine is as after `gpap_engine_reset` to the queue's rows, so a readout reads the
  baseline rather than the last chunk.
- New in the ABI: `gpap_engine_queue_stats` (launches, sets and the kernel the queue
  ran); in Python, `Engine.queue_stats()` and `queue_mode()`.
- `gpap_engine_add_clauses` adds clauses to a live engine instead of building a new one (issue
  65): the engine then answers as one built on all its clauses would, every assumed unit still
  assumed, and old clauses keep their indices. One upload of the grown formula per call, so it
  takes clauses in batches. The rows go, and a sampler made on the engine before refuses to run;
  a refused add changes nothing, and one that fails later keeps the old formula whole. C++
  `Engine::add_clauses` and `Prober::add_clauses`; Python `LiteralProbe.add_clauses`.
- Mining keeps one probe engine for every width, adding a width's clauses to it in place of a
  rebuild. A device error in stage 2 of a sampling run, outside its sweeps, keeps stage 1's
  clauses, tested and reported, with the error in the `mined` record's `stage2_error`; and
  mining's counter reads can no longer raise past its handler (issue 67).
- Python's `Engine.num_clauses`, `num_long` and `num_vars` read the engine, not the formula it
  was built from.
- `gpap_vivify` shortens clauses the formula implies, a solver's learned clauses for one (issue
  106). The walk tests each literal of a clause ("it true, the rest false" reaches a conflict:
  the literal goes), `window` tests sharing one propagation; the prefix rule (`prefix`) makes
  one pass a clause, faster and usually weaker; a `seconds` budget ends a call with the clauses that
  finished. It runs on the job queue, on CUDA and on OpenCL with the same clauses, and has no
  chunked path: `GPAP_QUEUE=0` and `GPAP_CLEAN=0` refuse it. C++ `Engine::vivify`, Python
  `BCPEngine.vivify`, and an example, `gpap_vivify`. Which rule to choose and what the formula
  should hold, measured against CaDiCaL's own vivification on one core:
  [docs/findings/VIVIFY_FINDINGS.md](docs/findings/VIVIFY_FINDINGS.md) §9.

### Memory
- A memory limit: the most GPU memory GPAP's engines hold on a device, summed over engines
  (issues 59 and 72). `--mem-limit 8G` on `gpap sample`, `mine`, `bench` and `info`;
  `GPAP_MEM_LIMIT` for every face; `gpap.set_mem_limit` and `gpap.engine.memory` in Python;
  `gpap::set_mem_limit` / `gpap::memory` in C++; `gpap_set_mem_limit`, `gpap_parse_mem_limit`,
  `gpap_mem_limit`, `gpap_mem_limit_source`, `gpap_mem_held`, `gpap_mem_peak` and
  `gpap_mem_reset_peak` in C. Sizes take binary units (`8G`, `512M`) or a share of the device
  (`75%`); a malformed limit is an error. Every batch is sized under it, and an allocation past
  it fails with `GPAP_ERR_MEMORY` instead of spilling. On OpenCL the limit takes the place of the
  default share of the device's total. Without a limit the batch is the one it was.
- What GPAP holds is counted buffer by buffer, as formula bytes and row bytes:
  `gpap_engine_mem_held`, Python `Engine.mem_held`. `gpap_engine_batch_bound` (Python
  `batch_bound`) says what set the last batch: the cap, free memory, the limit, a host's grant,
  the device's one-buffer limit, the work, the rows the device runs at once, or a pin. A
  sampling run's stats carry `batch_bound`, `mem_limit` and `mem_peak`.
- Changed: where not even one row fits, a call fails with `GPAP_ERR_MEMORY` (Python
  `MemoryError`, as `GpapMemoryError`) and says what a row needs, instead of running a batch of
  one row. `gpap_check_chunk_size` returns 0 then, and the C++ `AssumptionChecker::chunk_size`
  throws. The job queue declines where its launch buffers leave no row, and the call runs in
  chunks, where it used to run one queued row.
- A reset that the device, or the limit, refuses part-way leaves the engine with no rows (K
  reads 0) rather than with rows whose buffers were freed; the next reset that fits takes rows
  again.
- `gpap_engine_trim` (Python `.trim()`) gives an idle engine's rows back and keeps its formula.
  A sampling run trims its sampler before every mining call, so mining sizes from the formula
  and the card rather than from what the warmup rows leave (issue 76).
- The GPU interface reports memory in one call, `Gpu::memory`, which says whether free memory
  is measured (CUDA), the device's total (OpenCL) or a host's exact grant.
- New in the ABI: the functions above, `gpap_bound`, `gpap_limit_source` and `gpap_mem_kind`.
- The job queue takes off the budget what a call's own launches can allocate, for its sets and
  its widest set, not a fixed worst case of about 70 MB, so a tight limit or a small grant keeps
  it (issue 72).
- Under a limit or a grant, a batch smaller than the engine's last gives the extra rows back, so
  the room its sizing counted for the call's later buffers is there; without one the buffers
  are kept for the next bigger batch, as before.
- Fixed: on OpenCL, a buffer the device cannot back now fails when it is allocated, with
  `GPAP_ERR_MEMORY`, as on CUDA. NVIDIA's runtime backs a buffer only at its first use, so a
  batch pinned past the card failed at the first launch as a driver error and left the engine
  unusable (issue 79).
- On OpenCL, which cannot measure free memory, the default share of the device's total is taken
  after what GPAP's other engines hold there, as CUDA's measured free memory already is: a second
  engine beside a big one sizes to what is left instead of planning on the whole device.
- C++: `gpap::reset_peak` and `gpap::parse_mem_limit`, the C ABI's last two memory functions.
- Changed (issue 59): without a limit, the batch is sized from all free memory less a memory
  reserve, 1 GiB by default, instead of 0.80 · (free − 800 MB); every bound now counts what a
  call allocates after it is sized, so no fraction is held back, and a readout slice grows only
  into the room the budget leaves. Memory-bound formulas get about a quarter more rows
  ([docs/findings/MEMORY_FINDINGS.md](docs/findings/MEMORY_FINDINGS.md) §9). Set the reserve
  with `--mem-reserve` (`sample`, `mine`, `bench`, `info`), `GPAP_MEM_RESERVE`,
  `gpap.set_mem_reserve`, `gpap::set_mem_reserve` or `gpap_set_mem_reserve`, in the limit's
  grammar; `gpap_mem_reserve`, `gpap.engine.memory()["reserve"]` and a sampling run's
  `mem_reserve` report it. Under a limit on CUDA the limit is no longer cut to 80% of free
  memory. OpenCL keeps its share of the total, less the reserve.
- Changed: on CUDA an allocation that would leave less than half the reserve free fails with
  `GPAP_ERR_MEMORY` (the sizing keeps all of it), so a pinned batch past the card fails instead
  of paging to host memory, which WSL2 did silently.
- Changed: the batch cap is 64 rows per warp the card keeps resident, instead of 262,144 on
  every card (82k on a T4, 178k on a 12 GB laptop card, 442k on an A100; §8 of the same
  findings); 262,144 where the warps are unknown (OpenCL). `--k-cap auto` now differs per card.
- Changed: the sampler sizes its batch at the start of every run, from the memory free then,
  instead of once at creation; a pinned batch stays. `gpap_sampler_set_k(s, k)` (C++
  `Sampler::set_k`) now pins for any k > 0, the sized batch too, and `k <= 0` unpins: a caller
  that saves `gpap_sampler_k` and restores it by value leaves the sampler pinned. Python's
  `pinned_batch` restores the pin state.
- Changed: `gpap_mem_available`'s `fraction` scales the engine's own budget (after
  `GPAP_VRAM_BUDGET_MIB` caps it), and every face defaults to 1 (was 0.80):
  `gpap::mem_available`, `_core.mem_available`, `calibrate.gpu_mem_available`. A caller that
  still passes 0.80 gets four fifths of the new budget, not the engine's. The rival harness
  takes the engine's budget.
- New in the ABI: `gpap_set_mem_reserve`, `gpap_mem_reserve`; `gpap::Memory` gains
  `reserve`. The changed meanings above (`gpap_sampler_set_k`, `gpap_sampler_k`,
  `gpap_mem_available`'s fraction, `gpap_default_k_cap`) keep every signature; a caller that
  relied on the old ones needs the changes listed there.

### Python face
- gpap no longer depends on torch (issue 107). Every face takes and returns numpy arrays, as the
  C++ face returns vectors, and the results live in host memory: `BCPEngine`'s accessors,
  `AssumptionChecker.check_assumptions` and `CnfFormula.clause_sizes` included. A checker's
  results are no longer device memory outside the memory limit (issue 75).
- A device is a number of the backend `GPAP_BACKEND` names, as in the C ABI: `device=0`, not a
  `torch.device` or `"cuda:0"`, on every face and in `--device`; None is 0. `CnfFormula()` takes
  no device, `BCPEngine(formula, device=...)` does, and `LiteralProbe` now runs on the device it
  is given (it ran on device 0). `gpap.engine.device_count()` and `device_info()` list them, and
  `gpap info` prints them, with the name and memory libgpap reports.
- `make_assumption_tensor` is `make_assumption_matrix` and takes no device.
  `apply_and_propagate` reads a 1-D array as one row, as it always read a numpy one; a 1-D
  tensor was one decision per row. The device-pointer
  entry points left the Python face; they stay in the C ABI and in the private
  `_core.Engine.apply_dev` binding.
- `import gpap` no longer sets `PYTORCH_CUDA_ALLOC_CONF`. `kernel_available()` asks whether
  Triton compiles a kernel ahead of time, as the build does, instead of launching one.
- New in the ABI: `gpap_device_count` and `gpap_device_info_get` (C++
  `gpap::device_count`, `gpap::device_info`) describe a device without an engine.
- The build asks the driver for the GPU's architecture (`cpp/tools/cuda_device.py`); Triton's
  own query needs torch. The Docker tool image installs no torch; the artifact image gets it
  from its lock, for the compared samplers. `.[build]` pins triton 3.6.0, the one both images
  install: triton 3.9 crashes a process where PoCL runs ([docs/OPENCL.md](docs/OPENCL.md)).
- Fixed: `scripts/build_core.sh --install` puts only the new library in `gpap/lib/`, in place of
  the old one. An older library's files, left there or in a reused build directory, shipped in a
  wheel beside the new ones (issue 111).

### Sampling
- The don't-care bits of `--out` and `out_cap` come from a numpy generator seeded from the run's
  seed, so a seed delivers the same samples on every device. They came from torch's generator on
  the formula's device, so a seed now delivers other samples than before. Model counts do not
  change.
- The warmup and mining run on every backend. They were skipped where torch saw no CUDA GPU,
  so an OpenCL run on such a machine now mines and warms up as a CUDA run does.
- Fixed: a run's `phases` sum to `wall_total_s` in a fresh process too. The wire map is billed
  to `parse`, the library's first load to `construct`, and the run's report (provenance, memory,
  rates) to `output`; on an A100 node they had left about 15 ms of the first run unbilled.

### Embedding
- libgpap embeds in a host's build (`add_subdirectory`, or `FetchContent` with `SOURCE_SUBDIR cpp`).
  `GPAP_WITH_CUDA=OFF` builds it without `cuda.h` and the generated kernels; the OpenCL plug is
  then the default backend, and `GPAP_BACKEND=cuda` is refused with a message. `GPAP_SHARED=OFF`
  builds it static. Only a top-level GPAP builds its examples and test drivers by default, sets a
  default build type and installs itself. The target is also `gpap::gpap`. `cpp/examples/embed/`
  is such a host.
- A host can bring its own GPU plug. The GPU socket moved from `cpp/src/gpu_api.hpp` to the public
  `<gpap/gpu_api.hpp>`, which states the plug contract: `gpap::engine_create_on` creates an engine
  on a `gpap::Gpu` the host opened (its memory is the host's to count: on no ledger of GPAP's, it
  has no memory limit and sees no other engine, and it keeps the reserve unless the plug reports a
  `GRANT`), `gpap::open_gpu` opens GPAP's own plug and `gpap::set_error` sets a plug's message.
  `Gpu::resident_warps()` (default 0) and `Gpu::kernel_timeout()` (default true) answer what the
  engine asks GPAP's internal driver table; a host plug's stated clock is checked as GPAP's own. The
  OpenCL launch rules, the kernel list included, moved into the public `<gpap/opencl_launch.hpp>`,
  shared by GPAP's OpenCL plug and host plugs; a host plug that compiles `bcp.cl` as it is runs one
  piece and no clock. `cpp/examples/host_plug.cpp` is such a plug. The socket is part of soname 2,
  and any change to it moves the soname: build a host plug against the release it runs with.

### Evaluation
- `eval/colab/colab_supervisor.py` drives the VM through `colab ssh` and needs google-colab-cli
  0.8 or later, which removed the `console` it used; it refuses an older CLI at start
  ([its README](https://github.com/yogevshalmon/gpap/blob/v0.5.0/eval/colab/README.md)). The TACAS
  2027 artifact keeps its own copy.

## 0.4.0 — 2026-11-23

An OpenCL backend, and fixes to the engine, its C++ face and mining. libgpap is 0.4.0 with the
same soname: no existing symbol or struct changed. Callers note two changed behaviours, both below:
`gpap_check_sets` without sat counts refuses a later packed readout, and C++
`AssumptionChecker::check` returns flags only by default.

### Engine
- An OpenCL backend, selected with `GPAP_BACKEND=opencl` ([docs/OPENCL.md](docs/OPENCL.md)). It
  runs batched assumption checking, probing, mining and the readouts on an OpenCL device (a GPU
  of any vendor, or a CPU), from OpenCL C kernels (`cpp/kernels/bcp.cl`) compiled on the
  device: the scalar and the WAVE propagate kernel, each with CLEAN mode. It does not sample:
  `gpap sample` and `gpap_sampler_create` refuse up front. `GPAP_OPENCL_LIB` names the OpenCL
  library. CUDA stays the default, the reference and the fast path.
- libgpap no longer links `libcuda`: it opens the NVIDIA driver at run time
  (`GPAP_CUDA_LIB` names another), so it builds and loads without it, and the CI stub is gone.
  The CLI and the Python faces run on the OpenCL backend without a CUDA device.
- The engine reaches the GPU through one internal interface (`cpp/src/gpu_api.hpp`) with a plug
  per GPU library. Nothing changes on CUDA: same-seed runs give the same models. A CUDA tensor
  given to an OpenCL engine goes through a host copy.
- Additive ABI, same soname: `gpap_backend`, `gpap_engine_backend`, `gpap_engine_device_name`.
  `GPAP_ERR_CUDA` now means a failed GPU driver call on either backend; the Python faces' texts
  for codes 2 and 5 read "GPU driver error" and "missing kernel".
- `scripts/setup_opencl.sh` installs a pinned OpenCL runtime without root where the system has
  none (PoCL: its CPU driver, or its CUDA driver for WSL2).
- `mine_entailed` raises when its engine cannot be built, instead of returning no clauses.
- A clause that repeats a literal is built from its distinct literals: `(x | x | y)` propagates
  like `(x | y)`, and `(x | x)` is the unit `x`. The repeat used to keep the clause one slot
  short of a unit, so BCP missed its implication (issue 57). Clause count and order are
  unchanged; `total_lits`, clause sizes and the clause read-back count distinct literals.
- A later call on one engine (`gpap_check_sets`, a probe sweep, a sampler) sizes the batch the
  first call did. It used to size from what the first call left free: about a sixth of the batch,
  and half the probing rate on a 1.2M-clause formula (issue 56).
- `gpap_check_sets` that returns assignments but no sat counts takes the CLEAN kernel, as a
  flags-only call does: up to 1.4x faster, identical results. Afterwards the engine refuses a
  packed readout (`gpap_sat_rows`, `gpap_check_sound`) until its next reset, as after any CLEAN
  launch (issue 42). The CLEAN contract in the findings now matches the header: bitmap readouts
  are served after a CLEAN launch.

### Sampling
- Mining no longer builds a sampler while the previous one is alive, which left the new batch
  about a thousand rows short and could revert clauses that paid (issue 48).
- Mined units, binaries and ties are kept; only a find with a wider clause can be reverted. The
  `mined` report gives the batch and completion rate before and after.
- Mining records its probe engines' resets (`resets_full`, `resets_lite`) in the `mined` report
  and `gpap mine --stats`; `BCPEngine.reset_stats()` and `LiteralProbe.reset_stats()` read them.
  A lite count above 0 is the record that CLEAN mode ran (issue 43).

### C++
- `gpap::AssumptionChecker::check(sets)` returns the conflict flags and implication counts only,
  as the Python face does; `check(sets, /*assignments=*/true)` adds what `value()` and
  `literals()` read. The default used to be `true`, which cost n x 2N bytes and the plain kernel
  on every call (issue 44). `value()` on a flags-only result throws and says which argument to set.
- `gpap::Engine::check_sets` takes assumption sets flat (DIMACS literals and n + 1 offsets), as
  the C ABI and Python do, and `AssumptionChecker::check` runs on it. Both can return per-clause
  sat counts (`sat_count`). Additive: same soname (issue 46).
- The wrapper's own refusals (`gpap::Error::own`) no longer carry the core's last error message,
  which was stale there; `gpap_check_sets` names every argument it refuses.

## 0.3.1 — 2026-10-23, the TACAS 2027 artifact

The engine is unchanged: libgpap is still 0.3.0, and the sampler is the one that measured the
paper's rows. The paper is on arXiv ([arXiv:2610.28805](https://arxiv.org/abs/2610.28805)), and
`CITATION.cff` cites it.

### Installation
- A Docker image of the tool (`Dockerfile`; [docs/DOCKER.md](docs/DOCKER.md)). It compiles the
  engine for the GPU it runs on the first time, and keeps it in a cache volume.

### The TACAS 2027 artifact
- The artifact is a Docker image, a layer over the tool image (`eval/artifact/Dockerfile`).
  `eval/artifact/make_image.sh` builds both from the artifact archive, and
  `eval/artifact/check_image.sh` gates them. The guide leads with it.
- `reproduce.sh tables` and each GPU tier write one `SUMMARY.txt`, the lines to check, when they
  end, and everything else under `details/`. A bare `compare` prints the whole comparison.
- `compare_campaign.py` names the cells whose verdict changed in its closing block, the part a
  tier's summary shows.
- `make_artifact.sh` accepts a relative output directory and a relative `PYTHON`, both taken
  from where they are typed. It used to lose the uniformity rows and refuse to package. It also
  writes the venue's upload, a zip of the AE README and the licence, and a `.sha256` of the
  source archive.
- `reproduce.sh tables` prints one line per check. `RESULTS.md` is now the paper's tables as the
  paper prints them, with the ratios its text quotes and every cell not counted named under each
  table; the analysis behind the paper's wording moved to `paper_tables.py --out-notes`, which
  the artifact does not run. The archive no longer carries the emission audit, which the paper
  does not cite; `eval/rivals/check_emission_symmetry.py` still runs it. `paper_tables.py` lost
  the tables the paper does not use (the exact-oracle uniformity, the soft-portfolio price, the
  re-check and the `gpap bench` family matrix).
- The AE README is the evaluation guide, and the image gates read it; `ARTIFACT.md` holds the
  detail behind it and repeats none of its commands.

## 0.3.0 — 2026-10-17, the first public release

The Python package starts at 0.3.0, the version of `libgpap` it ships with; earlier versions were
never published.

### Installation
- `gpap info`, and `eval/artifact/reproduce.sh check`, report a missing torch in one line
  instead of a traceback.
- Package metadata: the MIT licence as an SPDX expression, and the supported Python versions
  (3.10 to 3.13, all tested in CI).

### The engine
- `libgpap`, one C++ library: Boolean constraint propagation over thousands of independent
  partial assignments of one formula, in one GPU launch, each to its own fixpoint.
- Two entry points: batched assumption checking (`AssumptionChecker`, `LiteralProbe`) and fused
  randomized trajectories, the basis of sampling.
- A C ABI (`cpp/include/gpap/gpap.h`), a header-only C++ wrapper (`gpap.hpp`) and a Python face
  (`gpap.engine`) over the same implementation.
- Kernels written in Triton and compiled into the library ahead of time. The runtime needs only
  the NVIDIA driver; building needs no CUDA toolkit.

### Applications
- `gpap sample`: solutions of a CNF formula or a circuit (`.bench`, AIGER), with simplification,
  equivalent-literal substitution, entailed-clause mining, an optional ABC encoder, and soundness
  and simulation checks ([docs/SAMPLING.md](docs/SAMPLING.md)).
- `gpap mine`: clauses a formula already implies, found under a work budget.
- `gpap bench`: a benchmark driver, with an optional CMSGen comparison.

### Evaluation
- `eval/`: campaign drivers, and harnesses that run CMSGen and the GPU samplers on the same
  constraints as GPAP ([the runbook](https://github.com/yogevshalmon/gpap/blob/v0.3.0/docs/EVAL_RUNBOOK.md)).
- The TACAS 2027 submission's evaluation and artifact, in
  [its folder](https://github.com/yogevshalmon/gpap/blob/v0.3.0/docs/papers/tacas-27/README.md).
