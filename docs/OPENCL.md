# The OpenCL backend

> **Reader:** users who run the engine through OpenCL, and contributors who change a kernel —
> what the backend covers, how to get a runtime and select it, and how its kernels are kept equal
> to the Triton ones.

GPAP's engine reaches the GPU through one small interface, the GPU socket
(`cpp/include/gpap/gpu_api.hpp`), with one plug per GPU library:

| plug | kernels | use it for |
|---|---|---|
| `cuda` (the default) | Triton, compiled ahead of time (`cpp/kernels/bcp.py`, `helpers.py`) | everything: it is the reference and the fast path |
| `opencl` | OpenCL C, compiled on the device at first use (`cpp/kernels/bcp.cl`) | a host that can only load OpenCL source, or a device with no CUDA |

The OpenCL backend exists to run **entailed-clause mining and batched assumption checking**
where CUDA binaries cannot be loaded. It is a second implementation of part of the engine, held
to the first by tests; it is not a replacement. It follows the CUDA backend in what a caller
gets: the same answers, through the same API, with the differences below and their reasons.

**No NVIDIA driver needed.** libgpap does not link `libcuda`. The CUDA plug opens it (`dlopen`)
the first time the `cuda` backend is used, as the OpenCL plug opens the OpenCL library, so
libgpap builds and loads on a machine without the NVIDIA driver, and an OpenCL engine never
opens it. On such a machine only the `cuda` backend is missing. Under `GPAP_BACKEND=opencl` the
Python faces and `gpap mine` / `gpap info` need no CUDA either: the engine takes host arrays,
so their tensors live on the CPU, and a CUDA GPU in the same machine is left alone unless
`--device` (or a `device` argument) names it. `gpap info` then lists that GPU as not the
engine's; the engine's device is on its `GPU backend` line.

## What it covers

| | `cuda` | `opencl` |
|---|---|---|
| batched assumption checking (`AssumptionChecker`, `gpap_check_sets`) | yes | yes |
| probing and mining (`LiteralProbe`, `gpap_probe_*`, `gpap.mining`) | yes | yes |
| selections and readouts (`gpap_select_complete`, `gpap_var_bits`, `gpap_check_sound`, …) | yes | yes |
| the scalar propagate kernel, both packed splits | yes | yes |
| the WAVE propagate kernel | yes | yes |
| CLEAN mode | yes | yes |
| the queue ([ENGINE.md](ENGINE.md) §6b), scalar and WAVE | yes | yes |
| the width-1 fixpoint (`gpap_probe_fixpoint`), folding on the queue's rows | yes | yes |
| the fixpoint's marks and kept states (the probe kernel, [ENGINE.md](ENGINE.md) §3) | yes | yes |
| sampling (`gpap sample`, `gpap_sampler_*`, `gpap_engine_trajectory`) | yes | no: refused |
| clause vivification (`gpap_vivify`) | yes | yes |
| device pointers (`gpap_engine_apply_dev`, `gpap_engine_trajectory_dev`) | yes | no: refused |

"Refused" means the call fails with `GPAP_ERR_KERNEL` or `GPAP_ERR_ARG` and a message that names
the backend. Nothing falls back silently to a wrong or different answer. Sampling is refused
before any work: by `gpap_sampler_create`, and by `gpap sample` before it preprocesses.

Kernel dispatch follows the one rule (`gpap_dispatch_wave`): WAVE from the clause threshold up.
Below it the rule asks how many warps the device keeps resident, which OpenCL cannot report, so
a small formula runs scalar at any batch. The queue runs WAVE on every formula, as on CUDA
([ENGINE.md](ENGINE.md) §6b). `GPAP_KERNEL`, `GPAP_CLEAN` and `GPAP_QUEUE` pin the choice as on
CUDA. For the same reason the queue cannot ask how many rows the device runs at once: it takes
a fixed number (`kQueueRowsUnknown` in `cpp/src/gpap_internal.hpp`), or the memory batch when
that is smaller.
Whether a watchdog kills the device's long kernels, only NVIDIA's extension
(`cl_nv_device_attribute_query`) can say. Any other GPU counts as having one; a device that is
not a GPU has none. `GPAP_QUEUE_WATCHDOG=0|1` overrides what the device reports or the plug
assumes.

A queued launch stops itself at its deadline on the device's clock ([ENGINE.md](ENGINE.md)
§6b). Only a clock whose rate is stated counts, so only NVIDIA's driver has one: the plug
compiles `bcp.cl` there with `%globaltimer`, which counts nanoseconds, through inline PTX.
Every other device has none. `cl_khr_kernel_clock` (PoCL's CPU driver has it) leaves its rate to
the device, so it would have to be measured, and the measurement's error would carry into
every deadline; another vendor's GPU may also have a watchdog, and a launch that trusts a wrong
clock runs into it. Their queued launches, like those of a device whose compiler refuses its
clock, keep the clock's rule: short where time matters (on a CPU device, which has no watchdog,
only under a budget). The core checks the clock once per backend, device and process and drops
one that does not count where it should; `gpap_engine_clock_hz` (Python: `Engine.clock_hz`) and
`gpap info` say whether an engine's queued launches can stop. `GPAP_QUEUE_CLOCK=0` compiles `bcp.cl` without a clock on every device: the plug reads it once,
when it first lists its devices, for tests and as an escape hatch. As in Triton, each queued
kernel comes in two builds: the plain one, for a launch with no deadline, on every device, and
the one that stops (the `_stop` keys), only where the device has a clock.

## Getting an OpenCL runtime

libgpap needs no OpenCL at build time. At run time it opens the system's ICD loader
(`libOpenCL.so.1`), or the library `$GPAP_OPENCL_LIB` names.

- **Native Linux, NVIDIA GPU.** The driver ships OpenCL. Install the ICD loader
  (`ocl-icd-libopencl1` on Debian and Ubuntu) and check that `clinfo -l` lists the card.
- **WSL2, NVIDIA GPU.** The driver exposes CUDA but not OpenCL. PoCL's CUDA driver runs OpenCL
  kernels on the card through CUDA: `scripts/setup_opencl.sh cuda` installs it without root.
  Its compiler is not NVIDIA's, so use it for correctness and take rates on native Linux.
  The script also arranges the two things that driver needs and conda does not provide:
  NVIDIA's `libdevice` bitcode, taken from the triton wheel because GPAP installs no CUDA
  toolkit, and a loader directory that holds PoCL alone. A second driver with its own LLVM in
  the same process (Oclgrind is one) makes PoCL's compiler abort on every kernel.
- **Any machine, no GPU.** `scripts/setup_opencl.sh cpu` installs PoCL 7.2's CPU driver from
  conda-forge. It runs the kernels on the processor, which is how CI executes them. Not PoCL
  3.0, the one on PyPI: it miscompiles the WAVE kernels for a processor with AVX-512 unless
  `POCL_WORK_GROUP_METHOD=repl` is set, and cannot compile them for a processor newer than its
  LLVM ([OPENCL_FINDINGS.md](findings/OPENCL_FINDINGS.md) §15, §16).

After either script: `source <(scripts/setup_opencl.sh env)`. With both installed it prints the
GPU runtime; `env cpu` and `env cuda` choose one.

The Docker image does not run this backend yet ([DOCKER.md](DOCKER.md), What you need).

## Selecting the backend

```bash
GPAP_BACKEND=opencl gpap info          # which device libgpap would run on
GPAP_BACKEND=opencl gpap mine f.cnf    # anything that does not sample
```

`$GPAP_BACKEND` is read when an engine is created and fixed for its life, so one process can
hold engines on both backends; that is how the tests compare them. Any value other than `cuda`
or `opencl` is an error. Under `opencl` the engine's device ordinal indexes the OpenCL devices,
GPUs first, then the rest in the loader's order. `gpap_engine_backend` and
`gpap_engine_device_name` (Python: `Engine.backend`, `Engine.device_name`) say what an engine
runs on.

Two sizing rules differ from CUDA, because OpenCL cannot answer the questions CUDA can:

- **Free memory.** OpenCL has no free-memory query, so without a limit the budget starts from
  the device's total memory. On a card that something else uses — another process, or torch in
  the same one — say how much GPAP may hold with `--mem-limit` / `GPAP_MEM_LIMIT`
  ([ENGINE.md](ENGINE.md) §7): on OpenCL the limit takes the place of the share of the total.
  GPAP's own engines on the device are counted either way: what the others hold comes out of
  the total before the share is taken, so two engines never both plan on the whole device.
- **One buffer's size.** A device limits a single allocation (`CL_DEVICE_MAX_MEM_ALLOC_SIZE`;
  NVIDIA's is a quarter of the card). The packed words and the trail (K rows each) are held in
  as many buffers of whole rows as it takes to hold the whole device, at most 16, so memory
  sets the batch, not this limit ("row buffers" below). Every other buffer is one buffer under
  the limit: the bitmap, which fits wherever the trail does, a caller's per-row buffers (the
  decision matrix)
  bound the batch at the rows one buffer holds (`engine_batch` in `cpp/src/engine.cpp`), a
  readout is read in slices under it, a queued launch takes no more sets than its job matrix
  fits, and a formula whose own occurrence lists are past it is refused, with the limit in the
  message. An explicit batch is not clamped; one that is too large fails at the allocation with
  the device's limit in the message. A raw-ABI caller sizing its own batch should take it from
  `gpap_check_chunk_size`, which applies these bounds. Before the row state was split, this
  limit set the batch on big formulas, and probing ran slower than on CUDA for that reason
  ([findings/OPENCL_FINDINGS.md](findings/OPENCL_FINDINGS.md) §12).

**On a CPU** (PoCL's CPU driver, which `scripts/setup_opencl.sh` installs) the backend gives the
same answers, and two settings matter. Pin `GPAP_KERNEL=scalar`: the automatic choice is made
for GPUs and takes WAVE on all but small formulas, the slower kernel on a CPU. Set a memory
limit (`GPAP_MEM_LIMIT`): the device's memory is the host's RAM, the budget would take most of
it, and a CPU gains little from a large batch
([findings/OPENCL_FINDINGS.md](findings/OPENCL_FINDINGS.md) §13).

The launch shapes are fixed in the launch rules (`kSpecs`, `kGroup` in
`cpp/include/gpap/opencl_launch.hpp`), from measurements
([findings/OPENCL_FINDINGS.md](findings/OPENCL_FINDINGS.md) §8, §9).
`GPAP_KERNEL` and `GPAP_CLEAN` pin the kernel and the mode as on CUDA.


## How it is built

- **The socket.** `gpap::Gpu` (`cpp/include/gpap/gpu_api.hpp`) is every device operation the engine
  performs: allocate, copy, read back, and run a kernel named by its key over a work extent
  (rows, or rows × columns) with its arguments in the order of the Triton signature. The engine
  above it names no GPU library.
- **The launch rules.** `cpp/include/gpap/opencl_launch.hpp` holds the list of kernels the
  backend ships, how an extent becomes a launch, and the parameter block. It is public and
  header-only, so a host that runs `bcp.cl` through its own GPU layer (a host plug,
  `gpap::engine_create_on`) launches the kernels exactly as GPAP does; such a host compiles
  `bcp.cl` as it is, for one piece and no clock.
- **The plug.** `cpp/src/gpu_opencl.cpp` runs the kernels by those rules. It opens the OpenCL
  library with `dlopen`. One context and its compiled programs per device (a second where a row
  buffer may span pieces) are shared by every engine in the process.
- **Row buffers.** The engine allocates the packed words and the trail as row buffers
  (`Gpu::alloc_rows`): K rows of one width. Where they pass the device's one-buffer limit, the
  plug holds each in pieces of whole rows, behind one handle that its copies, reads and writes
  resolve to the piece they touch; the engine moves a row at a time, and a transfer across two
  pieces is refused. The bitmap stays one buffer: a trail row is wider than sixteen bitmap
  rows, so it fits wherever the trail's pieces do. A row-buffer argument takes every piece
  (`GPAP_ROW_PARAMS` in `bcp.cl`, at most three a kernel, marked in `kSpecs`, the
  two checked against each other) and finds a row's piece once, before any loop, so the
  kernels' inner loops are unchanged. The number of pieces is compiled into the program
  (`GPAP_PIECES`): as many as hold the whole device, at most 16. The plug builds that program
  beside the one for one piece when it first opens the device, and a launch whose row buffers
  are each one buffer runs the one-piece program, which compiles to the kernels' code before
  the split ([findings/OPENCL_FINDINGS.md](findings/OPENCL_FINDINGS.md) §18). A device whose
  pieces program does not compile takes one piece, bounded as before, and a batch refused for
  that says why. CUDA sets no such limit, and the Triton kernels index one buffer.
- **The kernels.** `cpp/kernels/bcp.cl` is plain OpenCL C 1.2, but for the device's clock,
  which a host macro compiles in where the device has one. CMake embeds it in the library,
  so the source a library compiles is always the one it was built with. It ships as source
  because an OpenCL binary belongs to one device and one driver: the plug has the driver compile
  it when it first opens the device, once per process (twice where it takes pieces), and every
  engine there shares the programs. The Triton kernels ship compiled because a
  build targets one GPU architecture, and the CUDA plug refuses any other. Scalars travel in a
  parameter buffer (the layout is at the top of the file), because some hosts pass buffers
  only. Every launch is one-dimensional: an OpenCL built over CUDA allows 65,535 work groups in
  every dimension but the first, and a batch has more rows than that.
- **A row.** The scalar kernel gives a row one work item, so it needs no atomics. The WAVE
  kernel gives a row one work group of 32 work items. Triton's lanes exchange values through
  warp shuffles, which OpenCL C does not have: here the lanes share the trail's tail and the
  conflict flag in local memory and meet at two barriers per wave. The packed word and the
  bitmap word are updated by the same single atomics as in Triton. The fixpoint's probe kernel
  runs scalar or WAVE as the queue does; in its WAVE kernel lane 0 reads a job's mark and hands
  it to the lanes in local memory, so every lane keeps the row's state alike. The fixpoint's
  fold moves every row to the new baseline with the `rebase` kernel, which gives a row one work
  group of 32 whatever kernel the queue runs, as Triton does. These kernels declare that group size
  (`reqd_work_group_size`), so a host that launches them itself cannot get it wrong silently:
  any other launch is refused. A device that cannot form such a group has none of them: the
  engine dispatches scalar, and the fixpoint runs in chunks.
- **A conflicted row under WAVE.** The lanes race for the order of the trail, so a conflicted
  row's counters can differ between two launches. The kernel contract leaves a conflicted row
  unspecified; the conflict flags, and every surviving row, are exact.

## Changing a kernel

`bcp.py` and `helpers.py` are the reference; `bcp.cl` follows. It follows in what a caller
gets and in the logic of each kernel, not line by line: where OpenCL C needs another
mechanism, or a faster one exists, the kernel uses it and the file's header says where and
why. An idea that changes what a kernel does (not only how fast) is built in the Triton
kernel first.

1. A change of **behaviour** in a Triton kernel that `bcp.cl` also implements must be made in
   both, in the same change. A change of **speed** need not be.
2. Keep the translation function by function: each OpenCL function names its Triton
   counterpart, and the Triton docstring is the contract.
3. A new OpenCL kernel is one entry in `kSpecs` (`opencl_launch.hpp`) and one `gpap_<key>`
   function in `bcp.cl`; `test_the_kernel_list_matches_bcp_cl` keeps the two lists equal. A
   kernel the plug launches a work group a row (`LANES`) declares that group size
   (`test_the_plug_launches_the_group_sizes_bcp_cl_is_written_for`).
4. Run the tests on both backends (below).

## Testing

```bash
pytest tests/engine/test_opencl_backend.py     # the backend's own tests
GPAP_BACKEND=opencl pytest                     # the whole suite on the OpenCL backend
scripts/setup_opencl.sh oclgrind pytest tests/engine tests/mining -m "(engine or opencl) and not gpu and not slow"
```

`GPAP_OPENCL_MAX_BUFFER=<bytes>` lowers the plug's one-buffer limit, for tests only: it is read
once, when the plug first lists its devices, and `tests/engine/test_opencl_pieces.py` uses it to
run small formulas with their row state in many pieces on any device. `GPAP_QUEUE_CLOCK=0`
compiles the kernels without a clock, read the same way; the test that a device without one
keeps the clock's rule uses it.

The last line runs every engine and mining test that needs no CUDA on the Oclgrind simulator
(the mode sets `GPAP_BACKEND=opencl`), which reports out-of-bounds accesses and data races; the
script fails if it reports anything. The simulator is slow, so the selection leaves out the
tests that also drive the CUDA backend. It needs the `cuda` mode's install.

`tests/engine/test_opencl_backend.py` compares the OpenCL kernels with the pure-Python
reference (`opencl` marker: any OpenCL device, a CPU included) and with the CUDA backend row
for row (`gpu` and `opencl` together). Under `GPAP_BACKEND=opencl` the rest of the suite runs
on OpenCL too. An `engine` test needs only an engine on the selected backend, so it runs on any
OpenCL device; CI runs those on PoCL's CPU driver, on a runner with no NVIDIA driver. A `gpu`
test needs CUDA tensors, a `cuda_only` one tests what only the CUDA backend has, and a test that
samples is skipped when the backend refuses the trajectory kernel by name. Every other failure
is a real one, and an OpenCL install that cannot compile `bcp.cl` fails the OpenCL tests
instead of skipping them.

Every OpenCL driver compiles `bcp.cl` with its own compiler, and GPAP's results are checked only
where these tests run. On a device or driver the findings do not list, run CI's selection,
`GPAP_BACKEND=opencl pytest -m "(engine or opencl or core) and not slow"`, before trusting what
it mines: a miscompile need not crash, and a wrong conflict is an unsound clause.

What was measured, and on which devices, is in
[findings/OPENCL_FINDINGS.md](findings/OPENCL_FINDINGS.md).
