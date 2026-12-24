"""Ahead-of-time compile every GPAP kernel specialization into the C core.

The kernels stay written in Triton — `cpp/kernels/bcp.py` for the two BCP kernels,
`cpp/kernels/helpers.py` for the support kernels — and this script compiles them for a fixed set
of `constexpr` specializations, emitting

    cpp/src/generated/gpap_kernels.c   (cubin blobs + the lookup table)
    cpp/src/generated/gpap_kernels.h   (the descriptor type + externs)

so the shipped library embeds the binaries and needs only `libcuda.so.1` at runtime. The cubins
are bit-identical at SASS level to what the Triton JIT produces from the same source and
constants, so this changes no behaviour.

`triton.compile()` is called directly rather than through `python -m triton.tools.compile`: that
CLI bakes the launch grid into its wrapper, ignores dynamic shared memory in the generated launch
call and mangles symbol names with a signature hash. We want the cubin plus its launch metadata
and launch it ourselves.

Usage:
    python cpp/tools/build_kernels.py [--arch 89] [--out cpp/src/generated]
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import triton                                                    # noqa: E402
import triton.backends                                           # noqa: E402

# ---------------------------------------------------------------- specialization matrix

# The packed word's two layouts (docs/ENGINE.md §2), each a key tag and the word's pointer type:
# p32 is an int32 word whose split is the kernels' SHIFT argument, so one binary serves every
# split; p64 is an int64 word, always split 32|32. SHIFT is an argument of both (bcp.py's
# _fields does not read it in a p64 build), so the two layouts' kernels take the same arguments.
WORDS = (("p32", "*i32:16"), ("p64", "*i64:16"))
# Wavefront lane width: 32 only, and a power of two (tl.arange enforces it). Both ways of
# raising it measured out — over real warps and as ILP within one
# (docs/findings/WAVE_SHUFFLE_FINDINGS.md).
WAVE_W = 32

_PTR_I32, _PTR_I8, _PTR_I64 = "*i32:16", "*i8:16", "*i64:16"

# the fixpoint: st, ab, active, conflict, then dec (literal indices), occ_off, occ_mid, occ_cls,
# trail, nprops, nops, ndecs, all int32; the trajectory kernel takes its order where dec is and
# nrounds after the trail. occ_mid is the binary/long split of each occ segment.
_FIX_PTRS = [_PTR_I32, _PTR_I32, _PTR_I8, _PTR_I8] + [_PTR_I32] * 8
_FIX_CLEAN_PTRS = _FIX_PTRS[:8] + [_PTR_I32] + _FIX_PTRS[8:]   # + init_ptr after occ_cls
_TRAJ_PTRS = [_PTR_I32, _PTR_I32, _PTR_I8, _PTR_I8] + [_PTR_I32] * 9
# the queue: st, ab, dec, occ_off, occ_mid, occ_cls, init, ab_init, trail, next, then its three
# outputs: conf (int8 per job), impl (int32 per job), rowsum (int64, three per row)
_QUEUE_PTRS = [_PTR_I32] * 10 + [_PTR_I8, _PTR_I32, _PTR_I64]
# the fixpoint's probes: st, ab, lit, occ_off, occ_mid, occ_cls, init, ab_init, trail, next,
# then verdict (int8 per job), rowsum (int64, three per row), mark (int32 per literal), and the
# scalars M, NW, TRAIL_CAP, N_JOBS, VER, KEEP_FROM
_PROBE_ARGS = [_PTR_I32] * 10 + [_PTR_I8, _PTR_I64, _PTR_I32] + ["i32"] * 6


def _require_triton_gather():
    """The WAVE schedule uses tl.gather (triton >= 3.2). Check BEFORE compiling: this script
    overwrites cpp/src/generated/gpap_kernels.c, so failing part-way through the specializations
    leaves the tree in a worse state than not starting."""
    if not hasattr(triton.language, "gather"):
        raise SystemExit(
            f"error: triton {triton.__version__} has no tl.gather; the WAVE kernels need >= 3.2.\n"
            "       pip install -e '.[build]', the triton gpap pins")


def vscan_is_read(wave: int, soft: int) -> bool:
    """Does the trajectory kernel's VSCAN constant reach any code for this (wave, soft)?

    Its only use is guarded `if WAVE and VSCAN and not SOFT` (cpp/kernels/bcp.py), so a scalar or
    a SOFT trajectory compiles to the same kernel under either VSCAN value: a cubin the kernel
    cannot tell apart is not shipped. `traj_key` in cpp/src/engine.cpp applies the same rule, so
    the engine asks for the key that exists. The rule lives in two languages and must agree;
    gated by tests/engine/test_kernel_table.py, which hashes the generated table and launches every
    reachable key.
    """
    return bool(wave and not soft)


def _packed(ptrs, pst, *at):
    """`ptrs` with the packed-word pointers (the state, and the baseline where a kernel takes
    one) at positions `at` in the layout's word type."""
    out = list(ptrs)
    for i in at:
        out[i] = pst
    return out


def kernel_specs():
    """(key, module, fn_name, signature, num_warps) for every kernel binary we ship."""
    out = []
    for tag, pst in WORDS:
        for wave in (0, 1):
            # _bcp_fixpoint_kernel(... M, NW, B, TRAIL_CAP, SHIFT, WAVE, W)
            out.append((f"fixpoint.{tag}.w{wave}", "bcp", "_bcp_fixpoint_kernel",
                        _packed(_FIX_PTRS, pst, 0) + ["i32"] * 5 + [wave, WAVE_W], 1))
            for soft in (0, 1):
                for vscan in ((0, 1) if vscan_is_read(wave, soft) else (0,)):
                    # _bcp_trajectory_kernel(... M, NW, P, NSUP, B, TRAIL_CAP, MAX_ROUNDS,
                    #                        seed, SOFT, SHIFT, WAVE, W, VSCAN)
                    out.append((f"trajectory.{tag}.w{wave}.v{vscan}.f{soft}", "bcp",
                                "_bcp_trajectory_kernel",
                                _packed(_TRAJ_PTRS, pst, 0) + ["i32"] * 7 + ["i64"]
                                + [soft, "i32", wave, WAVE_W, vscan], 1))
    # ---- support kernels (BLOCK is the trailing constexpr) ----
    out += [
        ("bcast_rows", "helpers", "bcast_rows", [_PTR_I32, _PTR_I32, "i32", 1024], 4),
        ("fill_i8", "helpers", "fill_i8", [_PTR_I8, "i32", "i32", 1024], 4),
        ("complete_mask", "helpers", "complete_mask",
         [_PTR_I32, _PTR_I32, _PTR_I8, _PTR_I8, "i32", 256], 1),
        ("var_bits", "helpers", "var_bits",
         [_PTR_I32, _PTR_I32, _PTR_I32, _PTR_I8, "i32", "i32", 256], 4),
        ("unpack_rows", "helpers", "unpack_rows",
         [_PTR_I32, _PTR_I32, _PTR_I8, "i32", "i32", 1024], 4),
        ("sum_i8_to", "helpers", "sum_i8_to", [_PTR_I8, "i32", _PTR_I32, 1024], 1),
        ("sum_i32_acc", "helpers", "sum_i32_acc", [_PTR_I32, "i32", _PTR_I64, 1024], 1),
        # a change of the clauses (cpp/src/splice.cpp)
        ("occ_runs", "helpers", "occ_runs", [_PTR_I32] * 5 + ["i32"] * 2 + [128], 4),
        ("occ_shift", "helpers", "occ_shift", [_PTR_I32] * 5 + ["i32"] * 3 + [1024], 4),
        ("splice", "helpers", "splice", [_PTR_I32] * 4 + ["i32"] * 8 + [1024], 4),
    ]
    for tag, pst in WORDS:
        # sound_rows(st, ab, rows, M, NW, pairs, n_pairs, bad, SHIFT, BLOCK)
        out.append((f"sound_rows.{tag}", "helpers", "sound_rows",
                    [pst, _PTR_I32, _PTR_I32, "i32", "i32", _PTR_I32, "i32", _PTR_I8,
                     "i32", 1024], 4))
    for tag, pst in WORDS:
        for wave in (0, 1):
            # _bcp_fixpoint_clean_kernel(... occ_cls, INIT, trail ... M, NW, B, TRAIL_CAP,
            # SHIFT, WAVE, W) — CLEAN mode (docs/findings/CLEAN_MODE_FINDINGS.md).
            out.append((f"fixpoint_clean.{tag}.w{wave}", "bcp", "_bcp_fixpoint_clean_kernel",
                        _packed(_FIX_CLEAN_PTRS, pst, 0, 8) + ["i32"] * 5
                        + [wave, WAVE_W], 1))
    for tag, pst in WORDS:
        for wave in (0, 1):
            # _bcp_queue_kernel(st, ab, dec, occ_off, occ_mid, occ_cls, init, ab_init, trail,
            # next, conf, impl, rowsum, M, NW, B, TRAIL_CAP, N_JOBS, SHIFT, WAVE, W, STOP) — the
            # job queue (docs/ENGINE.md), here for launches with no deadline (STOP 0; the
            # queue_stop keys below are the ones that stop).
            out.append((f"queue.{tag}.w{wave}", "bcp", "_bcp_queue_kernel",
                        _packed(_QUEUE_PTRS, pst, 0, 6) + ["i32"] * 6
                        + [wave, WAVE_W, 0], 1))
    # _bcp_rebase_kernel(st, ab, trail, tail, occ_off, occ_mid, occ_cls, init, ab_init, M, NW, W)
    # — a fold's rewrite of the queued rows (QueuedCall::fold). It copies words and reads no
    # split, so it takes no SHIFT.
    for tag, pst in WORDS:
        out.append((f"rebase.{tag}", "bcp", "_bcp_rebase_kernel",
                    _packed([_PTR_I32] * 9, pst, 0, 7) + ["i32"] * 2 + [WAVE_W], 1))
    for tag, pst in WORDS:
        for wave in (0, 1):
            # _bcp_probe_kernel(st, ab, lit, occ_off, occ_mid, occ_cls, init, ab_init, trail,
            # next, verdict, rowsum, mark, M, NW, TRAIL_CAP, N_JOBS, VER, KEEP_FROM, SHIFT, WAVE,
            # W, STOP) — the fixpoint's width-1 probes, with marks and kept states (QueuedCall::
            # launch_probes), for launches with no deadline.
            out.append((f"probe.{tag}.w{wave}", "bcp", "_bcp_probe_kernel",
                        _packed(_PROBE_ARGS, pst, 0, 6) + ["i32", wave, WAVE_W, 0], 1))
    # _bcp_clock_kernel(next, W) — a stamp of the device clock in a queued call's counter
    # buffer, which the call maps its deadlines from (QueuedCall).
    out.append(("clock", "bcp", "_bcp_clock_kernel", [_PTR_I64, WAVE_W], 1))
    # The queue and probe kernels built to stop at their launch's deadline (STOP 1, bcp.py's
    # _claim), for launches that have one: QueuedCall::run_jobs picks these or the keys above
    # per launch, so a launch with no deadline runs the claim loop it had before (issue 99).
    for tag, pst in WORDS:
        for wave in (0, 1):
            out.append((f"queue_stop.{tag}.w{wave}", "bcp", "_bcp_queue_kernel",
                        _packed(_QUEUE_PTRS, pst, 0, 6) + ["i32"] * 6
                        + [wave, WAVE_W, 1], 1))
    for tag, pst in WORDS:
        for wave in (0, 1):
            out.append((f"probe_stop.{tag}.w{wave}", "bcp", "_bcp_probe_kernel",
                        _packed(_PROBE_ARGS, pst, 0, 6) + ["i32", wave, WAVE_W, 1], 1))
    # The vivify kernels, a clause a job (QueuedCall::launch_vivify), each built plain and to
    # stop, as the queue kernel is.
    #   _bcp_vivify_kernel(st, ab, dec, occ_off, occ_mid, occ_cls, init, ab_init, trail, next,
    #   keep, rowsum, use, M, NW, B, TRAIL_CAP, N_JOBS, STAMP, SHIFT, WAVE, W, STOP) — the walk;
    #   _bcp_vivify_win_kernel(... the same ..., N_JOBS, WIN, STAMP, ...) — the walk with a base
    #   shared by a window's tests, two rows a program;
    #   _bcp_vivify_prefix_kernel(... as the walk ...) — the prefix rule, one propagation a
    #   clause.
    for name, fn, n_i32 in (("vivify", "_bcp_vivify_kernel", 6),
                            ("vivify_win", "_bcp_vivify_win_kernel", 7),
                            ("vivify_prefix", "_bcp_vivify_prefix_kernel", 6)):
        for stop in (0, 1):
            for tag, pst in WORDS:
                for wave in (0, 1):
                    out.append((f"{name}{'_stop' if stop else ''}.{tag}.w{wave}", "bcp", fn,
                                _packed([_PTR_I32] * 10, pst, 0, 6)
                                + [_PTR_I8, _PTR_I64, _PTR_I32]
                                + ["i32"] * (n_i32 + 1) + [wave, WAVE_W, stop], 1))
    return out


# ---------------------------------------------------------------- compilation

def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def compile_one(fn, signature: list, num_warps: int, target, num_stages: int = 3):
    """Compile one specialization. `signature` is positional, using triton's CLI conventions:
    a string like "*i32:16" is a typed argument with a 16-byte divisibility hint, an int is a
    constexpr value. Returns (cubin bytes, entry name, dynamic shared bytes)."""
    hints = {(i,): int(s.split(":")[1]) for i, s in enumerate(signature)
             if isinstance(s, str) and ":" in s}
    constants = {fn.arg_names[i]: s for i, s in enumerate(signature) if not isinstance(s, str)}
    sig = {fn.arg_names[i]: (s.split(":")[0] if isinstance(s, str) else "constexpr")
           for i, s in enumerate(signature)}
    for h in hints.values():
        assert h == 16, f"only 16-byte divisibility hints are used here, got {h}"
    attrs = {k: [["tt.divisibility", 16]] for k in hints}
    # Import ASTSource directly rather than via fn.create_binder(): the binder asks the driver
    # for the current target, which triton reports as inactive without a real GPU, making
    # cross-compilation (`--arch`) impossible on exactly the machines it exists for.
    from triton.compiler import ASTSource
    src = ASTSource(fn=fn, constexprs=constants, signature=sig, attrs=attrs)
    backend = triton.compiler.make_backend(target)
    options = backend.parse_options({"num_warps": num_warps, "num_stages": num_stages})
    cc = triton.compile(src, target=target, options=options.__dict__)
    if getattr(cc.metadata, "global_scratch_size", 0) or \
            getattr(cc.metadata, "profile_scratch_size", 0):
        raise RuntimeError(f"{fn.__name__}: kernel needs scratch buffers; AOT path assumes none")
    return cc.asm[backend.binary_ext], cc.metadata.name, int(cc.metadata.shared)


# ---------------------------------------------------------------- C emission

HEADER = """/* GENERATED by cpp/tools/build_kernels.py -- DO NOT EDIT.
 * Cubins AOT-compiled from cpp/kernels/bcp.py + cpp/kernels/helpers.py.
 */
#ifndef GPAP_KERNELS_GENERATED_H
#define GPAP_KERNELS_GENERATED_H
#include <stdint.h>

typedef struct {
    const char *key;          /* e.g. "trajectory.p32.w1.v1.f0" */
    const char *entry;        /* kernel symbol inside the cubin */
    const unsigned char *cubin;
    int32_t cubin_size;
    int32_t shared;           /* dynamic shared memory bytes required at launch */
    int32_t threads;          /* block size = 32 * num_warps */
    int32_t arch;             /* sm_XX this cubin was built for */
} gpap_kernel_desc;

#ifdef __cplusplus
extern "C" {
#endif
extern const gpap_kernel_desc gpap_kernel_table[];
extern const int32_t gpap_kernel_count;
#ifdef __cplusplus
}
#endif
#endif /* GPAP_KERNELS_GENERATED_H */
"""


def c_blob(name: str, data: bytes, chunk: int = 4096) -> str:
    """Emit the cubin as concatenated octal-escaped string literals: 4 source chars per byte
    (vs ~5-6 for an int array) and much faster for the C compiler to parse."""
    parts = []
    for i in range(0, len(data), chunk):
        body = "".join(f"\\{b:03o}" for b in data[i:i + chunk])
        parts.append(f'    "{body}"')
    return (f"static const unsigned char {name}[{len(data)}] = \n"
            + "\n".join(parts) + ";\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arch", type=int, default=None,
                    help="sm arch to build for (e.g. 89). Default: the local GPU's.")
    ap.add_argument("--out", type=Path, default=REPO / "cpp" / "src" / "generated")
    args = ap.parse_args()
    _require_triton_gather()

    arch = args.arch
    if arch is None:
        # Asked of the driver: Triton's own query needs torch (cuda_device.py).
        from cuda_device import visible_cc
        arch = visible_cc()
        if arch is None:
            ap.error("no CUDA GPU visible to name its architecture: pass --arch (e.g. 80)")
    target = triton.backends.compiler.GPUTarget("cuda", arch, 32)

    mods = {"bcp": _load_module(REPO / "cpp" / "kernels" / "bcp.py", "gpap_kernels_src"),
            "helpers": _load_module(REPO / "cpp" / "kernels" / "helpers.py", "gpap_helpers_src")}

    args.out.mkdir(parents=True, exist_ok=True)
    blobs, rows, total = [], [], 0
    for i, (key, mod, fn_name, sig, nw) in enumerate(kernel_specs()):
        fn = getattr(mods[mod], fn_name)
        cubin, entry, shared = compile_one(fn, sig, nw, target)
        blobs.append(c_blob(f"k{i}_cubin", cubin))
        rows.append(f'    {{"{key}", "{entry}", k{i}_cubin, {len(cubin)}, {shared}, '
                    f'{32 * nw}, {arch}}},')
        total += len(cubin)
        print(f"  {key:<34} {len(cubin):>7} B  shared={shared:<4} threads={32 * nw}", flush=True)

    (args.out / "gpap_kernels.h").write_text(HEADER)
    with open(args.out / "gpap_kernels.c", "w") as f:
        f.write('/* GENERATED by cpp/tools/build_kernels.py -- DO NOT EDIT. */\n')
        f.write('#include "gpap_kernels.h"\n\n')
        f.writelines(blobs)
        f.write("\nconst gpap_kernel_desc gpap_kernel_table[] = {\n")
        f.write("\n".join(rows))
        f.write("\n};\n")
        f.write(f"const int32_t gpap_kernel_count = {len(rows)};\n")
    print(f"\n{len(rows)} kernels, {total / 1024:.0f} KiB of cubin -> {args.out}/gpap_kernels.c "
          f"(sm_{arch})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
