"""OPTIONAL ABC-based circuit encoder: unroll + logic-optimize with berkeley-abc, then Tseitin the
resulting AIG — a drop-in alternative to the native encoders in `bench.py` and `aig2cnf.py`.
Propagate dominates sampling wall and scales with M, and ABC's structural hashing, `dc2` rewriting
and `fraig` SAT-sweeping shrink the unrolled circuit well below a gate-by-gate Tseitin
(docs/findings/INSIGHTS.md).

Soundness: `strash`/`dc2`/`fraig`/`&fraig`/`scorr` are function-preserving and `zero` +
`frames -F T -i` reproduces our reset-state-0 unroll exactly, gated by tests/circuits/test_abc_encoder.py,
which enumerates the projected solution set under both encoders and asserts SET EQUALITY. `zero`
is MANDATORY: without it ABC turns the T=0 register state into FREE primary inputs.

The `opt` presets: "full" optimizes AFTER unrolling (`dc2; dc2; fraig`) — the best shrink, since
the post-unroll fraig catches cross-frame equivalences, but that fraig is also the whole cost;
"fast" optimizes the SEQUENTIAL AIG first, unrolls, then runs one post `dc2`; "auto" picks "full"
below a small estimated unrolled size, else "fast". ABC is never vendored and never a hard
dependency (`scripts/build_abc.sh`), and callers fall back to the native encoders.
"""
import os
import shutil
import subprocess
import tempfile

from gpap import paths

from gpap.circuits.aiger import Aig, read_aiger, split_frame_name

# (pre_frames, post_frames) script halves; either may be empty. "fast"'s post pass is dc2 ONLY:
# a post-unroll equivalence sweep carries both the cross-frame collapse and the unbounded cost.
ABC_OPT_PRESETS = {
    "full": ("", "dc2; dc2; fraig"),
    "fast": ("dc2; dc2; fraig", "dc2"),
}
# `auto` switches full->fast above this estimated raw unrolled AND count (an overestimate).
AUTO_FAST_EST_ANDS = 50_000


def find_abc(explicit: str | None = None) -> str | None:
    """Locate an `abc` binary: explicit path -> $GPAP_ABC -> PATH -> GPAP's tool dir, else None."""
    for cand in (explicit, os.environ.get("GPAP_ABC")):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    found = shutil.which("abc")
    if found:
        return found
    cand = str(paths.tool("abc"))
    return cand if os.path.isfile(cand) and os.access(cand, os.X_OK) else None


def abc_available(explicit: str | None = None) -> bool:
    return find_abc(explicit) is not None


class _AbcError(RuntimeError):
    pass


def resolve_opt(opt: str, est_unrolled_ands: int) -> str:
    if opt == "auto":
        return "fast" if est_unrolled_ands > AUTO_FAST_EST_ANDS else "full"
    if opt not in ABC_OPT_PRESETS:
        raise ValueError(f"unknown abc opt preset {opt!r} (full | fast | auto)")
    return opt


def _scratch_aig() -> str:
    """An intermediate AIG in the one scratch directory (gpap/paths.py)."""
    from gpap import paths
    return paths.scratch_file("abc", ".aig")


#: Characters abc cannot carry in a script argument even inside quotes, each MEASURED against the
#: real binary: tab, newline and carriage return are rewritten to a space, a double quote ends the
#: quoting, and a single quote is stripped and swallows the rest of the script into the filename.
#: Every one of them silently produced no output and surfaced as "abc produced no framed AIG" —
#: the failure `_q` exists to prevent — so they are refused by name instead.
_ABC_UNQUOTABLE = '"\'\n\r\t'


def _q(path: str) -> str:
    """A path as an abc script argument. abc splits its script on whitespace, so an unquoted path
    with a space in it silently becomes two arguments and the command writes nothing (the caller
    then reports "abc produced no framed AIG"). abc does honour double quotes — verified for
    spaces, `;`, glob characters, `$`, `&`, `|`, a backtick, a leading dash and UTF-8 — so quoting
    is the fix, with the five characters in `_ABC_UNQUOTABLE`, which quoting does NOT survive,
    refused up front. This binds for the USER's circuit path and, since the intermediates moved
    into `<repo>/.gpap/tmp`, for a checkout whose own directory has one of them in it."""
    bad = [c for c in _ABC_UNQUOTABLE if c in path]
    if bad:
        raise _AbcError(f"abc cannot be given a path containing {bad[0]!r}: {path!r} — "
                        f"rename it, or use the native encoder (--encoder tseitin)")
    return f'"{path}"'


def _run_abc(abc: str, script: str, timeout: float = 1800.0) -> str:
    from gpap import paths

    # Run in a scratch cwd: abc drops an `abc.history` wherever it is invoked (paths are absolute).
    with tempfile.TemporaryDirectory(prefix="gpap-abc-", dir=paths.tmp_dir()) as cwd:
        p = subprocess.run([abc, "-q", script], capture_output=True, text=True,
                           timeout=timeout, cwd=cwd)
    if p.returncode != 0:
        raise _AbcError(f"abc failed (rc={p.returncode}): {(p.stderr or p.stdout).strip()[:400]}")
    return p.stdout


def unroll_optimize_to_aig(input_path: str, cycles: int, aig_path: str, *,
                           abc: str | None = None, opt: str = "full") -> None:
    """Run ABC: read circuit -> AIG -> pin registers to 0 -> [pre-opt] -> unroll `cycles` frames
    -> [post-opt] -> write binary AIGER with the I/O symbol table."""
    exe = find_abc(abc)
    if exe is None:
        raise _AbcError("no `abc` binary found (build it with scripts/build_abc.sh)")
    reader = "read_aiger" if input_path.endswith((".aig", ".aag")) else "read_bench"
    pre, post = ABC_OPT_PRESETS[opt]
    pre = f"{pre}; " if pre else ""
    post = f"{post}; " if post else ""
    input_path, aig_path = os.path.abspath(input_path), os.path.abspath(aig_path)
    out = _run_abc(exe, f"{reader} {_q(input_path)}; strash; zero; {pre}frames -F {cycles} -i; "
                        f"{post}write_aiger -s {_q(aig_path)}")
    if not os.path.exists(aig_path) or os.path.getsize(aig_path) == 0:
        # abc reports command failures on stdout with exit code 0 — surface its message.
        raise _AbcError(f"abc produced no framed AIG for {input_path}: {out.strip()[-300:]}")


def _read_framed(input_path: str, cycles: int, abc, opt) -> Aig:
    tmp = _scratch_aig()
    try:
        unroll_optimize_to_aig(input_path, cycles, tmp, abc=abc, opt=opt)
        return read_aiger(tmp)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _framed_to_cnf(faig: Aig, T: int, in_names: list[str], out_names: list[str],
                   target: list[bool], pin_count: int | None):
    """Tseitin the framed (combinational) AIG and pin the last-cycle outputs. Signal identity is
    POSITIONAL — `frames` emits CIs/COs frame-major in original order — so this works for nameless
    AIGER inputs; parseable `<name>_<frame>` symbols are VERIFIED against it."""
    from gpap.circuits.bench import CnfBuilder

    n_in, n_out = len(in_names), len(out_names)
    if faig.n_latches:
        raise _AbcError("framed AIG still has latches — `frames` did not unroll")
    if faig.n_inputs != n_in * T or faig.n_outputs != n_out * T:
        raise _AbcError(f"framed AIG I/O count mismatch: I={faig.n_inputs} (want {n_in}x{T}), "
                        f"O={faig.n_outputs} (want {n_out}x{T})")
    for k, nm in faig.input_names.items():
        sp = split_frame_name(nm)
        if sp and sp[0] in in_names and (sp[0] != in_names[k % n_in] or sp[1] != k // n_in):
            raise _AbcError(f"framed input {k} named {nm!r} contradicts positional layout")
    for k, nm in faig.output_names.items():
        sp = split_frame_name(nm)
        if sp and sp[0] in out_names and (sp[0] != out_names[k % n_out] or sp[1] != k // n_out):
            raise _AbcError(f"framed output {k} named {nm!r} contradicts positional layout")

    # CNF var `v` == AIG var `v` (1..M); one extra var pinned FALSE encodes the AIGER constants.
    b = CnfBuilder()
    b.nv = faig.max_var + 1
    const = b.nv
    b.clauses = [[-const]]

    def lit(aig_lit: int) -> int:
        if aig_lit == 0:
            return const
        if aig_lit == 1:
            return -const
        v = aig_lit >> 1
        return -v if (aig_lit & 1) else v

    for lhs, r0, r1 in faig.ands:
        y, a, c = lit(lhs), lit(r0), lit(r1)
        b.clauses.append([-y, a])
        b.clauses.append([-y, c])
        b.clauses.append([y, -a, -c])

    pin = range(n_out) if pin_count is None else range(min(pin_count, n_out))
    for j in pin:
        ol = lit(faig.outputs[(T - 1) * n_out + j])
        b.clauses.append([ol if target[j] else -ol])

    # Support var for input i at cycle t = framed CI t*n_in+i -> AIG var (index+1), input-major.
    support = [t * n_in + i + 1 for i in range(n_in) for t in range(T)]
    labels = [f"{in_names[i]}@{t}" for i in range(n_in) for t in range(T)]
    return b, support, labels


def build_cnf_abc(circ, bench_path: str, cycles: int, seed: int, pin_outputs: int | None = None,
                  *, abc: str | None = None, opt: str = "auto", target=None):
    """ABC-encoded counterpart of `bench.build_cnf`, returning (builder, support, target,
    support_labels) exactly like the native encoder. The pinned target comes from the same
    simulation of the ORIGINAL circuit and seed, so both encoders describe one solution space."""
    from gpap.circuits.bench import random_target

    inputs, outputs, _dffs, gates = circ
    if target is None:
        target = random_target(circ, cycles, seed)

    opt = resolve_opt(opt, len(gates) * cycles)
    faig = _read_framed(bench_path, cycles, abc, opt)
    # Like the native encoder, only the PINNED prefix of the outputs is read from `target`: a
    # caller pinning `pin_outputs` may hand a partial dict holding just those.
    pinned = list(outputs) if pin_outputs is None else list(outputs)[:pin_outputs]
    values = [target[o] for o in pinned] + [False] * (len(outputs) - len(pinned))
    b, support, labels = _framed_to_cnf(faig, cycles, list(inputs), list(outputs),
                                        values, pin_outputs)
    return b, support, target, labels


def build_cnf_abc_aig(aig: Aig, aig_path: str, cycles: int, seed: int,
                      pin_outputs: int | None = None, *, abc: str | None = None,
                      opt: str = "auto", target=None):
    """ABC-encoded counterpart of `aig2cnf.build_cnf_aig` (.aig/.aag input)."""
    from gpap.circuits.aig2cnf import input_labels, random_target_aig

    if any(r for _cur, _nxt, r in aig.latches):
        # ABC's `zero` would silently override a reset-1 latch to 0 and change the sampled
        # space — refuse rather than mis-encode.
        raise _AbcError(f"{aig_path}: latches with reset=1 — use the native encoder "
                        "(encoder='tseitin'), which honours AIGER reset values")
    T = 1 if aig.n_latches == 0 else cycles
    if target is None:
        target = random_target_aig(aig, T, seed)

    opt = resolve_opt(opt, len(aig.ands) * T)
    # Hand ABC a canonical BINARY rewrite rather than the original file: its read_aiger rejects
    # ASCII `aag`. Symbols are preserved, so the frames name-verify still applies.
    from gpap.circuits.aiger import write_aiger_binary
    tmp = _scratch_aig()
    try:
        write_aiger_binary(aig, tmp)
        faig = _read_framed(tmp, T, abc, opt)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    names = input_labels(aig)
    out_names = [aig.output_names.get(j, f"o{j}") for j in range(aig.n_outputs)]
    b, support, labels = _framed_to_cnf(faig, T, names, out_names, target, pin_outputs)
    return b, support, target, labels
