"""Could this host rebuild the kernels?

This is a BUILD-CAPABILITY probe, not a runtime requirement. The engine runs from the cubins
already embedded in libgpap (see cpp/kernels/), so a production host needs `libcuda.so.1` and
nothing else — use `gpap.engine.core_available()` to ask whether the engine can run.

What this answers is the different question "could I rebuild the kernels here?", which is what
`gpap info` reports and what `scripts/build_core.sh` needs: Triton compiles a trivial kernel
ahead of time, as `cpp/tools/build_kernels.py` compiles the real ones, for the architecture the
build targets, and launches nothing (a launch would need torch, which Triton's CUDA driver asks
for). It is deliberately NOT the gate for the GPU test suite: those tests exercise the C core, so
they gate on `core_available()`.
"""

_avail_cache: "bool | None" = None


def _target_arch() -> int:
    """The architecture scripts/build_core.sh compiles for: the visible GPU's, asked of the driver
    by the checkout's cpp/tools/cuda_device.py, or sm_80 where none is visible."""
    import importlib.util
    from pathlib import Path
    probe = Path(__file__).resolve().parents[2] / "cpp" / "tools" / "cuda_device.py"
    try:
        spec = importlib.util.spec_from_file_location("_gpap_cuda_device", probe)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.visible_cc() or 80
    except Exception:  # noqa: BLE001 — no checkout beside the package: the build's default
        return 80


def kernel_available() -> bool:
    """True iff triton imports and compiles a trivial kernel for `_target_arch()` (cached)."""
    global _avail_cache
    if _avail_cache is not None:
        return _avail_cache
    try:
        import triton
        import triton.language as tl
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource

        @triton.jit
        def _probe_kernel(x_ptr):
            tl.store(x_ptr + tl.program_id(0), 1)

        src = ASTSource(fn=_probe_kernel, constexprs={}, signature={"x_ptr": "*i32"}, attrs={})
        target = GPUTarget("cuda", _target_arch(), 32)
        options = triton.compiler.make_backend(target).parse_options({})
        triton.compile(src, target=target, options=options.__dict__)
        ok = True
    except Exception:  # noqa: BLE001 — any import or compile failure means "cannot build"
        ok = False
    _avail_cache = ok
    return ok
