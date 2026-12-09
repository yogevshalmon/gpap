"""Could this host rebuild the kernels?

This is a BUILD-CAPABILITY probe, not a runtime requirement. The engine runs from the cubins
already embedded in libgpap (see cpp/kernels/), so a production host needs `libcuda.so.1` and
nothing else — use `gpap.engine.core_available()` to ask whether the engine can run.

What this answers is the different question "could I rebuild the kernels here?", which is what
`gpap info` reports and what `scripts/build_core.sh` needs: Triton compiles a trivial kernel
ahead of time, as `cpp/tools/build_kernels.py` compiles the real ones, for a fixed target and
without a GPU (a launch would need torch, which Triton's CUDA driver asks for). It is
deliberately NOT the gate for the GPU test suite: those tests exercise the C core, so they gate on
`core_available()`.
"""

_avail_cache: "bool | None" = None


def kernel_available() -> bool:
    """True iff triton imports and compiles a trivial kernel for sm_80 (cached)."""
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
        target = GPUTarget("cuda", 80, 32)
        options = triton.compiler.make_backend(target).parse_options({})
        triton.compile(src, target=target, options=options.__dict__)
        ok = True
    except Exception:  # noqa: BLE001 — any import or compile failure means "cannot build"
        ok = False
    _avail_cache = ok
    return ok
