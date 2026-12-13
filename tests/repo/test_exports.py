"""What the built libgpap exports to the dynamic linker. Needs a built library
(scripts/build_core.sh) and binutils' `nm`; no GPU."""
import shutil
import subprocess

import pytest

pytestmark = pytest.mark.core


def test_libgpap_exports_nothing_of_the_opencl_launch_rules():
    """<gpap/opencl_launch.hpp> is compiled into libgpap and into every host plug that includes
    it. A definition of it the library exports is bound once per process (the kernel list as a
    unique symbol, an inline function as a weak one), so a host built against another release's
    header would replace the library's own, and GPAP's OpenCL plug would read the host's kernel
    list. The library exports no `gpap::opencl::` symbol, so each keeps its own."""
    nm = shutil.which("nm")
    if nm is None:
        pytest.skip("needs nm (binutils)")
    from gpap.engine import _core
    lib = next((c for c in _core._candidates() if c.exists()), None)   # the one Python loads
    if lib is None:
        pytest.skip("libgpap not built (scripts/build_core.sh)")
    out = subprocess.run([nm, "-D", "--defined-only", "-C", str(lib)], capture_output=True,
                         text=True, timeout=60, check=True).stdout
    assert "gpap::engine_create_on(" in out, "nm did not list the library's C++ entry points"
    leaked = [line for line in out.splitlines() if "gpap::opencl::" in line]
    assert not leaked, "\n".join(leaked)
