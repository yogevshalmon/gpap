"""What the first visible CUDA device is, asked of the NVIDIA driver with the standard library alone.

    python cpp/tools/cuda_device.py            # its compute capability, two digits: <major><minor>
    python cpp/tools/cuda_device.py --name     # the driver's name for it
    python cpp/tools/cuda_device.py --memory   # <total bytes> <free bytes>

It prints nothing, and exits 0, where there is no driver or no device. The kernels are compiled
ahead of time for one architecture (cpp/tools/build_kernels.py), so the build asks which one this
machine has, before libgpap exists to answer; the artifact's scripts ask for the card's name and
memory at the same point. Triton's own query needs torch, which gpap does not install (GitHub
issue 107). The driver honours CUDA_VISIBLE_DEVICES, as the engine does, so this names the device
the engine would run on. Once libgpap is built, `gpap info` and `gpap.engine.device_info` say the
same and more.
"""
import ctypes
import os
import sys

_MAJOR, _MINOR = 75, 76     # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR / _MINOR (cuda.h)


def _device():
    """(libcuda, CUdevice 0), or None without a driver or a device."""
    try:
        cu = ctypes.CDLL(os.environ.get("GPAP_CUDA_LIB") or "libcuda.so.1")
    except OSError:
        return None
    dev = ctypes.c_int()
    if cu.cuInit(0) != 0 or cu.cuDeviceGet(ctypes.byref(dev), 0) != 0:
        return None
    return cu, dev


def visible_cc() -> "int | None":
    """major * 10 + minor of device 0, or None."""
    found = _device()
    if found is None:
        return None
    cu, dev = found
    major, minor = ctypes.c_int(), ctypes.c_int()
    if (cu.cuDeviceGetAttribute(ctypes.byref(major), _MAJOR, dev) != 0
            or cu.cuDeviceGetAttribute(ctypes.byref(minor), _MINOR, dev) != 0):
        return None
    return major.value * 10 + minor.value


def visible_name() -> "str | None":
    found = _device()
    if found is None:
        return None
    cu, dev = found
    buf = ctypes.create_string_buffer(256)
    if cu.cuDeviceGetName(buf, len(buf), dev) != 0:
        return None
    return buf.value.decode(errors="replace")


def visible_memory() -> "tuple[int, int] | None":
    """(total, free) bytes of device 0, free as the driver measures it in the device's primary
    context, which this makes (as an engine would) and releases."""
    found = _device()
    if found is None:
        return None
    cu, dev = found
    ctx = ctypes.c_void_p()
    free, total = ctypes.c_size_t(), ctypes.c_size_t()
    if cu.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev) != 0:
        return None
    try:
        if (cu.cuCtxSetCurrent(ctx) != 0
                or cu.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(total)) != 0):
            return None
        return total.value, free.value
    finally:
        cu.cuDevicePrimaryCtxRelease(dev)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "--arch"
    if what == "--arch":
        got = visible_cc()
    elif what == "--name":
        got = visible_name()
    elif what == "--memory":
        mem = visible_memory()
        got = f"{mem[0]} {mem[1]}" if mem else None
    else:
        sys.exit(f"usage: {sys.argv[0]} [--arch | --name | --memory]")
    if got is not None:
        print(got)
