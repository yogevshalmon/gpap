"""The device an engine runs on, named as every face names it: a NUMBER, the ordinal of a device of
the backend `$GPAP_BACKEND` names ("cuda", the default, or "opencl": docs/OPENCL.md). The C ABI
(`gpap_engine_options.device`), the C++ face and `gpap.memory` take the same number; there is no
device object.

`device_count()` and `device_info()` ask the library what it sees, without building an engine.
"""
import operator


def resolve_device(device) -> int:
    """`device` as an ordinal: None is 0, and an integer passes through. Anything else is refused
    before any work. A `torch.device` was the argument before 0.5 (GitHub issue 107), and a
    string such as "cuda:1" would name the backend, which `$GPAP_BACKEND` does."""
    if device is None:
        return 0
    try:
        if isinstance(device, bool):
            raise TypeError
        n = operator.index(device)
    except TypeError:
        raise TypeError(f"device must be a device number (0, 1, ...) of the backend "
                        f"GPAP_BACKEND names, not {device!r}: gpap takes no torch.device and "
                        f"no 'cuda:1' string") from None
    if n < 0:
        raise ValueError(f"device must be a device number, 0 or more; got {n}")
    return n


def device_arg(text: str) -> int:
    """`--device`'s argparse type: a device number, 0 or more. argparse turns the error into a
    usage message."""
    return resolve_device(int(text))


def device_count() -> int:
    """How many devices the backend a new engine gets sees: 0 where it sees none (no GPU, or no
    driver library), the reason in `gpap.engine._core.last_error()`."""
    from gpap.engine import _core
    return _core.device_count()


def device_info(device=None) -> dict:
    """What the backend says about one device, without building an engine: `backend`, `device`,
    `name`, `total` and `free` bytes (`free` is None where the backend cannot measure it, as on
    opencl), `compute_units` (multiprocessors on cuda) and `capability` ("8.9"; None on opencl).
    Raises for a device past `device_count()`."""
    from gpap.engine import _core
    d = resolve_device(device)
    info = _core.device_info(d)
    return {"backend": _core.backend(), "device": d, "name": info.name,
            "total": int(info.total_bytes), "free": int(info.free_bytes) or None,
            "compute_units": int(info.compute_units),
            "capability": f"{info.cc_major}.{info.cc_minor}" if info.cc_major else None}
