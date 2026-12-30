"""The reference BCP, the oracle for the engine's kernels. It lives in gpap/gate/reference.py, which
`gpap gate` checks random formulas with, so the tests and the gate hold the engine to one rule."""
from gpap.gate.reference import assigned_set, lit_idx, ref_bcp  # noqa: F401
