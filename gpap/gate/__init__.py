"""`gpap gate`: does a change keep gpap's answers?

It builds an old and a new gpap, gives both the same inputs, and compares every answer. Each side
is run by its OWN `gpap/gate/worker.py`, so the two may differ in every interface; what they share
is the input files (cases.py) and the form of the answers. Random formulas are checked against a
pure-Python propagator too (oracle.py), which sees what a comparison cannot: a bug both sides have.

Only answers the engine's contract fixes are compared, so a difference is never timing. "Same
answers" is evidence about the inputs that ran, not a proof.
"""
