"""Linux child lifetime follows its own training parent only."""
import ctypes
import os
import signal


def follow_parent_lifetime():
    original_parent = os.getppid()
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
        raise OSError(ctypes.get_errno(), 'PR_SET_PDEATHSIG failed')
    if os.getppid() != original_parent:
        raise SystemExit('Training parent exited during worker startup')
