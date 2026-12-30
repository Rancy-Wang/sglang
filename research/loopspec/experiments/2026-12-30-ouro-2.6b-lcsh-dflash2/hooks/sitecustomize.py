"""Read-only observer, injected only into untimed diagnostic services.

All device-to-host reads happen outside CUDA capture. Capture records copies into
the replay graph itself, so no Python forward hook is assumed to fire on replay.
"""

import importlib.machinery
import os
import sys


class Observe:
    def find_spec(self, fullname, path, target=None):
        if fullname != "sglang.srt.speculative.lcs_worker":
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        original = spec.loader.exec_module

        def load(module):
            original(module)
            from observer import install

            install(module)

        spec.loader.exec_module = load
        return spec


if os.environ.get("OL30_OBSERVE"):
    sys.meta_path.insert(0, Observe())
