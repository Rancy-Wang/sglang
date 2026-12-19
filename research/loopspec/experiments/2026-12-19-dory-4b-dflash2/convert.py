"""Check the exporter interpreter itself, then enter the original SpecForge CLI."""

import runpy
from common import provenance

if __name__ == "__main__":
    print("SpecForge CLI", provenance(), flush=True)
    runpy.run_module("specforge.cli", run_name="__main__", alter_sys=True)
