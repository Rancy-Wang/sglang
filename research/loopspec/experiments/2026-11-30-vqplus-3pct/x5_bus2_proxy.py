"""Task-only SSH relay: reuse BUS2 master, retain X5 host authentication.

Purpose: recover the stalled BUS1 HTTP relay without global SSH changes.
Steps: reuse the existing trusted relay code and BUS2 ControlMaster.
Scope: one local proxy helper; no driver/model/kernel or credential changes.
Success: authenticated X5 prompt and bounded artifact hashes.
Risk: BUS2 may have the same proxy restriction; one bounded attempt only.
Validation: syntax, existing host-key check, hostname and artifact hashes.
"""
import os
import runpy
import shlex
import sys

if len(sys.argv) != 3:
    raise SystemExit("Expected host and port")
host, port = sys.argv[1], int(sys.argv[2])
if host != "x5.mit.edu" or port != 22:
    raise SystemExit("Only the existing X5 destination is permitted")
relay = runpy.run_path("/Users/x.puppet/.ssh/x5-via-bus-proxy.py")["REMOTE_RELAY"]
command = shlex.join(["env", "HTTPS_PROXY=http://10.5.0.117:1089", "python3", "-c", relay, host, str(port)])
os.execv("/usr/bin/ssh", ["ssh", "-S", "/tmp/vq3-20261130-bus2.sock",
    "-o", "ControlMaster=no", "-o", "ProxyCommand=false", "-o", "BatchMode=yes",
    "-T", "InfiniAI-BUS-2", command])
