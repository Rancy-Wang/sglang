# Environment repair: task-local duplex X5 HTTP relay

This is infrastructure work, not a new kernel candidate. It does not modify
`~/.ssh/x5-via-bus-proxy.py`, SSH config or an existing control connection.

1. **Purpose.** Remove a plausible bidirectional backpressure deadlock in
   the current HTTP CONNECT relay while retaining its authentication and
   destination. This does not establish the cause of the observed remote
   outage without a later controlled remote test.
2. **Steps.** Add task-local `x5_threaded_proxy.py`. Preserve proxy environment
   precedence, URL decoding, Basic proxy authorization, CONNECT status/header
   checks and handshake timeout. Restrict both local and remote destinations
   to `x5.mit.edu:22`. After CONNECT, use one thread for stdin→socket and one
   for socket→stdout. Only the latter writes stdout. Stdin EOF half-closes
   socket write; socket EOF closes stdout while allowing upstream to finish.
3. **Scope.** New task-local script and this plan only. Require a task BUS1
   ControlMaster path supplied by root; use it explicitly with
   `ControlMaster=no`, `ProxyCommand=false`, BatchMode and strict host-key
   checking so an absent master cannot silently open a new network route.
   No SSH connection, reconnect, GPU run or global configuration change is
   performed by this subtask.
4. **Success.** CPU socketpair/pipe fixtures verify simultaneous large streams
   in both directions byte-for-byte by length and SHA256, independent
   backpressure, both EOF orderings and bounded error termination. The
   existing CONNECT/auth source behavior remains equivalent, with the stated
   stricter destination allowlist. A later root-owned remote transfer must
   succeed before claiming the environment repair worked remotely.
5. **Risks.** Blocking writes remain valid backpressure within each direction;
   threads remove their coupling, not a stalled external consumer. EOF on one
   direction must not truncate the other. On a worker error, socket shutdown
   wakes the opposite socket operation; a daemon blocked on pipe input is
   abandoned only when the relay process exits. Error text goes only to
   stderr and never prints proxy credentials. Master health and network
   failures are separate from this pump mechanism.
6. **Validation.** Compare the preserved handshake source and subprocess argv
   locally. Run exact remote-pump code in child processes with socketpair and
   pipes, streaming at least512MiB each way without buffering full payloads
   in memory. Use deterministic data, independent readers/writers, small
   socket buffers, staggered readers and half-close tests. Verify bad
   destination/missing master parameters are rejected before exec. All
   networking in this subtask is local socketpair/loopback fixture traffic;
   root owns any later task-master interface and remote smoke test.

Source finding: the original relay waits only for readable descriptors, then
performs blocking `sock.sendall` or a complete blocking stdout-write loop in
the same thread. If either output fills, the other readable direction is no
longer serviced. Protocol flow-control traffic can therefore be delayed by
the very data whose progress depends on that traffic. Two independent pumps
permit socket receive while socket send blocks, and stdin receive while
stdout write blocks. CPython releases its interpreter lock around these
blocking I/O operations; no polling or unbounded user-space queues are needed.

Root supplied the new task-only BUS1 master interface
`--bus-control-path /tmp/vq3-20261130-bus1.sock`. Example ProxyCommand payload
(not executed by this subtask):

```bash
python3 <task>/x5_threaded_proxy.py \
  --bus-control-path /tmp/vq3-20261130-bus1.sock x5.mit.edu 22
```

The script requires an existing Unix socket and uses `/usr/bin/ssh -S` with
the BUS1 alias `InfiniAI-BUS`. Socket existence is not a health proof; root
owns the master health check and subsequent X5 connection.

CPU verification completed on the exact `_DUPLEX_SOURCE` used remotely:

- Simultaneous512MiB each way (1GiB total),8KiB socket buffers,64KiB writes,
  odd-sized32749-byte reads and staggered reader startup. Both byte counts
  and stream SHA256 values matched. Upstream:
  `de8b30a60b4f46403ac95d6fd8345eb732a7fd1c3dade71ae76df8c2e05691dd`;
  downstream:
  `16d2356b7aa82b75e97f2cf50af3d7bc1ea974eed468d6718824a59f50887eed`.
- Stdin EOF first and socket EOF first each preserved a16MiB stream in the
  opposite direction. A broken stdout pipe exited with error within3 seconds
  while the stdin pipe remained open, demonstrating no indefinite join of
  the blocked upstream daemon.
- The preserved CONNECT/auth setup is AST-equivalent to the original
  script. Local loopback HTTP200/407 fixtures verified percent-decoded Basic
  authorization, fragmented response headers, immediate post-header banner
  preservation, rejection status and absence of credentials in errors.
- A fake local Unix socket and intercepted `execv` verified the exact SSH
  argv, strict destination, explicit master and disabled network fallback.
  Invalid destinations/missing socket parameters failed before exec.
- Python/source checks and `git diff --check` passed. The original global
  script's SHA256 was unchanged. SSH exec count0; GPU run count0. These are
  CPU correctness results, not a remote throughput or recovery result.
