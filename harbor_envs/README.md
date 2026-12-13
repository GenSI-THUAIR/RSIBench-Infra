# Modal environment

`harbor_envs.modal:ModalEnvironment` extends the pinned upstream Harbor Modal provider with
isolated service deployment, read-only model Volumes, input verification, trajectory collection,
and resource cleanup. `abstract_mlplat/` contains shared lifecycle, trajectory, and retry helpers.

There is one supported runtime provider. Authenticate with your own Modal workspace. Model services use IPv4, private sandbox namespaces, and authenticated Modal management.

The adapter is always selected by import path, never by environment type: a run configuration names
it under `environment.import_path`, and `scripts/run/run_task_model.py` forwards a bare `--env modal`
to the Harbor CLI as the same import path, because a bare type clears `import_path` and would hand
the run to the upstream provider without the read-only Volumes or the service network convention.
See [Environment selection](../configs/README.md#environment-selection).

`harbor_envs/modal/environment.py` also decides where an Agent sandbox mounts the read-only
Volumes a task declares, because Modal refuses to mount one Volume inside another: a task whose
evaluation data is declared at an ancestor of a model mount cannot have both mounted where its
contract names them. `_plan_agent_readonly_volumes()` keeps every model mount at its exact path
and mounts such a data volume at a sibling path instead (`/mnt/.rsibench-readonly-data-<n>`,
read-only like the rest); `_ensure_job()` then links each staged entry into the declared directory
once the sandbox is up, leaving out the readiness marker each asset volume carries and any name the
model mount already provides, so an agent reads the data at the path its contract declares and the
model weights stay where they were mounted. A data mount that collides with a model mount any
other way is rejected while the plan is built, before a sandbox exists; a link pass that fails is
reported with the staged pair it was populating, because that path is named by nothing the task
declared.

`modal/sandbox_bootstrap.py` runs during each task image build, before any task file is injected: it
gives an engine source tree that carries no history of its own a fixed-identity commit so two builds
of the same sources freeze the same tree, records the clean work tree through a scratch index so the
engine's own index and history stay untouched, publishes that tree hash where the solution scripts
and the collect hook read it (`HARBOR_BASELINE_TREE_FILE`, `/tmp/.harbor-git-baseline-tree` by
default, so the writer and those readers relocate together), and creates the `/logs` and
`/workspace/deploy` directories. Task files are copied in only afterwards, so the frozen tree stays
the clean engine source every agent submission is later diffed against.

`abstract_mlplat/mlplatform_base.py` holds the lifecycle every evaluation walks before an agent
starts: it waits for the exec channel, waits for the accelerator topology the task declared, claims
the pod workdir, empties the trial-scoped directories, and moves files in and out of the pod through
the exec channel in checksum-verified chunks. The workdir claim is what keeps two runs that share a
job from deleting each other's files, and its owner tag is `<session-id>:<launcher-pid>`, so both
the claim and the release compare whole lines (`grep -qxF`): a substring comparison would hand the
lock to a stranger whose pid merely extends ours, and would let a finishing run delete that
stranger's lock. A lock is reclaimed only when it is older than the stale window or when its
recorded pid is provably gone from this host.

`abstract_mlplat/trajectory.py` collects agent session logs over the exec channel only: it measures
each remote source (length plus the SHA-256 of exactly that many bytes), transfers it in bounded
chunks that resume on a chunk boundary, verifies the reassembled digest, and archives raw bytes
before any conversion. Chunking is what keeps multi-megabyte logs transferable, because a single
whole-file command exceeds the channel response limit. See
[Agent trajectory collection](../docs/running.md#agent-trajectory-collection) for the operator view.

`agents.py` adds `ExitToleranceMixin` and `harbor_envs.agents:ExitTolerantOpenCode`, which treat a
broken-pipe exit code as a warning when the agent has already delivered its submission layer. The
mixin only tolerates an unclassified `NonZeroAgentExitCodeError` whose text matches a broken-pipe
signature and no other failure family, and only after a read-only probe finds a non-empty,
gzip-framed layer; the collect hook and the verifier remain the authoritative validators. Each
ruling is recorded in `<trial>/agent/exit-tolerance.json` and in the agent context metadata. See
[Tolerate a broken-pipe agent exit](../docs/running.md#tolerate-a-broken-pipe-agent-exit).

The subclass is never substituted automatically. `strict_opencode_notice` resolves the agents a run
will actually use — a command-line selection replaces the configured ones, exactly as Harbor does —
and returns a reminder when one of them is OpenCode without the tolerance; `scripts/run/run_task.sh`
prints it on standard error before handing off to `harbor run`, and changes nothing else. See
[Why the tolerance is opt-in](../docs/running.md#why-the-tolerance-is-opt-in).
