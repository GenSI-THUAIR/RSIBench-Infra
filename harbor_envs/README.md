# Modal environment

`harbor_envs.modal:ModalEnvironment` extends the pinned upstream Harbor Modal provider with
isolated service deployment, read-only model Volumes, input verification, trajectory collection,
and resource cleanup. `abstract_mlplat/` contains shared lifecycle, trajectory, and retry helpers.

There is one supported runtime provider. Authenticate with your own Modal workspace. Model services use IPv4, private sandbox namespaces, and authenticated Modal management.

`abstract_mlplat/trajectory.py` collects agent session logs over the exec channel only: it measures
each remote source (length plus the SHA-256 of exactly that many bytes), transfers it in bounded
chunks that resume on a chunk boundary, verifies the reassembled digest, and archives raw bytes
before any conversion. Chunking is what keeps multi-megabyte logs transferable, because a single
whole-file command exceeds the channel response limit. See
[Agent trajectory collection](../docs/running.md#agent-trajectory-collection) for the operator view.
