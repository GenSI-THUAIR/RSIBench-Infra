# Trusted evaluation

`inference/runtime_infer_verifier.py` manages Modal smoke, calibration, and formal scoring.
`inference/infer_verifier.py` preserves the correctness and throughput protocol;
`delivery/` handles OCI layers, clean baselines, service startup, and input identity.
`grading/` applies the GRM rubric using explicitly supplied judge credentials.
`training/` provides `TrainVerifier`, curve protocols (`train-curve/1`, `rl-curve/4..6`),
FP8 module auditing (`fp8_module_audit.py`), and trusted SFT/RL evaluation drivers.

`resources.py` publishes an immutable per-process bundle containing only the delivery,
inference, text, vision, video, and training helpers needed by published tasks. Input
identities, workload sizes, quality thresholds, and scoring semantics remain frozen.

## Optional network preflight

A multi-node training contract may add a `network_preflight` object to `verifier.scoring`, which
makes `TrainVerifier` run `grading/network_preflight.py` once per experiment profile, after the
training environment starts and before the patched service does. It exists so a misconfigured
interface is attributed to configuration or platform evidence instead of surfacing later as a
collective-communication timeout. No published task declares the block, so the default is no
preflight.

| Key | Default | Meaning |
| --- | --- | --- |
| `candidate_env` | the profile's effective `launch_env` | The environment whose network settings are compared |
| `baseline_env` | `{}` | Settings the candidate must match where both declare one |
| `required` | `[]` | Variables that must be present and non-empty |
| `timeout_sec` | `120` | Budget of the `<profile>-network-preflight` phase |

The whole block is validated while `tests/verifier-config.json` loads, so a defect such as a
misspelled key fails before any environment is built rather than hours into a run. The preflight
itself fails only on proof: a missing required variable, a candidate/baseline mismatch, an
interface that a pod reports as absent, or a declared interface with no pod to probe. A missing
optional variable is valid, and an interface name that is not alphanumeric (plus `-` and `_`) is
rejected before it can reach a remote shell. Each decision is written to
`<trial>/verifier/<profile>-network-preflight.json` as a `network-preflight/1` report, and the same
report is the text of the raised `NetworkPreflightError`.
