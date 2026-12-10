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
