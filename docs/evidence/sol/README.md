# Analytical SOL evidence

This directory holds the numerical inputs and calculation receipts behind the analytical
[SOL references](../../sol.md) of the five Lite tasks. SOL estimates device throughput for a fixed
workload, execution graph, and hardware model; it is not measured service throughput and never
changes a reward. The files contain model geometry, hardware models, anonymous workload aggregates,
and SHA-256 identities — no prompts, no completions, and no private runtime locations.

```bash
python -m schemas.sol_presets --hardware H200 --task infer-llada2p1mini-16b --json
python scripts/analysis/reprice_llada_routing_sol.py --output /tmp/llada-sol.json
python scripts/analysis/reprice_lite_sol.py \
  --aisimulate-source /path/to/aisimulate/python/aisimulate/src \
  --output /tmp/lite-sol.json
```

Neither repricing command launches a GPU job. The LLaDA recost runs with Python and PyYAML alone;
the other four tasks need an external AISimulate build matching the source and native-module hashes
recorded in the receipt.

## Published references and receipts

| File | Role | Read by |
| --- | --- | --- |
| `h20.json` | Per-task H20 SOL throughput, baseline throughput, and ratio, plus the LLaDA workload summary and input hashes | `assets/sol-presets.json` pins its SHA-256 and the `sol_throughput` field; resolved through `schemas/sol_presets.py` |
| `h200.json` | The same per-task fields for one H200 SXM GPU, with per-task status, coverage, limitations, and the digests of both receipts | `assets/sol-presets.json` pins its SHA-256 and the `sol_throughput_estimate` field |
| `baselines.json` | The baseline denominator each published H200 ratio was divided by, with the source runtime file, its SHA-256, and the task hardware | `scripts/analysis/reprice_lite_sol.py`, which also records the file digest in its provenance |
| `four-tasks.json` | Receipt of the four-task recost: AISimulate commit, loaded source and native-module hashes, hardware-model hashes, and per-task results | Produced by `scripts/analysis/reprice_lite_sol.py`; its digest is pinned in `h200.json` |
| `llada.json` | Receipt of the LLaDA routing recost: per-phase costs, H20 reproduction error, independent operator check, and input hashes | Produced by `scripts/analysis/reprice_llada_routing_sol.py`; its digest is pinned in `h200.json` |
| `hardware-source.json` | Provenance of the H200 SXM rates: vendor page URL, page SHA-256, the published sparse figures, and the dense figures derived from them | No tool reads it; it documents where `systems/h200_sxm.yaml` comes from |

## Calculation inputs

A workload aggregate carries the retained request shapes, protocol, output-token total, the H20
reference timing the recost must reproduce, and the limitation statement published with the result.
Each one names the model geometry and the H20 hardware model it was captured against.

| Task | Workload aggregate | Model geometry | H20 hardware model |
| --- | --- | --- | --- |
| `infer-qwen3p8-27b` | `infer-qwen3p8-27b-workload.json.gz` | `models/infer-qwen3p8-27b/config.json` | `systems/h20-qwen.yaml` |
| `infer-museglimmer-30b` | `infer-museglimmer-30b-workload.json.gz` | `models/infer-museglimmer-30b/config.json` | `systems/h20-original.yaml` |
| `infer-qwen3vl-32b` | `infer-qwen3vl-32b-workload.json.gz` | `models/infer-qwen3vl-32b/config.json` | `systems/h20-qwen.yaml` |
| `infer-wan2p2ti2v-5b` | `infer-wan2p2ti2v-5b-workload.json.gz` | `models/infer-wan2p2ti2v-5b/config.json` | `systems/h20-original.yaml` |
| `infer-llada2p1mini-16b` | `llada-routing-workload.json.gz` | `models/infer-llada2p1mini-16b/config.json` | Inline H20 constants in the repricing script |

Every H200 recost reads `systems/h200_sxm.yaml`, which also carries the upstream copyright header of
the hardware model it was derived from. The LLaDA path evaluates explicit per-layer routing formulas
instead of an operator database, so its H20 control uses the bandwidth and tensor-core constants
written in `scripts/analysis/reprice_llada_routing_sol.py`; the shared `systems/` directory is still
passed to AISimulate for the optional independent operator check. That check restates the two H200
rates it holds a retained budget to instead of reading them from the file `calculate()` already
read, so carrying a change of `systems/h200_sxm.yaml` into `check_operators()` is part of the
recost — it is the one arm that runs only when a build is offered, and priced at a rate the recost
no longer uses it would be re-evaluating the machine the file replaced. The pair is held together
in `tests/test_llada_routing_sol.py`, which reads the restated rates back out of the calculator and
asks a stand-in build to answer at the declared ones.

## Contract boundaries

- `assets/sol-presets.json` is the only binding between this evidence and the scorer. It pins the
  file path, SHA-256, and throughput field per hardware, so editing `h20.json` or `h200.json`
  without updating the preset digest fails `tests/test_sol_presets.py`.
- A SOL reference normalizes a reported score for reading. It is never a reward, never a gate, and
  never a claim that a measured deployment reached it.
- The H20 control is reproduced before an H200 number is published: both repricing scripts compare
  the recomputed H20 timing against the value frozen in the workload aggregate and refuse to
  continue on a mismatch.
- Workload aggregates are frozen inputs. A new measurement is a new capture with new digests, not an
  edit of an existing `*-workload.json.gz` file.
- A receipt is also what freezes the calculator that wrote it. `four-tasks.json` records the SHA-256
  of `scripts/analysis/reprice_lite_sol.py` itself beside the build, hardware-model, and baseline
  digests it read, and `h200.json` pins that receipt, so changing the calculator is a recost and a
  republication of both, never an edit on its own. `tests/test_reprice_lite_sol.py` reports that: it
  reads the receipt back against the files of this checkout and each published row against the
  capture it names, and drives the recost itself — over the committed captures, and over a synthetic
  evidence directory with a stand-in build for the command path — so the arithmetic and the refusals
  behind a published row stay checkable without the external AISimulate build.
- The same holds for `llada.json`, which records the SHA-256 of
  `scripts/analysis/reprice_llada_routing_sol.py` beside the workload and hardware-model digests it
  read. That calculator prices every phase outside its retained operator budgets from a formula
  written into it, so `tests/test_llada_routing_sol.py` reads the receipt back against the files of
  this checkout, holds each of those formulas to the model geometry it is written over, and drives
  both the command and the extractor — over stand-in captures on hardware models whose rates are
  powers of two, and over a stand-in audit directory — so a phase cost and the refusals guarding it
  stay checkable term by term.
- Only the five Lite tasks have SOL evidence here. The eight extended H20 tasks have no preset, so
  `scripts/analysis/audit_sol.py` reports their `sol_score` as unavailable; see
  [the audit guide](../../sol-audit.md).
- Published numbers are analytical, reproducible, and free of private detail. Keep storage
  locations, resource identifiers, and dated experiment narratives out of these files; the release
  scan in `scripts/release/export_source.py` rejects them.

See [SOL references](../../sol.md) for the method and limitations, and
[docs/sol-audit.md](../../sol-audit.md) for checking a recorded run against these presets.
