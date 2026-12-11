# Harbor Hub release: RSIBench-Infra (Lite)

This directory records which tasks the public Harbor Hub dataset
(`rsibench-infra/rsibench-infra-lite`) publishes and how that dataset is assembled. It holds no
task definitions and no evaluation data: the packages are generated from the task contracts under
`tasks/` and from evaluation inputs staged at release time against their frozen SHA-256 manifests.

## Published selection

| Harbor package | Source contract |
| --- | --- |
| `rsibench-infra/lite-infer-qwen3p8-27b` | `tasks/infer-qwen3p8-27b/task.yaml` |
| `rsibench-infra/lite-infer-museglimmer-30b` | `tasks/infer-museglimmer-30b/task.yaml` |
| `rsibench-infra/lite-infer-qwen3vl-32b` | `tasks/infer-qwen3vl-32b/task.yaml` |
| `rsibench-infra/lite-infer-llada2p1mini-16b` | `tasks/infer-llada2p1mini-16b/task.yaml` |
| `rsibench-infra/lite-infer-wan2p2ti2v-5b` | `tasks/infer-wan2p2ti2v-5b/task.yaml` |

The same five tasks are selected from source by `configs/harbor-modal.yaml`, and their evaluation
protocol files are frozen byte-for-byte in `assets/lite-protocol-sha256.json`. Workloads, reference
baselines, and SOL references are documented once in the
[task overview](../../README.md#tasks-and-reference-results); this guide intentionally restates no
numbers.

## Building the dataset

```bash
python scripts/release/build_harbor_dataset.py \
  --data-root /path/to/frozen-data \
  --output /path/to/rsibench-infra-lite
```

The data root holds one directory per task whose layout matches that task's data manifest, so
`<data-root>/<task-id>/<path from the manifest>` must exist for every manifest entry. Each file is
checked for size and SHA-256 before it is copied, and the build stops on the first mismatch rather
than publishing a package whose own verifier would reject its data.

Useful flags: `--org` and `--dataset` rename the published dataset, `--prefix` renames the task
packages, `--version` sets the dataset version, and `--prebuilt-images-json` layers the thin task
contexts onto the published GHCR base images instead of rebuilding them (see
[Running the benchmark](../../docs/running.md#prebuilt-ghcr-base-images) for the manifest shape).
Every prebuilt entry must name a published task and carry a plain registry reference; a typo, an
absent reference, or a reference the `FROM` directive could not take verbatim stops the build
instead of quietly falling back to a source build.

The dataset name (`--org` with `--dataset`), every package name (`--org` with `--prefix`), and the
version are resolved before the output directory is created. A name Harbor could not publish - one
that is not `org/name` of alphanumeric characters, hyphens, underscores, and dots, such as a prefix
carrying `/` or `..` - therefore costs no staged package: a package name is also the directory the
package is written to, so the build never creates one outside `--output`.

The output directory contains `dataset.toml`, a generated `README.md`, and one self-contained
directory per package with `task.toml`, `instruction.md`, `environment/`, `steps/`, `solution/`,
and the verifier `tests/` tree. Building twice from the same checkout and the same staged data
yields the same content digest per package, which is what `dataset.toml` pins. Rebuilding into an
output directory that already holds a package replaces that package whole, so a file left by an
earlier build never reaches the published digest.

## Derived, never hand-written

| Published field | Source |
| --- | --- |
| Agent statement | `schemas/templates/instruction.md.tmpl` rendered from `task.yaml`, plus the Harbor Hub execution notes |
| Verifier contract | the compiled scoring contract, with the H200 baseline substituted and the `task.yaml` denominator retained as `performance_baseline_reference` |
| Baseline denominator | the H200 runtime recorded in the task directory (`platforms.modal.baseline`) |
| SOL reference | `assets/sol-presets.json` for the task and H200 |
| Model and data manifests | the manifests pinned by `platforms.modal`, rejected on digest drift |
| Evaluator and payloads | the repository sources under `verify/`, copied verbatim |

Because the dataset README table is rendered from the packages that were just built, recalibrating
a baseline or refreshing a SOL preset only requires rebuilding the dataset.

## Differences from a source Modal run

- The packages are published on a single NVIDIA H200 per environment and carry the matching H200
  baseline, while the task contracts declare `NVIDIA_H20` resources for source runs.
- A Modal source run mounts the model and data volumes read-only into the agent sandbox. The Harbor
  Hub agent container instead receives no evaluation data; the agent fetches and verifies weights
  on demand with `rsibench-prepare-model`, and the evaluation inputs live only in the isolated
  verifier environment. The generated instruction states this explicitly.
- Only single-GPU single-node tasks can be published this way. The packager refuses a multi-GPU,
  multi-node, or multi-model task; those are released as standalone bundles instead (see
  [Run on your own GPUs](../../docs/standalone.md)).

## Contract boundaries

- No evaluation data, model weights, or generated package is committed to this repository.
- The packager never edits `task.yaml`, a compiled task artifact, or a frozen manifest; it only
  reads them and fails when a digest no longer matches.
- Model precision, full workloads, correctness thresholds, and the contamination canary are carried
  through unchanged from the task contract and the instruction template.
- Publishing requires Harbor Hub credentials; building and auditing a dataset directory does not.

`tests/test_harbor_dataset.py` checks the published selection, the derived table, the generated
package layout, and the mount agreement with the standalone bundle offline.
