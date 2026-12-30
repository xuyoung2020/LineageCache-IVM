# Reproduction guide

Use [the offline check](README.md#verify-the-reported-results-offline) first. The steps below are for reconstructing the input databases and exercising the released implementation. Work in a clean checkout. Do not commit locally acquired datasets, model weights, inference logs, or local credentials.

See [REVISION.md](REVISION.md) for the distinction between the original results and the revised GPU replay. In a new run, inspect the receipts under `batch_audit/` alongside `raw_traces/`. These receipts contain row identifiers. Keep them local unless their redistribution is permitted. The original R6 traces have no receipts. The new archive uses task-local aliases for row IDs.

## 1. Prepare the data

Use Python 3.12 in a virtual environment. Run commands from the root of the checkout. The original datasets and model weights must be obtained from their providers under the applicable terms.

- **FEVER** — [copenlu/fever_gold_evidence](https://huggingface.co/datasets/copenlu/fever_gold_evidence/tree/main), file `valid.jsonl`. The builder checks the exact input file digest, excludes shared text and selects 1,200 SUPPORTS and 1,200 REFUTES claims. See Thorne et al., NAACL 2018.
- **MultiNLI** — [nyu-mll/multi_nli](https://huggingface.co/datasets/nyu-mll/multi_nli), split `validation_matched`. See Williams, Nangia and Bowman, NAACL 2018. The input builder accepts the Hugging Face split exported as JSONL or a Parquet file with integer labels. It also supports JSONL with the original MultiNLI field names, subject to exact pair and text checks.

For example, export the matching MultiNLI split in an environment with the Hugging Face datasets library. This step requires access to the data provider.

```bash
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install numpy datasets
python3 -c "from datasets import load_dataset; load_dataset('nyu-mll/multi_nli', split='validation_matched').to_json('matched.jsonl',force_ascii=False)"
python3 tools/prepare_data.py --multinli matched.jsonl --fever /path/to/valid.jsonl
```

An existing JSONL export requires only the standard library for reconstruction. A Parquet input requires `pyarrow`. The script reads [selection metadata](tools/selection.json) containing the ordered IDs, text digests, source and entity metadata, and operational fields. It obtains labels and text from the supplied split, reconstructs the 2,400-pair source database, then builds FEVER. The MultiNLI adapter selects 1,020 pairs per class with seed 41 for a total of 2,040 pairs. Both databases are stored under `src/lineagecache_ivm/data/`.

The script checks logical row fingerprints for all five tables of each source database. If a pair, row fingerprint or input file digest fails, check the upstream version and split before proceeding. It will not overwrite existing database files. SQLite headers and page layouts can vary across versions.

## 2. Check the implementation locally

With NumPy installed and both inputs in place, run the package audit and included tests.

```bash
python3 -m src.lineagecache_ivm.audit
python3 -m unittest discover -s tests -t . -p 'test_*.py'
python3 -m unittest -v tests.check_freshness
```

The focused tests need NumPy but no external corpus. The two schedule checks need the prepared databases. Run all commands from the repository root.

```bash
python3 -m unittest -v tests.test_batch_ownership
python3 -m tools.check_schedules
python3 -m tools.recheck_sizes evidence/schedule_counts.json visits.json
python3 -c "import json; assert json.load(open('visits.json'))==json.load(open('evidence/recheck_sizes.json'))"
python3 -m tools.test_schedules
```

An optional CPU smoke command exercises the protocol with a simulated backend. It cannot measure GPU performance.

```bash
python3 run_local.py r6-e1 --out runs/smoke-e1
python3 run_local.py r6-high --out runs/smoke-high
python3 run_local.py r6-e2 --out runs/smoke-e2
```

The launcher runs the static audit and tests before starting the experiment. Each command requires a new output directory.

## 3. Local GPU execution

The main measurements used Linux, an NVIDIA RTX 5070 Ti with 16 GB, stock vLLM 0.34.0, Qwen2.5-7B-Instruct-AWQ, and six workers. The main server used automatic prefix caching, 16-token blocks, 0.78 GPU memory utilization, and a maximum sequence length of 8,192 tokens. The recorded KV capacity was 110,592 tokens. Use a compatible NVIDIA driver and a dedicated CUDA environment with vLLM, PyTorch, Transformers and NumPy. Ensure that the `vllm` command is available. Download the required model directories separately. The experiment harness uses local weights.

```bash
export VLLM_MODEL_7B=/absolute/path/to/Qwen2.5-7B-Instruct-AWQ
export BGE_MODEL_PATH=/absolute/path/to/bge-small-en-v1.5
python3 run_local.py r6-e1 --gpu --out runs/concurrent
python3 run_local.py r6-high --gpu --out runs/high
```

These two commands run the Table 5 configurations. The replay used vLLM 0.34.0, PyTorch 2.14.0, Transformers 5.22.2, NumPy 2.3.5 and driver 620.73.04. The seven-method subset deliberately leaves the full Experiment 2 pass flag unset. Check the exit code, preflight, `vllm_stopped`, request errors and output coverage. For all original Experiment 2 workloads with the current parser, run the following additional command.

```bash
python3 run_local.py r6-e2 --gpu --out runs/controlled
```

To create a compact projection in a new file after completing the two GPU replay commands, use `python3 tools/export_recheck.py runs/concurrent runs/high my_recheck.zip`. The export replaces row IDs with aliases scoped to one read, removes salts, and shifts request timestamps. Keep the archived evidence intact. The offline checks in this repository target the supplied measurements.

The BGE model supports embedding-based controls. The protocol uses seed 41 for calibration and 42–44 for evaluation. Run the experiments sequentially on an idle GPU. Each output directory contains metrics, trace files and run diagnostics. Compare per-seed ratios and task coverage with the archived measurements. Wall time and cache behavior depend on the GPU, software stack and scheduling.

The earlier suites can be invoked with the current compatibility drivers. They include resource-pressure probes. Some deliberately test whether two models can fit at once. Use an isolated GPU.

```bash
export VLLM_MODEL_3B=/absolute/path/to/Qwen2.5-3B-Instruct
export HF_PROXY_MODEL=/absolute/path/to/Qwen2.5-0.5B-Instruct
python3 run_local.py legacy-e1 --gpu --out runs/legacy-1
python3 run_local.py legacy-e2 --gpu --out runs/legacy-2
```

## 4. Provenance and verification boundary

The original measurements used two builds identified in [the evidence index](evidence/index.json). The original R6 source hash was verified before export. The distribution removes machine-specific search paths, remote deployment, and cleanup of existing vLLM processes. The launcher starts a local process and checks for a fresh output directory. These packaging changes and input reconstruction change file hashes. The public test for corpus integrity checks the physical hash of each local database against runtime metadata, and independently checks both databases against the original logical rows.

The original 99-check gate included four third-party tests that are excluded from the distribution. The current package runs 106 discoverable tests with prepared data, including 11 response-ownership tests. It also ships [eight independent freshness cases](tests/check_freshness.py), which compare cached execution with a fresh engine at both batch sizes on an in-memory test corpus. The R6 drivers require these checks. No private module is needed.

We reconstructed the inputs using the archived FEVER validation file and a JSONL projection of the selected MultiNLI pairs. Both logical database fingerprints matched. This check did not repeat the upstream downloads. The legacy drivers use current code and cannot reproduce the exact R5 build or its historical repair cutoff. Use the R5 archives to verify those measurements.
