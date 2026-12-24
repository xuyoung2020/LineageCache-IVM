# Reproduction guide

Use [the offline check](README.md#verify-the-reported-results-offline) first. The steps below are for reconstructing the input databases and exercising the released implementation. Work in a clean checkout. Do not commit locally acquired datasets, model weights, inference logs, or local credentials.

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
```

An optional CPU smoke command exercises the protocol with a simulated backend. It cannot measure GPU performance.

```bash
python3 run_local.py r6-e1 --out runs/smoke-e1
```

The launcher runs the static audit and tests before starting the experiment. Each command requires a new output directory.

## 3. Local GPU execution

The main measurements used Linux, an NVIDIA RTX 5070 Ti with 16 GB, stock vLLM 0.34.0, Qwen2.5-7B-Instruct-AWQ, and six workers. The main server used automatic prefix caching, 16-token blocks, 0.78 GPU memory utilization, and a maximum sequence length of 8,192 tokens. The recorded KV capacity was 110,592 tokens. Use a compatible NVIDIA driver and a dedicated CUDA environment with vLLM, PyTorch, Transformers and NumPy. Ensure that the `vllm` command is available. Download the required model directories separately. The experiment harness uses local weights.

```bash
export VLLM_MODEL_7B=/absolute/path/to/Qwen2.5-7B-Instruct-AWQ
export BGE_MODEL_PATH=/absolute/path/to/bge-small-en-v1.5
python3 run_local.py r6-e1 --gpu --out runs/concurrent
python3 run_local.py r6-e2 --gpu --out runs/controlled
```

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

The archived preflight includes four additional third-party freshness tests. Those files are excluded from this release. The other 95 tests passed against the reconstructed inputs. The original 99-test count in the manuscript describes the research build. The public verification command checks the original measurements without using the compatibility drivers.

The data preparation check used the archived FEVER validation file and a JSONL projection of the archived MultiNLI source pairs. Both logical database fingerprints matched. The current external download path was not independently replayed. No new GPU measurements were made while preparing this package. The legacy drivers use current code and cannot reproduce the exact R5 build, including its historical repair cutoff. Use the R5 archives to verify the earlier results.
