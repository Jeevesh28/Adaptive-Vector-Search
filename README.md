# Budget Beam — Adaptive Vector Search

How much work should a vector search spend on one query? Suppose the ten closest results have stayed the same through three rounds of graph exploration. If the remaining candidates are far away, another round is unlikely to help. If several are just outside the top ten, a little more work could change the answer.

**Budget Beam** makes that decision while the search is running. A small gradient-boosted model estimates how much recall further exploration could recover. The engine continues when the expected gain justifies the extra distance calculations.

On million-vector benchmarks, adaptive search ran **1.12× to 1.57× faster** than the fastest plain search at matched mean recall@10 of 95% or 97%. The largest gain came from NSG on MS MARCO at 97% recall.

**Stack:** C++17 · Python · pybind11 · scikit-learn · FAISS · hnswlib · FastAPI · React · TypeScript

---

## Contents

1. [Quick start](#quick-start)
2. [Architecture](#architecture)
3. [How a query runs](#how-a-query-runs)
4. [Key engineering decisions](#key-engineering-decisions)
5. [Benchmarks](#benchmarks)
6. [Running experiments](#running-experiments)
7. [Interactive demo](#interactive-demo)
8. [Tests and verification](#tests-and-verification)
9. [Repository layout](#repository-layout)

---

## Quick start

Run from the repository root on macOS or Linux with Python 3.10+, a C++17 compiler, CMake 3.18+ and Git. The build uses the interpreter in `.venv` and downloads pybind11 and hnswlib on the first run.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e . -r requirements.txt
make build
make smoke
```

The smoke run generates 30,000 synthetic vectors, trains the model and measures search work, query time and performance under load. It needs no external dataset.

The [smoke configuration](configs/smoke.yaml) uses 48-dimensional vectors, 4,000 training queries and 2,000 evaluation queries split between calibration and reporting. Look for three sets of measurements in the terminal and the corresponding files under `results/smoke/`.

| Stage | What to check |
|---|---|
| `offline` | How many distances did each method compute to reach its recall target? |
| `timed` | Did the reduction in search work pay for the model calls? |
| `loaded` | How did response time change as the request rate increased? |

---

## Architecture

![Offline training supplies a gain model and threshold to a resumable C++ search loop](assets/architecture.svg)

**Offline.** Python runs training queries against the graph and records how the result set changes as the search expands. Exact neighbors provide the labels for measuring recall. The pipeline fits a gain model, estimates the extra work needed at each checkpoint and calibrates a threshold for the chosen recall target.

**At query time.** The C++ engine needs the index, the query vector and the learned policy. It makes each decision from the current search state without looking up exact neighbors. Python calls the engine through [pybind11](cpp/bindings/) for experiments and for the live dashboard.

## How a query runs

For a request with `k = 10`, the engine returns ten neighbors. The candidate list size `L` controls how many promising nodes the traversal keeps while looking for them. The default [checkpoint schedule](python/budget_beam/config.py) starts at 16 and grows through 19 sizes up to 1,024.

1. **Search the graph.** The engine scores new neighbors, updates the top ten and retains candidates for later exploration.
2. **Measure progress.** At a checkpoint, [the feature extractor](cpp/src/features.cpp) reads 21 values from the search state.
3. **Estimate the remaining opportunity.** The model predicts the recall gain from exploring 1, 2, 4 or 8 checkpoints further. Each prediction is divided by the estimated extra work for that horizon.
4. **Stop or resume.** If any ratio reaches the shared threshold λ, the default policy advances one checkpoint and evaluates again. Otherwise it returns the current top ten. Reaching the search limit also ends the query.

| Signal | Examples from the implementation | What it tells the model |
|---|---|---|
| Work so far | `stage`, `log_ndist`, `log_nexp` | How much of the graph the query has explored |
| Distance spread | `d1`, `dk`, `dk_minus_d1` | How far the last result is from the nearest one |
| Result stability | `overlap_prev`, `stable`, `since_change` | Whether recent exploration still changes the answer |
| Nearby alternatives | `frontier_close`, `stage_inserts` | Whether promising candidates remain near the cutoff |

### A checkpoint example

Suppose λ is **0.0001 recall per extra distance calculation**. These illustrative predictions come from one query at the same checkpoint.

| Look ahead | Predicted recall gain | Extra distances | Gain per distance |
|---|---:|---:|---:|
| 1 checkpoint | 0.002 | 50 | 0.00004 |
| 2 checkpoints | 0.018 | 120 | **0.00015** |
| 4 checkpoints | 0.024 | 300 | 0.00008 |
| 8 checkpoints | 0.028 | 700 | 0.00004 |

The next checkpoint alone looks unpromising. The two-checkpoint estimate clears λ, so the engine continues. It can revise that decision as soon as it sees the next set of features.

---

## Key engineering decisions

**Resume the same search.** [The search engine](cpp/src/searcher.cpp) keeps the frontier, visited nodes and candidates between checkpoints. When the list grows, the engine can reconsider candidates it set aside without computing their distances again.

**Share one threshold across queries.** [The stopping policy](cpp/src/policy.cpp) gives each additional distance calculation the same price under the default configuration. Lowering λ encourages deeper searches. Raising it makes the engine more selective about continuing. The serving experiments can also raise λ as the request queue grows, trading recall for less work under load.

**Keep prediction cheap.** The benchmark model fits 30 trees into about 25 KB. [The training code](python/budget_beam/model/train.py) exports the trees for native inference, avoiding a Python callback at every checkpoint.

**Calibrate separately.** The main experiments use 20,000 training queries, 2,500 [calibration queries](python/budget_beam/calibrate.py) and 2,500 reporting queries. The target applies to mean recall across queries. Individual queries can fall below it.

The calibration procedure first selects the cheapest setting that reaches the target on one subset. It measures any shortfall on the other subset and adds that margin when selecting the final setting on the full calibration set. The reporting queries stay separate throughout.

---

## Benchmarks

**Recall@10** is the fraction of the exact ten nearest neighbors present in the returned ten. Recovering nine gives a query recall of 0.9. The benchmark averages this fraction across reporting queries.

The [equal-recall evaluation](python/budget_beam/experiments/pareto.py) measures each method at several settings and reads its time from the resulting curve at the target recall. Speedup is the fastest plain search time divided by adaptive search time, including model inference. The published runs used an Apple M1 Pro with 16 GB of memory.

| Dataset | Graph | 95% recall | 97% recall |
|---|---|---:|---:|
| MS MARCO 1M | HNSW | 1.33× | 1.53× |
| MS MARCO 1M | NSG | 1.41× | **1.57×** |
| MS MARCO 1M | Vamana | 1.18× | 1.49× |
| GIST1M | HNSW | 1.12× | 1.17× |

At 97% recall on NSG, 1.57× speedup corresponds to about 36% less search time per query. The 95% interval for that speedup was 1.40× to 1.72×.

### Serving performance

| Workload | Fixed search | Adaptive search | Capacity change |
|---|---:|---:|---:|
| MS MARCO 1M · HNSW | 14,176 queries/s | 22,510 queries/s | +59% |
| GIST1M · HNSW | 1,816 queries/s | 2,100 queries/s | +16% |

**Throughput and latency moved in different directions.** The capacity tests used a 97% recall target. On MS MARCO at half the fixed search capacity, p99 latency increased from 0.69 ms to about 1.05 ms.

**The baseline matters.** A predictor that chooses the search budget once per query was often competitive when tuned separately for each recall target.

**Where the numbers come from.** The [record restoration script](scripts/restore_records.sh) pins the original benchmark revision. After running `make records`, inspect `results/msmarco1m_nsg/pareto/0.97_budget_beam.json` for the NSG result and `results/msmarco1m/realload/run.json` for serving measurements.

---

## Running experiments

Choose the synthetic smoke run for a quick installation check. For a full experiment, create a separate data directory for vectors, graphs, traces and trained models. Experiment measurements go under `results/<experiment>/` in the checkout.

### Prepare MS MARCO

Embedding one million passages takes substantial time and disk space. Use `--device cpu`, `--device mps` on Apple Silicon or `--device cuda` on a compatible GPU.

```bash
export BUDGET_BEAM_DATA="$HOME/budget-beam-data"
mkdir -p "$BUDGET_BEAM_DATA"
python -m pip install sentence-transformers datasets
python scripts/embed_msmarco.py --passages 1000000 --device cpu
python -m budget_beam.cli configs/msmarco1m.yaml --steps offline
```

### Compare graph indexes

The following commands reuse the same passage embeddings. Each graph has its own configuration and cache. For a fresh benchmark, use a checkout separate from the dashboard's restored records because experiment runs can write to the same paths.

```bash
python -m budget_beam.cli configs/msmarco1m.yaml --steps timed pareto loaded
python -m budget_beam.cli configs/msmarco1m_nsg.yaml --steps offline timed pareto
python -m budget_beam.cli configs/msmarco1m_vamana.yaml --steps offline timed pareto
```

| Question | Configuration or setting |
|---|---|
| How does the number of returned neighbors affect search time? | [Top 1](configs/msmarco1m_k1.yaml) and [top 100](configs/msmarco1m_k100.yaml) reuse the HNSW graph. |
| What changes with larger embeddings? | [BGE-base](configs/msmarco1m_bgebase.yaml) uses a separate 768-dimensional bundle. |
| What happens when graph reads go to disk? | [SSD search](configs/msmarco1m_vamana_ssd.yaml) needs the Vamana cache and a node file prepared by `python -m budget_beam.ssd_nodes configs/msmarco1m_vamana_ssd.yaml`. |
| How does the policy behave under load? | The [HNSW configuration](configs/msmarco1m.yaml) sets seven workers, six load levels and three seeds. |

---

## Interactive demo

The [FastAPI server](app/server/) serves a [React dashboard](app/web/src/) with four views. **Overview** compares graphs, **Results** explores recall and cost, **Live Search** follows one query through the graph, and **Load Test** shows latency and capacity as traffic changes.

The dashboard combines recorded results with live queries. It needs the experiment caches, an export and a frontend build. With Node.js and npm installed, run the following in the same environment.

```bash
make records
python -m pip install -r app/requirements.txt
python -m demo.export --exp msmarco1m
(cd app/web && npm ci && npm run build)
python -m app.server --load msmarco1m
```

Open [localhost:8770](http://127.0.0.1:8770). The results page reads saved measurements. Live search runs the query against the local index.

The export command reads the caches created by the MS MARCO `offline` step. It writes `$BUDGET_BEAM_DATA/demo/msmarco1m.json`. If the server reports missing exports, check that the preparation, export and server terminals all use the same data directory. The `--no-live` option disables live search but still requires an export.

---

## Tests and verification

```bash
make test
# After restoring records and installing the app dependencies
python -m pip install -r demo/requirements.txt
make test-app
```

[Search tests](tests/test_search.py) compare resumed and fresh searches, check deterministic ties and verify results against hnswlib. [Policy tests](tests/test_policies.py) cover stopping decisions. Tests for the original external baselines require the separate [baseline build](scripts/build_baselines.sh).

To isolate a search issue, run the smallest relevant suite first.

```bash
python -m pytest tests/test_search.py tests/test_policies.py -q
python -m pytest tests/test_pareto.py tests/test_intervals.py -q
```

| If you see | Check |
|---|---|
| Missing `_core` module | Run `make build` from the project root using the same `.venv` as the CLI. |
| Missing graph or trace files | Run the matching `offline` configuration and verify `BUDGET_BEAM_DATA`. |
| Missing dashboard build | Run `npm ci && npm run build` inside `app/web`. |
| Empty recorded comparisons | Run `make records` and regenerate the demo export. Existing records are preserved. |

---

## Repository layout

| Path | Purpose |
|---|---|
| [cpp/](cpp/) | Graph traversal, inference, SSD reads, serving and Python bindings |
| [python/budget_beam/](python/budget_beam/) | Data preparation, training, calibration and evaluation |
| [configs/](configs/) | Dataset, graph and benchmark settings |
| [baselines/](baselines/) | External research implementations and drivers |
| [scripts/](scripts/) | Dataset preparation and experiment utilities |
| [app/](app/) and [demo/](demo/) | Dashboard, live search, exports and replays |
| [tests/](tests/) | Search, model and experiment checks |
