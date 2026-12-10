# Skein

**Skein: topology-aware semantic query processing in DuckDB with local LLMs**

`semantic_duck` is the DuckDB community extension implementing Skein (paper forthcoming; link to follow).

Skein runs semantic filters and extractions (`llm_filter`, `llm_complete`) over text and image columns directly in SQL, against local, OpenAI-compatible LLM servers such as vLLM. It executes them as asynchronous physical operators, decoupled from DuckDB's morsel-driven parallel execution. Skein builds on [Flock](https://github.com/dais-polymtl/flock)'s SQL interface and model/prompt management, and was developed as part of an MSc thesis at ETH Zurich.

## What it does

- **Asynchronous execution:** Rewrites supported `WHERE llm_filter(...)` and top-level `SELECT llm_complete(...)` calls as DuckDB physical operators. Batched, non-blocking requests decouple LLM concurrency from DuckDB's morsel and worker counts while preserving Flock's SQL interface and prompts.
- **Per-model calibration:** Configures the in-flight request cap, rows per request, and output-token bound to match the serving model's saturation point.
- **Topology-aware routing:** Distributes requests across co-located endpoints using `single`, `round_robin`, `sticky_by_prefix`, or `least_loaded` routing, supporting replicated deployments.
- **Systematic evaluation:** Measures throughput and quality against Flock and other semantic query engines across model and deployment configurations. In the thesis experiments, Skein reached roughly 8× Flock's throughput with one morsel and roughly 2× with multiple morsels.

## Install

Skein is distributed as the DuckDB community extension `semantic_duck` (DuckDB 2.0; a build for DuckDB 1.5 is also provided):

```sql
INSTALL semantic_duck FROM community;
LOAD semantic_duck;
```

Note: the `skein` community extension is an unrelated project.

Skein registers the same SQL functions and secret types as Flock, so the two extensions cannot be loaded in the same session. Models and prompts are stored in `~/.duckdb/skein_storage/skein.db`.

## Build and explore

```bash
git clone --recurse-submodules git@github.com:dmicloiu/Skein.git
cd Skein
./scripts/build_and_run.sh
```

The build script configures the project and starts DuckDB with the extension loaded. See the [Flock documentation](https://dais-polymtl.github.io/flock/) for model setup and the existing SQL functions. The semantic operators use a co-located OpenAI-compatible endpoint; configure its URL with `SET semantic_endpoints = 'http://localhost:8000/v1';`.

## Image and audio context

`llm_filter` and `llm_complete` accept image columns alongside text columns in both the scalar path and the asynchronous semantic operators. Image values may be local file paths, HTTP(S) URLs, or data URLs. Local images are encoded into the chat request; their MIME type is inferred from the file extension. Null images are skipped without changing the row numbers used to match attachments to the batch.

```sql
SELECT id
FROM products
WHERE llm_filter(
    {'model_name': 'vision_model'},
    {'prompt': 'Does the image match the description?',
     'context_columns': [
         {'data': description, 'name': 'description', 'type': 'text'},
         {'data': image_path, 'name': 'image', 'type': 'image'}
     ]});
```

For audio, set `type` to `audio` and provide a registered `transcription_model`. Skein transcribes non-null files and inserts the resulting text into the same row positions before prompting. The model and transcription provider must be configured separately.

## Research and tests

The [Skein research overview](analysis/SKEIN.md) describes the architecture, thesis results, and reproducibility steps. Experiment scripts, figures, and data are under [`analysis/`](analysis/). The full raw runs and original analysis notes are preserved at the `thesis-submitted` tag.

Cross-system comparison on SemBench (Skein vs Flock, LOTUS and Palimpzest, gemma-4-26B-A4B-it):
- [Results overview](analysis/SKEIN_RESULTS_OVERVIEW.md): setup, per-query tables per scenario, LLM work and caveats.
- [Runtime-quality Pareto frontier](analysis/SKEIN_PARETO_FRONTIER.html): interactive figure per scenario and query; download the file and open it in a browser (GitHub/GitLab only show its source).

SQL tests are under [`test/sql/`](test/sql/) and run on every platform in CI. The C++ operator and runtime tests (Linux only) are under [`test/`](test/); once built, run them with `ctest --test-dir build/debug/extension/skein`.

Skein retains Flock's [license](LICENSE).
