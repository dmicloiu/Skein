# analysis/

Research artefacts behind the Skein thesis and paper. Start with the write-ups; every figure can be redrawn from committed data.

```
analysis/
├── SKEIN.md                       architecture, thesis results, reproducibility
├── SKEIN_RESULTS_OVERVIEW.md      cross-system comparison on SemBench (Skein vs Flock, LOTUS, Palimpzest)
├── SKEIN_PARETO_FRONTIER.html     interactive runtime-quality figure for the overview (open in a browser)
├── PROXY_FILTER.md                embedding-proxy optimisation for image filters
│
├── slurm/*_clariden.sh            1. run an experiment on Clariden (GH200)    -> raw runs (not committed)
├── summarize_*.py                 2. reduce raw runs to summary CSVs           -> figures/data/<experiment>/
├── plot_*.py                      3. draw figures from figures/data/           -> figures/*.pdf, *.png
├── figures/                       paper figures + their input data (figures/data/)
├── thesis_style.py                shared plot style
└── (other *.py)                   one-off diagnostics and helpers, see below
```

`results/` is local scratch output and is gitignored; curated copies go to `figures/data/`.

## Experiments

| experiment | run (`slurm/`) | summarise | plot | figures | data (`figures/data/`) |
|---|---|---|---|---|---|
| vLLM serving study | (sembench repo) | | `plot_vllm_perf_study.py`, `asyncllmclient_vs_vllm.py` | `vllm_*`, `flock_morsel_bottleneck`, `asyncllmclient_vs_vllm_*` | |
| operator vs scalar (morsels/threads) | `sem_filter_ab`, `sem_extract_ab` | `summarize_morsel_ab.py` | `plot_sem_filter_ab.py` | `sem_filter_threads`, `sem_filter_tradeoff` | `sem_filter_ab_*`, `sem_extract_ab_*` |
| prompt + rows-per-request (R) | `sem_filter_rsweep`, `sem_filter_prompt_*`, `sem_filter_reason_len`, `sem_filter_schema_ablation`, `sem_filter_slim_idreason` | `summarize_prompt_sweep.py` | `plot_r_sweep.py` | `r_knob` | `sem_filter_prompt_*`, `sem_filter_reason_len_XML`, `sem_filter_schema_ablation_XML`, `prompt_analysis_XML` |
| tensor-parallel scaling | `tp_scaling` | `summarize_tp.py` | `plot_tp_scaling.py` | `tp_*` | `tp_scaling_*` |
| data-parallel scaling | `dp_scaling`, `dp_scaling_multinode` | `summarize_dp.py` | `plot_dp_scaling.py`, `plot_model_quality.py`, `plot_sema_dp.py` | `dp_*`, `sema_dp_scaleout` | `dp_scaling_*`, `model_frontier_XML` |
| endpoint routing | `router_analysis`, `router_sticky_sweep` | | `plot_router_experiment.py` | `router_*` | `router_analysis`, `sticky_routing_analysis` |
| network | `network_analysis` | | | | `network_analysis` |
| model-family generalisation | (dp / prompt runs with Llama) | | `plot_generalization_family.py` | `gen_family_*` | `*_llama*` |
| cross-system, text (movie filter/extract/join) | (sembench repo) | `summarize_cross_system.py` | `plot_cross_system_frontier.py` | `cross_system_frontier` | `cross_system_sem_*`, `cross_system_sema_*` |
| cross-system, multimodal SemBench | (sembench repo) | | `SKEIN_PARETO_FRONTIER.html` | | `cross_system_multimodal_*` (see `INPUT_PROVENANCE.md` inside) |

`slurm/build_setup_clariden.sh` builds the extension and test binaries on a compute node (`TARGET="<cmake targets>" sbatch slurm/build_setup_clariden.sh`).

## Helpers

| script | purpose |
|---|---|
| `calibrate_proxy_filter.py` | calibrate embedding-proxy thresholds against main-model verdicts |
| `diagnose_rsweep.py`, `diagnose_batch_position.py` | why recall drops as R grows (per-position miss rate) |
| `make_dev_test_split.py` | dev/test split of the movie reviews for the prompt sweep |
| `rescore_extract.py` | re-score sem_extract verdicts with a fixed gold set |

## Assumptions

The slurm scripts expect the Skein checkout at `$HOME/projects/flock`, a SemBench checkout at `$HOME/projects/sembench` (with its `ngc-pytorch-vllm.toml` container), the `infra02` account, and model/prompt storage under `~/.duckdb/`. Adjust these paths before running elsewhere.
