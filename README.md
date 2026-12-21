# KG Captioning

K1 generates English captions from Visual Genome scene graphs. Each caption retains its selected facts, object IDs, rule matches and provenance. The current research configuration is **S5**. The project does not yet generate Vietnamese text.

## Research architecture

1. Normalize objects, attributes and directed relations. Rank objects with OR0–OR5 or OR5I.
2. Merge conservative entity matches and select a primary object, attributes and up to three relations.
3. Realize facts with templates, aggregate fragments and record covered and uncovered fact IDs.
4. Evaluate the outputs offline. COCO reference text stays outside generation.

S0 reproduces K1_final. S1 penalizes semantic repetition, S2 limits repeated part–whole facts, S3 adapts the primary-object bonus, S4 rewards information gain and diversity, and S5 adjusts coordination and lexical forms. See the [architecture](docs/architecture.md) and [research design](docs/research.md).

## Project structure

| Path | Role |
| --- | --- |
| `data/raw`, `data/processed`, `data/manifests` | Local inputs, derived data and versioned split definitions |
| `src/kg_captioning` | Graph processing, selection, generation and pipeline orchestration |
| `scripts` | Data preparation and K1 entry points |
| `experiments` | Dataset studies, ranking, ablations and diagnostics |
| `demo`, `tests` | Streamlit interface, unit and regression tests |
| `docs`, `reports` | Research protocol, metrics, case studies and figures |

## Installation

Run from the repository root in PowerShell with Python 3.11. Use an editable installation so modules can locate local data. Dependencies live in [pyproject.toml](pyproject.toml). The requirements file delegates to it.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

## Dataset and preparation

Supply the files described in the [dataset manifest](data/manifests/dataset_manifest.json). Place Visual Genome `scene_graphs.json`, `image_data.json` and `region_descriptions.json` in `data/raw/`. Place COCO 2014 `captions_train2014.json` and `captions_val2014.json` in `data/raw/coco/`. Region descriptions support case studies. The original local VG release is unverified, so compare hashes before substituting another release.

```powershell
python scripts/prepare_data.py
python -m experiments.dataset.verify_dataset_alignment
```

Preparation builds missing normalized graphs, audits IDs, rebuilds the singleton join, fills missing COCO references and caches the 11 demo graphs. Existing frozen references and their historical COCO Entities annotations are preserved. The current code reconstructs COCO text and IDs only. See the [alignment protocol](reports/alignment/protocol.md). The verified join contains 50,918 images and 254,733 references.

## Running K1

```powershell
python scripts/run_k1.py --preset-config S5 --full --image-ids data/manifests/dev_vg_ids.json --output runs/dev_S5
python scripts/run_k1.py --preset-config S5 --full --image-ids data/manifests/val_vg_ids.json --output runs/val_S5
```

Use a fresh output path for each run. Each directory contains ranked_graphs.jsonl, selected_facts.jsonl, k1_captions.jsonl, summary.json and template_library.json. To sample the first 100 graphs, replace both `--full` and the manifest argument with `--limit 100`. Passing S5 explicitly matters because the default switches correspond to S0.

## Running experiments

### Dataset and object ranking

```powershell
python -m experiments.dataset.inspect_dataset
python -m experiments.dataset.analyze_scene_graphs --limit 100 --output runs/survey
python -m experiments.ranking.survey_kg
python -m experiments.ranking.survey_ranking --output runs/ranking_survey.json
python -m kg_captioning.graph.kg_ranking --method OR5I --limit 100 --output runs/OR5I
```

The KG survey refreshes `reports/k1/survey.json`. The ranking CLI accepts OR0, OR1, OR2, OR3, OR4, OR5 and OR5I. The optional VG region_graphs.json file is used by the input inspector.

### Ablations and independent validation

```powershell
python -m experiments.ablation.run
$k = "data/processed/k1"
python -m experiments.ablation.evaluate_k1_ablation "$k/E0_baseline" "$k/E1_ranking" "$k/E2_relationship" "$k/E3_entity_dedup" "$k/E4_combined" "$k/K1_final"
python -m experiments.ablation.evaluate_selection_ablation --output runs/reports
python -m experiments.diagnostics.audit_semantic_redundancy --output runs/reports
```

The runner skips existing complete directories. It builds E0–E4, K1_final, S0–S5 and the aggregation-only control on dev, and S0 and S5 on validation. The selection evaluator compares these runs. For an isolated rerun, pass `--output runs/reproduction` to the runner, set `$k` to that directory, add `--base-graphs "$k/E0_baseline/ranked_graphs.jsonl"` to the E evaluator and `--runs $k` to both other evaluators.

**Historical E0** uses literal predicate filtering and merges adjacent fragments in their original order. Use the E0 preset for reproduction. Ordinary OR5 baseline flags keep the later rules and differ on 13 images. The preset reproduced all 500 dev outcomes, including three empty graphs. See the [caption comparison and controlled experiments](reports/k1/e0_reproducibility.md). The runner skips existing directories, so choose a fresh path when repeating the experiment.

```powershell
python scripts/run_k1.py --preset-config E0 --full --image-ids data/manifests/dev_vg_ids.json --output runs/e0_reproduction
```

## Web demo and tests

After preparation and the default ablation run, double-click `Demo.cmd` on Windows or launch Streamlit below. The demo can fetch images when the local cache is empty. Run tests in a separate activated shell.

```powershell
python -m streamlit run demo/app.py
python -m unittest discover -s tests -p "test*.py"
```

## Current experimental results

| Split | Valid captions | Dynamic action selected | Semantic repetition |
| --- | ---: | ---: | ---: |
| dev_500 · S0 | 497/500 | 236/237 | 30/497 |
| dev_500 · S5 | 497/500 | 237/237 | 12/497 |
| val_500 · S0 | 498/500 | 233/233 | 24/498 |
| val_500 · S5 | 498/500 | 233/233 | 10/498 |

The [development](data/manifests/dev_vg_ids.json) and [validation](data/manifests/val_vg_ids.json) IDs are disjoint. Validation uses train2014 images and development uses val2014 images. See [selection metrics](reports/k1/selection_ablation_metrics.json), [regression cases](reports/k1/selection_regression_cases.json) and the [semantic audit](reports/k1/semantic_redundancy_audit.md).

## Limitations and roadmap

Five graphs are empty. Dynamic action selection measures graph coverage. Human judgments of fluency and factual correctness remain open. Rare predicates, repeated descriptions and lexical errors remain visible in the [error analysis](reports/k1/final_error_analysis.md).

Planned work includes Qwen-based refinement, fact verification and downstream evaluation. See the [roadmap](docs/roadmap.md).
