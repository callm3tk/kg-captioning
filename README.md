# Knowledge-Graph-to-Caption Generation (`vietnamese-kg-captioning`)

Rule-based image caption generation (**K1**) from normalized Visual Genome Scene Graphs with salience-aware object ranking (`OR5I`), conservative entity deduplication, predicate-salience content selection, 21 morphological templates, deterministic content aggregation, and provenance tracking.

---

## 1. Project Overview

This repository implements the deterministic Knowledge Graph (KG) captioning stage (**K1**) of a structured image-captioning thesis pipeline. Rather than prompting an end-to-end neural captioner directly from raw pixels or unverified visual triples, the pipeline selects, orders, realizes, and aggregates image facts strictly via inspectable rules before any planned downstream language-model refinement or fact verification.

- **Current output language:** English (`K1` captions are English sentences grounded strictly in normalized Visual Genome labels, attributes, and relationships).
- **Caption generation paradigm:** 100% rule-based (`K1` uses zero LLMs and zero reference captions during selection, planning, realization, or aggregation).
- **Evaluation isolation:** MS COCO reference captions are strictly isolated to offline alignment auditing and downstream evaluation scripts; they are never read by object ranking, content selection, rule generation, or content aggregation.

## 2. Research Objectives

1. **Structurally Grounded Content Planning:** Rank scene-graph objects and select core visual events using graph structure, bounded geometric salience, foreground/background semantic priors, and conservative coreferential box clustering without supervised ranking models or manual relevance labels.
2. **Traceable Rule-based Generation (`K1`):** Realize selected facts into coherent, grammatically clean multi-clause or multi-sentence English descriptions while maintaining exact fact-level provenance (`object_id`, `alias_object_ids`, normalized triples, raw Visual Genome `relationship_id`, and `rule_id`).
3. **Controlled Ablation Verification:** Quantify the incremental impact of object ranking (`OR5I`), relationship salience (`E2`), entity deduplication (`E3`), combined planning (`E4`), and standalone morphological fixes (`K1_final`) over an immutable OR5 baseline (`E0_baseline`).

## 3. Research Scope

| Status | Component | Notes |
|---|---|---|
| **Implemented** | Dataset Exploration & VG–COCO Alignment Audit | Streams 108,077 Visual Genome graphs and verifies 50,918 unique VG–COCO image pairs (`254,733` reference captions). |
| **Implemented** | KG Template & Normalization | Normalizes objects, attributes, bounding boxes, and merges exact duplicate triples while preserving `sources[]`. |
| **Implemented** | Object Ranking (`OR0–OR5`, `OR5I`) & Entity Dedup | Supports six baseline ranking variants plus heuristic `OR5I` and conservative coreference clustering. |
| **Implemented** | Content Selection, 21 Templates, Aggregation (`K1_final` & Refined `S5`) | Action-aware salience selection, semantic redundancy & part-whole penalties (`S1–S4`), coordinated `with` aggregation (`S5`), pluralia-tantum & grounded surface lexical fixes. |
| **Implemented** | Interactive Streamlit Research Demo (`Demo.cmd`) | Dual-pane VG bounding box and zoom/pan graph visualizer with `S0`/`S5` preset comparison, backend relationship score breakdowns, in-memory controls, and isolated COCO tab. |
| **Planned Work** | LLM Refinement & Fact Verification | Post-K1 lexical/syntactic smoothing constrained by `fact_provenance`, plus offline MS COCO evaluation. Not yet implemented in this checkpoint. |

## 4. Architecture Diagram

```mermaid
flowchart LR
    VG["Raw Visual Genome<br/>(scene_graphs.json, image_data.json)"] --> NORM["KG Normalization<br/>(normalize_graph.py)"]
    NORM --> RANK["Object Ranking<br/>(OR0-OR5, OR5I)"]
    RANK --> DEDUP["Entity Deduplication<br/>(entity_dedup.py)"]
    DEDUP --> SEL["Content Selection<br/>(content_selection.py)"]
    SEL --> RULES["21 Template Rules<br/>(template_rules.py)"]
    RULES --> FRAG["Fragment Generation<br/>(rule_generator.py)"]
    FRAG --> AGG["Content Aggregation<br/>(content_aggregator.py)"]
    AGG --> K1["Complete K1 Caption<br/>+ Fact Provenance"]
    K1 -. Planned Work .-> LLM["LLM Refinement<br/>& Fact Verification"]
    COCO["MS COCO Captions<br/>(Isolated Evaluation Only)"] -. Offline Eval Only .-> EVAL["Evaluation & Audit<br/>(verify_dataset_alignment.py)"]
    K1 -. Offline Eval Only .-> EVAL
```

## 5. Dataset Description

Local research inputs under `data/raw/` (excluded from Git tracking via `.gitignore`):
- **Visual Genome (`scene_graphs.json`, `image_data.json`, `attributes.json`, `region_descriptions.json`, `region_graphs.json`):** `108,077` scene graphs (`3,802,374` normalized objects, `2,017,965` normalized unique relationships; `3,225` graphs have zero edges).
- **MS COCO 2014 (`data/raw/coco/captions_train2014.json`, `captions_val2014.json`):** Isolated reference annotations paired uniquely with Visual Genome via `audit_vg_coco_ids.py` and `match_vg_coco.py` (`50,918` singleton VG–COCO images, `254,733` reference captions).
- **Development Split (`dev_500`):** Fixed manifest of 500 `val2014` Visual Genome IDs in [dev_vg_ids.json](data/manifests/dev_vg_ids.json), passing only `image_id` integers to the pipeline.
- **Independent Validation Split (`val_500`):** Fixed manifest of 500 singleton VG–COCO `train2014` IDs in [val_vg_ids.json](data/manifests/val_vg_ids.json) (`seed=20261214`), strictly disjoint from `dev_500`, `first_100`, case studies, and the `16,749` untouched `val2014` images reserved for final downstream evaluation.
- **Technical Smoke Split (`first_100`):** First 100 normalized Visual Genome graphs ([data/processed/normalized/first_100](data/processed/normalized/first_100/summary.json)); lacks full unique COCO pairing and is used solely for pipeline verification.

## 6. Knowledge Graph Representation

Every normalized record in `data/processed/normalized/full/graphs.jsonl` conforms to a unified directed graph representation:
- **Objects:** `object_id`, canonical `label`, `names`, `raw_names`, `attributes`, `raw_attributes`, WordNet `synsets`, and `bbox` (`x, y, w, h` in VG pixels or `null`).
- **Relationships:** `subject_id`, normalized `predicate`, `object_id`, and `sources[]` (`relationship_id`, `raw_predicate`, `synsets`). Identical post-normalization triples are merged while concatenating source IDs. Graph edge directions are strictly preserved even when a target entity outranks a subject.

## 7. Object Ranking (`OR0–OR5` & `OR5I`)

Implemented in [scripts/kg_ranking.py](scripts/kg_ranking.py) (`schema_version="ranked-kg/1.0"`):
- **Baselines (`OR0`–`OR5`):** Preserved untouched to reproduce `E0_baseline`. Features include bounding-box `area`, center proximity `center`, and graph connectivity `graph_score = distinct_neighbors / max(1, N - 1)`. Missing bounding boxes trigger weight renormalization or deterministic `fallback` placement sorted by `object_id`.
- **Improved Heuristic Ranking (`OR5I`):**
  $$\text{OR5I}(v) = 0.15 \cdot \text{area\_salience}(v) + 0.15 \cdot \text{center}(v) + 0.40 \cdot \text{relative\_degree}(v) + 0.30 \cdot \text{fg\_prior}(v)$$
  where `area_salience` saturates oversized background containers above `0.45`, `relative_degree` scales degree by the graph maximum $\max_{u \in V} \deg(u)$ so graph signals do not vanish in large graphs, and `fg_prior` applies controlled weights (`1.0` for countable *Things*, `0.45` for surfaces/furniture, `0.15` for *Stuff/Scene* labels) without removing scene elements from landscape images.
- **Methodological note:** `OR5I` is a heuristic scoring method; the weights `(0.15, 0.15, 0.40, 0.30)` are initial design choices derived from structural analysis, not weights proven optimal via global optimization or caption supervision.

## 8. Relationship Importance

Implemented via `selection_mode='salience'` in [scripts/content_selection.py](scripts/content_selection.py):
- Categorizes predicates semantically into `dynamic_action` (`6.0–6.9`, e.g., `eating`, `riding`, `playing`, `hitting`, `holding`), `posture_action` (`4.4`, e.g., `sitting`, `standing`), `apparel_state` (`3.6`, e.g., `wearing`), `specific_spatial` (`3.5`), `general_spatial` (`2.2`), and `possessive` (`1.5`).
- Applies adaptive anchor bonuses and sequential diversity/redundancy controls (`S1–S4` in [scripts/content_selection.py](scripts/content_selection.py)): canonical semantic redundancy penalty separating attributes from core triples, diminishing-returns `part_whole` penalty (`2.2 * k`), predicate-adaptive and saturation-decayed primary bonus, and bounded information gain / entity-type diversity for non-dynamic scenes up to `max_relations=3`.

## 9. Entity Deduplication

Implemented in [scripts/entity_dedup.py](scripts/entity_dedup.py):
- Conservatively clusters overlapping bounding boxes (`IoU >= 0.52`) belonging to compatible semantic groups (e.g., `boy` and `child`, or `water bottle` and `bottledwater`).
- Explicitly blocks merging when: (a) a direct KG relationship connects the two nodes, (b) attributes conflict (e.g., color/gender), (c) singular/plural mismatch indicates distinct groups, or (d) narrow labels have `IoU < 0.72` without shared relations.
- Merges attributes/edges onto a canonical `object_id`, preserves all `alias_object_ids` and `sources[]`, removes self-loops created by merging, and recomputes object ranks deterministically.

## 10. Rule-based Caption Generation

1. **21 Template Rules ([scripts/template_rules.py](scripts/template_rules.py) & [reports/k1/template_library.json](reports/k1/template_library.json)):** Covers prenominal attribute realization (`TR_ATTR_PRENOMINAL`), single-relation patterns (`TR_REL_*`), quote attribution (`TR_REL_SAYS`), two-relation clause combination (`TR_2REL_*`), existential fallbacks (`TR_EXIST_PAIR`, `TR_EXIST_SINGLE`), rare-predicate fallback (`TR_REL_FALLBACK`), and coordination (`TR_AGG_*`).
2. **Fragment Generation ([scripts/rule_generator.py](scripts/rule_generator.py)):** Renders English clauses with deterministic articles (`a/an/the/zero`), subject-verb agreement, pluralia-tantum protection (`shorts`, `pants`, `jeans`, `trousers`, `sunglasses`, `scissors`, etc.) preserving noun-adjuncts (`jean jacket`), and attribute redundancy filtering (`young/little/small` on child nouns, human body-part noise post-dedup) while recording removed tokens in `dropped_attributes`.
3. **Content Aggregation ([scripts/content_aggregator.py](scripts/content_aggregator.py)):** Safely pairs adjacent same-subject predicates (`TR_AGG_SHARED_PRED_COORD`), integrates participial/spatial modifiers (`TR_2REL_*`), applies `object_id`-keyed coreference (`a young boy` → `the boy`), and guarantees full traceability (`applied_rules`, `generated_fragments`, `covered_fact_ids`, `uncovered_fact_ids`, `fact_provenance`).

## 11. Project Structure

```text
vietnamese-kg-captioning/
├── data/
│   ├── images/demo_cache/        # Cached Visual Genome JPEGs for offline Demo inspection
│   ├── manifests/                # SHA-256 dataset manifest & dev_500 VG ID split
│   ├── processed/
│   │   ├── alignment/            # Frozen VG-COCO singleton mapping & matched captions
│   │   ├── evaluation/           # Rebuilt VG-COCO verification outputs
│   │   ├── k1/                   # E0_baseline, E1-E4 ablations, K1_final, first_100_final
│   │   └── normalized/           # Normalized full (108,077) & first_100 KG JSONLs
│   └── raw/                      # Original VG JSONs & MS COCO 2014 annotations (gitignored)
├── docs/                         # Data schema contract (architecture.md), research.md, roadmap.md
├── reports/
│   ├── alignment/                # VG-COCO audit protocol and statistics
│   ├── evaluation/               # Generated evaluation statistics
│   ├── first_100/                # First-100 raw KG predicate/object counts
│   ├── full/                     # Full VG raw KG statistics
│   └── k1/                       # Feature survey, critical audit, ablation E0-E4, final analysis
├── scripts/                      # Active pipeline modules, CLI tools, Streamlit demo & unit tests
├── Demo.cmd                      # Windows launcher for Streamlit Research Demo
├── requirements.txt              # Minimal runtime dependencies
└── .gitignore                    # Excludes datasets, venv, caches, and regenerable large outputs
```

## 12. Installation

Requires **Python 3.11+** (tested on Windows 10/11 with Python 3.11):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## 13. Dataset Preparation

Place the raw Visual Genome files (`image_data.json`, `scene_graphs.json`, `attributes.json`, `region_descriptions.json`, `region_graphs.json`) and MS COCO 2014 files (`captions_train2014.json`, `captions_val2014.json`) under `data/raw/`. Verify input checksums and VG–COCO alignment integrity:

```powershell
.\.venv\Scripts\python.exe -B -X utf8 scripts/prepare_alignment.py --check
.\.venv\Scripts\python.exe -B -X utf8 scripts/verify_dataset_alignment.py
```

To regenerate normalized Visual Genome graphs from `data/raw/scene_graphs.json`:

```powershell
.\.venv\Scripts\python.exe -B -X utf8 scripts/normalize_graph.py --input data/raw/scene_graphs.json --output data/processed/normalized/full
```

## 14. Running the Pipeline

Run the official **K1_final** configuration (`OR5I`, conservative entity deduplication, `salience` content selection, `max_relations=3`, and standalone grammar/redundancy fixes) on `dev_500` or `first_100`:

```powershell
# Official K1_final on dev_500 (500 val2014 VG IDs)
.\.venv\Scripts\python.exe -B -X utf8 scripts/run_k1_pipeline.py --image-ids data/manifests/dev_vg_ids.json --full --output data/processed/k1/K1_final

# Official K1_final on first_100
.\.venv\Scripts\python.exe -B -X utf8 scripts/run_k1_pipeline.py --input data/processed/normalized/first_100/graphs.jsonl --limit 100 --output data/processed/k1/first_100_final

# Evaluate E0-E4 and K1_final ablations (no COCO captions used)
.\.venv\Scripts\python.exe -B -X utf8 scripts/evaluate_k1_ablation.py data/processed/k1/E0_baseline data/processed/k1/E1_ranking data/processed/k1/E2_relationship data/processed/k1/E3_entity_dedup data/processed/k1/E4_combined data/processed/k1/K1_final
```

## 15. Running the Web Demo

Launch the interactive Streamlit Studio ([scripts/demo_app.py](scripts/demo_app.py)) on Windows by double-clicking [Demo.cmd](Demo.cmd) or running:

```powershell
.\Demo.cmd
```

Features: 11 curated Visual Genome presets ([reports/k1/gvhd_demo_examples.json](reports/k1/gvhd_demo_examples.json)) plus lookup across all `108,077` VG IDs; interactive bounding box ↔ Knowledge Graph inspector; live `OR0–OR5`/`OR5I`, dedup, salience, and grammar toggles *in-memory*; 21-rule & fact-provenance tracer; and an isolated MS COCO Evaluation comparison tab.

## 16. Running Tests

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s scripts -p "test*.py" -v
```

Covers **47 automated unit & regression tests** across `test_alignment.py` (9), `test_kg_ranking.py` (8), `test_k1_pipeline.py` (13), `test_k1_improvements.py` (5), `test_demo.py` (5, checking both `S0` and `S5` CLI parity), and `test_selection_refinement.py` (7, covering VG `2410647`, VG `2410985`, contrasting bears, front/rear motorcycle wheels, part-whole suppression, coordinated `with`, and `S0` backward compatibility).

## 17. Experimental Results (`dev_500` Ablation & `first_100_final`)

All figures below are **development-set diagnostic proxies** computed over the 500 `dev_vg_ids.json` images (`497` non-empty graphs + `3` empty graphs):

| Variant | Success (`ok/total`) | Background Primary ↓ | Dynamic Action Selection ↑ | Dynamic Action Realization (4-char heuristic) ↑ | Unsupported / Dir Errors | Dedup Clusters (Unsafe Proxy) | Redundancy / Pluralia Heuristic Err ↓ | Avg Words | Avg Time (`ms/img`) |
|---|---|---|---|---|---|---|---|---|---|
| `E0_baseline` (`OR5`, baseline) | `497/500` (`99.4%`) | `186/497` (`37.42%`) | `158/237` (`66.67%`) | `63.29%` | `0 / 0` | `0 (0)` | `2/497` / `0/497` | `19.07` | `3.292` |
| `E1_ranking` (`OR5I`, baseline) | `497/500` (`99.4%`) | `40/497` (`8.05%`) | `161/237` (`67.93%`) | `64.98%` | `0 / 0` | `0 (0)` | `2/497` / `1/497` | `19.52` | `2.394` |
| `E2_relationship` (`OR5`, salience) | `497/500` (`99.4%`) | `11/497` (`2.21%`) | `237/237` (`100.0%`) | `96.62%` | `0 / 0` | `0 (0)` | `2/497` / `0/497` | `19.37` | `2.394` |
| `E3_entity_dedup` (`OR5`, dedup) | `497/500` (`99.4%`) | `189/497` (`38.03%`) | `166/237` (`70.04%`) | `66.24%` | `0 / 0` | `1,518 (0)` | `2/497` / `0/497` | `19.69` | `8.905` |
| `E4_combined` (`OR5I` + dedup + salience) | `497/500` (`99.4%`) | `4/497` (`0.80%`) | `236/237` (`99.58%`) | `96.20%` | `0 / 0` | `1,518 (0)` | `2/497` / `0/497` | `20.19` | `7.970` |
| **`K1_final`** (`E4` + grammar fix) | **`497/500` (`99.4%`)** | **`4/497` (`0.80%`)** | **`236/237` (`99.58%`)** | **`96.20%`** | **`0 / 0`** | **`1,518 (0)`** | **`0/497` / `0/497`** | **`20.17`** | **`7.445`** |

- **`first_100_final`:** `100/100` ok (`542/542` covered facts = `100%`), `220` dedup clusters (`-272` alias boxes), `21.31` avg words, `6.759 ms/img`.
- **Selected Fact Coverage & Provenance:** `100%` (`2,456/2,456` facts in `K1_final`), `0` unsupported facts, `0` relationship direction errors.
- **Clarification on metrics:** *Dynamic Action Selection* (`236/237`) and *Provenance Coverage* (`100%`) verify structural graph-to-caption faithfulness rather than human-judged caption accuracy or naturalness. In addition, the 4-character prefix realization check (`96.20%`) misses `ride` realized morphologically as `"is riding"` across 8 `dev_500` images, while `2326240` (`wall supporting kitchen`) is the single remaining unselected dynamic-action edge.

See full analyses in [reports/k1/ablation_e0_e4_report.md](reports/k1/ablation_e0_e4_report.md), [reports/k1/semantic_redundancy_audit.md](reports/k1/semantic_redundancy_audit.md), and [reports/k1/content_selection_refinement.md](reports/k1/content_selection_refinement.md).

### Content Selection Refinement Ablation (`S0–S5` on `dev_500` & Independent `val_500`)

Starting from checkpoint `v0.1.0-k1` (`S0` = `K1_final`), cumulative refinements `S1–S5` were evaluated over `dev_500` (`497` valid, `484` edged, `237` dynamic-action) and verified on unseen `val_500` (`498` valid, `482` edged, `233` dynamic-action):

| Config | Semantic Rel Dup (`same_subj`) ↓ | Unnatural `is with` ↓ | Grammar Err ↓ | Primary-Only Rate ↓ | Unique Entity Types ↑ | Dyn Action Selection ↑ | Unsup / Dir |
|---|---|---|---|---|---|---|---|
| `S0` (`dev_500`, `v0.1.0-k1`) | `30/497` (`8`) | `9/497` | `1/497` | `34.9%` (`169/484`) | `4.229` | `236/237` (`99.6%`) | `0 / 0` |
| **`S5` (`dev_500`, Recommended)** | **`12/497` (`1`)** | **`0/497`** | **`0/497`** | **`14.1%` (`68/484`)** | **`4.494`** | **`237/237` (`100%`)** | **`0 / 0`** |
| `val_S0` (`val_500`) | `24/498` (`8`) | `4/498` | `3/498` | `31.3%` (`151/482`) | `4.288` | `233/233` (`100%`) | `0 / 0` |
| **`val_S5` (`val_500`)** | **`10/498` (`1`)** | **`0/498`** | **`2/498`** | **`15.1%` (`73/482`)** | **`4.537`** | **`233/233` (`100%`)** | **`0 / 0`** |

## 18. Current Limitations

1. **Visual Genome Label & Predicate Noise:** Single-adjective nouns (`"black"`, `"purple"`, `"white"`), fused compounds (`"holding consoles"`, `"stop light light"`, `"an owl face"` → `"An an owl face"`), and truncated prepositions (`"top of"` → `"is top of"`) pass into K1 because rules strictly prohibit inventing facts outside the KG.
2. **Repeated Dynamic Instances in Homogeneous Scenes:** Images whose VG graphs exclusively depict identical repeated actions (e.g., VG `2357082`, multiple giraffes eating hay) retain faithful repeated patterns when no secondary scene event is annotated.
3. **Rule Coverage Boundaries:** `3/500` `dev_500` graphs (`2/500` in `val_500`) are empty (`empty_graph`), and a small fraction of rare VG predicates fall back to `TR_REL_FALLBACK`.

## 19. Research Roadmap

1. **Completed:** Object Ranking (`OR5I`) + Entity Deduplication + Content Selection Refinement (`S1–S4`) + Coordinated `with` Aggregation & Surface Lexical Fix (`S5`) verified across `dev_500` and independent `val_500`.
2. **LLM Refinement (Planned):** Smooth rule-generated K1 captions into fluent phrasing without adding entities, attributes, or relationships absent from `selected_facts`.
3. **Fact Verification & Offline MS COCO Evaluation (Planned):** Verify post-LLM outputs against `fact_provenance` and evaluate `K1` vs refined captions over the `50,918` aligned VG–COCO image pairs.

## 20. References

- **Krishna et al. (2017):** *Visual Genome: Connecting Language and Vision Using Crowdsourced Dense Image Annotations*, IJCV (`data/raw/` scene graph dataset source).
- **Berg et al. (2012):** *Understanding and Predicting Importance in Images*, CVPR ([paper](https://acberg.com/papers/cvpr12_importance.pdf)) — basis for geometric area and center priors.
- **Elliott & Keller (2013):** *Image Description using Visual Dependency Representations*, EMNLP ([paper](https://aclanthology.org/D13-1128/)) — separation of content selection over visual dependencies from template realization.
- **Chen et al. (2020):** *Say As You Wish: Fine-grained Control of Image Caption Generation with Abstract Scene Graphs*, CVPR ([paper](https://openaccess.thecvf.com/content_CVPR_2020/papers/Chen_Say_As_You_Wish_Fine-Grained_Control_of_Image_Caption_Generation_CVPR_2020_paper.pdf)) — graph connectivity and role control over scene graphs.
- **Dale & Reiter (1995):** *Computational Interpretations of the Gricean Maxims in the Generation of Referring Expressions*, Cognitive Science 19(2), DOI: [10.1016/0364-0213(95)90018-7](https://doi.org/10.1016/0364-0213(95)90018-7) — information-parsimony basis for semantic redundancy filtering.
- **Carbonell & Goldstein (1998):** *The Use of MMR, Diversity-Based Reranking for Reordering Documents and Producing Summaries*, SIGIR '98, DOI: [10.1145/290941.291025](https://doi.org/10.1145/290941.291025) — marginal relevance principle motivating sequential diversity and novelty scoring.
