# RouterBench — Data

Prototype prep for an LLM model router. Goal of this pass: confirm the data source
loads and document exactly what's in it. **No router built yet.**

Source: [withmartian/routerbench](https://github.com/withmartian/routerbench) ·
data on [HuggingFace: withmartian/routerbench](https://huggingface.co/datasets/withmartian/routerbench)
(last modified 2024-03-27). RouterBench is a set of **precomputed** LLM inference
results (response + cost + a correctness score for every model on every prompt), so
you can evaluate routing policies **without running any inference**.

---

## 1. How to obtain it & how big it is

The dataset is distributed as **pickled pandas DataFrames** (not parquet / not a
`datasets`-loadable format). Three files at the repo root:

| File | Size | Contents |
|---|---|---|
| `routerbench_0shot.pkl` | **99.5 MB** | 0-shot results — **used for this pass** |
| `routerbench_5shot.pkl` | 171 MB | 5-shot results, same schema |
| `routerbench_raw.pkl` | **1.20 GB** | raw per-model outputs (not downloaded) |

Total repo ≈ 1.44 GB. I downloaded only the 0-shot file.

Direct download (no auth needed — public dataset):

```bash
curl -sL -o data/routerbench_0shot.pkl \
  https://huggingface.co/datasets/withmartian/routerbench/resolve/main/routerbench_0shot.pkl
```

### Environment 
See README.md for the setup
command and `requirements.txt` for library versions. Loading snippet:

```python
import pandas as pd
df = pd.read_pickle("data/routerbench_0shot.pkl")   # -> DataFrame, shape (36497, 37)
```

Run the full loader with: `./.venv/bin/python load_routerbench.py`

---

## 2. Columns and structure

- **Type:** `pandas.DataFrame`, **shape `(36497, 37)`**, ~143 MB in memory.
- **4 metadata columns + 11 models × 3 columns each = 37.**

| Column | dtype | Meaning |
|---|---|---|
| `sample_id` | object (str) | e.g. `"grade-school-math.dev.12"`; encodes the benchmark |
| `prompt` | object (str) | the prompt; multi-part/multi-turn items are a **list-style string repr** |
| `eval_name` | object (str) | benchmark category (see §4) |
| `oracle_model_to_route_to` | object (str) | best model to route this row to, or `"no_model_correct"` |
| `<model>` | float64* | **quality**: performance score in `[0, 1]` |
| `<model>\|model_response` | object (str) | the model's generated answer |
| `<model>\|total_cost` | float64 | **cost**: estimated `$` for that response |

*The bare `<model>` score columns report as dtype `object` but every cell is a Python
`float`; wrap in `pd.to_numeric(...)` before aggregating.

### One sample row (row 0)
```
sample_id                : Chinese_character_riddles.dev.0
eval_name                : Chinese_character_riddles
prompt                   : ['猜字谜，根据我给的描述猜出一个字...', '古字刚分开，豆字挤进来，你先别生气，看后笑开怀。']
gpt-4-1106-preview       : 0.0            # quality score (wrong here)
gpt-4-1106-preview|total_cost      : 0.00973     # dollars
gpt-4-1106-preview|model_response  : '这个字谜描述了一个汉字的形成。首先，"古字刚分开"...'
oracle_model_to_route_to : no_model_correct
```

---

## 3. Model pool + cost/quality fields

**11 models.** Two per-model fields: a **quality score** (bare `<model>`
column, `[0,1]`) and a **cost** (`<model>|total_cost`, dollars per query) — plus the raw
`|model_response` text. Overall means across all 36,497 rows:

| Model | Mean quality (acc) | Mean cost ($/query) |
|---|---:|---:|
| gpt-4-1106-preview | **0.781** | $0.003293 |
| zero-one-ai/Yi-34B-Chat | 0.648 | $0.000186 |
| claude-v2 | 0.636 | $0.002419 |
| claude-v1 | 0.630 | $0.002145 |
| gpt-3.5-turbo-1106 | 0.619 | $0.000243 |
| claude-instant-v1 | 0.598 | $0.000233 |
| mistralai/mixtral-8x7b-chat | 0.547 | $0.000135 |
| WizardLM/WizardLM-13B-V1.2 | 0.431 | $0.000073 |
| meta/llama-2-70b-chat | 0.329 | $0.000203 |
| mistralai/mistral-7b-chat | 0.306 | $0.000046 |
| meta/code-llama-instruct-34b-chat | 0.202 | $0.000172 |

Cost is a **per-query total dollar amount** (derived from token counts × provider
pricing), not a rate. It varies row-to-row with prompt/response length — e.g. gpt-4
ranges `$0.00017 → $0.05073` (median `$0.00193`).

**Quality score semantics:** 78.9% of all scores are exactly `0` or `1` (binary
correct/incorrect for multiple-choice & most tasks). The rest are **graded/partial-credit
fractions** (0.25, 0.5, 0.75, …) confined to a few generative/multi-part benchmarks:
`grade-school-math` (GSM8K), `mtbench` / `mtbench-math` / `mtbench-reference`,
`consensus_summary`, `chinese_idioms`.

**`oracle_model_to_route_to`** is a ready-made routing target — the model the ideal
router would pick per row. Distribution is dominated by cheap models (the oracle favors
the cheapest model that still gets it right): mistral-7b (10,065), WizardLM-13B (8,342),
mixtral-8x7b (6,140), Yi-34B (5,309), … and **`no_model_correct` for 1,308 rows (3.6%)**
where no model in the pool answered correctly.

---

## 4. Benchmark categories & row counts

`eval_name` has **86 distinct values**. MMLU is split into its 57 subject sub-tasks;
grouped into families:

| Benchmark family | Rows |
|---|---:|
| MMLU (57 subjects) | 14,042 |
| HellaSwag | 10,042 |
| GSM8K (grade-school-math) | 7,450 |
| ARC-Challenge | 1,470 |
| Winogrande | 1,267 |
| Chinese-language tasks (riddles, poetry, zodiac, …) | 785 |
| MBPP (code) | 427 |
| MT-Bench (+ math/reference) | 80 |
| Other/misc (consensus_summary, bias_detection, abstract2title, accounting_audit, …) | 934 |
| **Total** | **36,497** |

Largest single `eval_name` values: `hellaswag` (10,042), `grade-school-math` (7,450),
`mmlu-professional-law` (1,534), `arc-challenge` (1,470), `winogrande` (1,267).
Smallest are long-tail Chinese/MT-Bench tasks (15–41 rows each) and a 3-row
`test-match` sentinel.

---

## 5. Latency field

**Confirmed: there is no latency field.** The only per-model
numeric signals are `quality` and `|total_cost`. No column matches
`lat*/time/ms/sec/token/speed/duration`. Any latency-aware routing would need latency
modeled or sourced separately — RouterBench only supports **cost↔quality** trade-off
routing out of the box.

---

## Files produced this pass
- `data/routerbench_0shot.pkl` — the dataset (99.5 MB, gitignore-worthy)
- `load_routerbench.py` — loader + model/meta column lists + `quality()`/`cost()` helpers

See README.md for the environment setup actually used for the rest of the project
(`data_prep.py` onward) and the full run sequence.
