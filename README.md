# LLM Router: a cost/quality routing prototype

**The problem.** Not every query needs the most expensive model. Many get the
same answer from a model that costs 20x less. Sending everything to a frontier
model is simple, but wasteful.

**What this does.** Looks at a query *before* answering it, predicts how well
each candidate model would do, and picks the cheapest one likely to be good
enough.

## Results

Tested on 4,678 queries the router had never seen. Quality is the benchmark's
own score, 0 to 1, higher is better. Cost is the real dollar cost of answering
all 4,678 queries.

| Strategy | Mean quality | Total cost |
|---|---:|---:|
| Send everything to the cheapest model | 0.319 | $0.23 |
| Send everything to GPT-4 | 0.766 | $17.71 |
| Pick a model at random | 0.573 | $4.93 |
| **This router** | **0.621** | **$0.82** |
| Perfect routing (see below) | 0.845 | $3.70 |

**Compared to sending everything to GPT-4:** the router answers 4,678 queries
for $0.82 instead of $17.71, which is 4.6% of the cost, and reaches 0.621
quality instead of 0.766, which is 81% of the quality. So most of the quality
for a twentieth of the price.

**Compared to picking at random:** random spending is $4.93. If we let the
router spend that same $4.93, it reaches 0.687 quality instead of random's
0.573. Same money, noticeably better answers. This comparison matters because
it shows the router is actually choosing well, not just choosing cheaply.

### Perfect routing

The benchmark already contains every model's score on every query. So we can
look backwards and ask: for each query, what is the cheapest model that got it
right? That is the "perfect routing" row. It is impossible in practice, because
it uses the answer to choose the model, but it shows the ceiling.

Perfect routing would beat sending everything to GPT-4 on quality (0.845 vs
0.766) while spending 5x less ($3.70 vs $17.71). That gap is a property of the
data, not of this router, and it is the reason routing is worth building at all.

### What a row of data looks like

Each row is one query, with a score and a cost for every model:

| query | GPT-4 score | GPT-4 cost | Yi-34B score | Yi-34B cost |
|---|---:|---:|---:|---:|
| "What is the capital of Australia?" | 1.0 | $0.0021 | 1.0 | $0.0002 |

Here both models got it right and Yi-34B cost a tenth as much, so a good router
should send this query to Yi-34B. The router's job is to spot that in advance,
from the query text alone.

### Reading the plot

![cost vs quality](cost_quality_curve.png)

Left is cheaper, up is better quality. The single points are the fixed
strategies: always cheapest (bottom left), always GPT-4 (right), random
(middle), perfect routing (the star).

The router is a line rather than a point because it has an adjustable setting
called lambda, which is how much we penalise cost when choosing. At lambda = 0
cost is ignored and the router always takes the model it thinks will answer
best. As lambda rises, cost matters more, and the router shifts traffic to
cheaper models. Each dot on the line is one lambda value. A customer who wants
quality sits at the right end, a customer who wants savings sits at the left
end, and it is the same system either way, just set differently.

## Main takeaways

1. **Routing works.** Compared to always using GPT-4, it costs 4.6% as much for
   81% of the quality. Compared to random model choice, it delivers better
   answers for the same money.

2. **One setting controls the trade-off.** Lambda moves the router smoothly from
   cheapest to best across the whole range, so one system serves customers with
   different priorities.

3. **The gains come from knowing the type of query, not the individual query.**
   The router only ever sees the query text, never a category label. But when I
   replaced it with a router that uses nothing except the average performance of
   each model per category, that simpler version did just as well. So whatever
   the predictor learned adds up to category-level knowledge, and no more.

   Four checks agree on this:
   - how well the predicted quality matches the true quality (correlation of
     0.20 to 0.38: real, but weak)
   - whether it can tell when the cheap model would have been good enough
     (no better than a coin flip)
   - whether the category-average router does worse (it does not)
   - whether a bigger, better encoder helps (it changes nothing)

4. **That finding sets the roadmap.** It rules out the obvious fix of using a
   bigger encoder, and points instead at fine-tuning, better training signal,
   and a cascade design. See `future_improvements.md`.

## Data

[RouterBench](https://github.com/withmartian/routerbench), a public benchmark of
**precomputed** LLM inference results: 36,497 queries, 11 models, and for every
query-model pair a quality score and a dollar cost. Full schema in
`data_info.md`.

Using precomputed data means there is a trade-off: RouterBench has no latency
field, so this prototype optimizes cost and quality only. Latency is addressed
in the roadmap.

### Which models, and why

4 of the 11, chosen to span the cost/quality range rather than to be the best 4:

| Model | Role | Mean quality | Mean cost/query |
|---|---|---:|---:|
| mistral-7b-chat | weak and cheap | 0.306 | $0.000046 |
| mixtral-8x7b-chat | mid-tier | 0.547 | $0.000135 |
| Yi-34B-Chat | cheap but strong | 0.648 | $0.000186 |
| gpt-4-1106-preview | frontier anchor | 0.781 | $0.003293 |

A router only has something to do when the pool is diverse, so the pool spans
roughly 70x in cost and 0.31 to 0.78 in quality. Yi-34B is the standout member:
83% of GPT-4's quality at 6% of the price, which is exactly the kind of model a
router should be prioritizing when choosing where to send a query.

### Which queries, and why

You mentioned coding, policy triage, and information lookup. I curated
RouterBench's 86 benchmarks down to four categories matching that:

| Category | Source | Rows |
|---|---|---:|
| coding | MBPP | 427 |
| policy_triage | 6 law/policy MMLU subjects | 3,003 |
| information_lookup | remaining MMLU + ARC-Challenge | 12,509 |
| math_reasoning | GSM8K (secondary, kept as contrast) | 7,450 |

Dropped: HellaSwag, Winogrande, Chinese-language tasks, MT-Bench. They map to
none of the stated use cases and would have swamped the per-category results.
Note that coding is only 427 rows, so confidence intervals on that category are
wide throughout.

## How it works

Three steps:

1. **Embed:** a small frozen sentence encoder (MiniLM) turns the query into a
   vector. One forward pass, computed once and cached.
2. **Predict:** a trained linear layer maps that vector to 4 numbers, the
   predicted quality of each candidate model on this query (a continuous score
   between 0 and 1 per model, read as "how likely is this model to answer this
   well"). This is reference-free quality estimation, predicting how good an
   answer would be without producing it.
3. **Decide:** for each model compute `utility = predicted_quality - lambda *
   normalized_cost` and take the highest. Lambda is the customer-facing dial:
   0 means quality at any price, high values mean always take the cheapest.

Cost is normalized per query across the 4 models, not globally, because raw cost
varies about 1000x with prompt length and a global normalization would let a few
long queries dominate.

## Evaluation

I evaluated at two levels: is the quality predictor any good, and does the
router beat the baselines. Most of the value is in the first question, because
it explains the second.

The router beats the baselines (table above). But four diagnostics agree that
the per-query signal is weak. Per-query signal means information the router
picks up from *this particular query* that it could not have got from knowing
only what type of query it is.

| Check | Result |
|---|---|
| Predictor correlation with true quality | 0.20 to 0.38 Pearson. Real but modest |
| Can it tell when the cheap model is good enough? | AUC 0.50, chance level |
| Does a router with no per-query signal do worse? | No. Category averages alone match it |
| Does a bigger encoder help? | No. mpnet (2x the size) changed nothing |

**On AUC.** For every query I asked a yes/no question: would the cheapest model
have answered this as well as the best model did? Then I checked whether the
predictor's scores rank the yes-queries above the no-queries. AUC is the
probability that a randomly picked yes-query scores higher than a randomly
picked no-query. 1.0 means perfect ranking, 0.5 means the ordering is no better
than shuffling. This is the sharpest test available, because "is cheap good
enough" is exactly the question the router has to answer to save money.

**On category-level knowledge.** This was a two-router experiment. Both use the
exact same decision rule, the same cost handling, and the same lambda. The only
thing that differs is where the predicted quality numbers come from.

*Router 1, the learned one.* Sees only raw query text, never a category label.
Embeds the query, and a trained linear layer maps that vector to 4 predicted
quality scores, one per candidate model.

*Router 2, the comparison.* Ignores query text entirely. Nothing is trained, no
embeddings, no neural network. On the training split only, group rows by
category and compute each model's average true quality per category. That gives
a 4x4 lookup table:

| | mistral | mixtral | Yi-34B | GPT-4 |
|---|---:|---:|---:|---:|
| coding | 0.32 | 0.54 | 0.38 | 0.69 |
| information_lookup | 0.28 | 0.69 | 0.71 | 0.85 |
| math_reasoning | 0.41 | 0.52 | 0.55 | 0.66 |
| policy_triage | 0.19 | 0.50 | 0.53 | 0.73 |

That table is the whole model: 16 numbers. At test time, look up the query's
category, read off that row, and feed those 4 numbers into the same
`utility = quality - lambda * normalized_cost` rule.

*Result.* Router 2 matched Router 1: 0.6255 quality at $0.90 versus 0.6212 at
$0.82, and the two curves sit on top of each other across the whole lambda
sweep. So the savings come from category-level knowledge plus cost-awareness,
not from per-query difficulty prediction.

One caveat in the comparison's favour: Router 2 is handed the true category
label at test time, while Router 1 only ever sees raw text and has to work it
out. So Router 1 is doing the harder job and still does not pull ahead. Either
it is recovering category from the text well enough that the label adds nothing,
or the category label is carrying all the available signal. Both readings point
the same way for what to build next.

All numbers are in `results_summary.md`.

## Files

| File | Role |
|---|---|
| `data_prep.py` | Curate categories and models, stratified train/test split |
| `embed.py` | Cache frozen MiniLM embeddings |
| `predictor.py` | Train the quality predictor, print diagnostics |
| `router.py` | The decision rule |
| `eval.py` | All strategies on the test set: baselines, perfect routing, the category-average comparison router, and a run at every lambda value to trace the curve |
| `plot.py` | The cost/quality curve |
| `demo.py` | CLI: query in, chosen model and reason out |
| `results_summary.md` | Every number |
| `future_improvements.md` | Roadmap with time/compute/talent estimates |
| `data_info.md` | RouterBench schema reference |

## Setup and run

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

mkdir -p data
curl -sL -o data/routerbench_0shot.pkl \
  https://huggingface.co/datasets/withmartian/routerbench/resolve/main/routerbench_0shot.pkl
```

Encoder download: see the commands in `data_info.md`.

```bash
.venv/bin/python data_prep.py    # -> data/curated.pkl
.venv/bin/python embed.py        # -> data/embeddings.npy (~2.5 min)
.venv/bin/python predictor.py    # train + diagnostics
.venv/bin/python eval.py         # -> data/eval_results.json
.venv/bin/python plot.py         # -> cost_quality_curve.png
```

Demo:

```bash
.venv/bin/python demo.py "Write a Python function that merges two sorted lists"
.venv/bin/python demo.py "What is the capital of Australia?" 0.1   # quality-first
.venv/bin/python demo.py "What is the capital of Australia?" 5.0   # cost-first
```

Seeds are fixed at 42 throughout, so reruns reproduce identical numbers.
