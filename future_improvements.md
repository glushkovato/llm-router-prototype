# Future improvements

The MVP works: it beats both no-routing baselines on cost (sending everything to
GPT-4, and picking a model at random), and one parameter, lambda, moves it along
the whole cost/quality curve according to how much a client cares about cost
versus quality. But the evaluation also showed where it stops working, and that
finding sets this roadmap.

## What the evaluation found

The savings come from knowing what type of query it is, plus knowing what each
model costs. They do not come from judging individual queries. Four checks agree
(details in `README.md`), and the most direct one is this: a router that ignores
query text entirely and uses 16 numbers in a lookup table performs the same as
the trained one.

Two things follow. First, the obvious fix does not work: swapping in a bigger,
better encoder changed nothing. Second, the open question is not "can we predict
quality better with more capacity" but "is the signal reachable from the query
text at all, and if not, what should we use instead."

Everything below is ordered around answering that.

## Staffing

The plan assumes 2 ML engineers. The work splits into two tracks that do not
overlap:

- **Track A, representation.** Is there more signal in the query text? Items 1
  to 3.
- **Track B, architecture.** What do we build if there isn't? Items 4 to 6.

Track B matters regardless of how Track A turns out, so running both in parallel
is useful.

---

## Track A: is there more signal in the query?

### 1. Fine-tune the encoder instead of freezing it

The encoder we use was trained to tell whether two sentences mean similar
things. It was never trained to tell whether a query is hard. Two different
frozen encoders hit the identical ceiling, which rules out size as the problem
but not *alignment*. Unfreezing the encoder and training it directly on the
quality-prediction objective is the one representational hypothesis still
untested, and it is the highest-value experiment on this list.

- **Time:** 3 to 5 days including a hyperparameter sweep
- **Compute:** one GPU, a few hours of training on 23K rows, roughly $20 to $50
- **Talent:** engineer A

### 2. Add explicit features next to the embedding

Some things that plausibly predict difficulty are not in a semantic embedding at
all: how long the prompt is, whether it contains code, whether it is
multiple-choice or open-ended, reading level. These are cheap to compute and can
be appended to the vector before the predictor. Much smaller than item 1 and can
run alongside it.

- **Time:** half a day, mostly feature choice
- **Compute:** negligible, runs on a laptop
- **Talent:** engineer A

### 3. Better training labels

RouterBench scores answers mostly as right or wrong. A nearly-correct answer
scores the same as a wildly wrong one, so the target the predictor learns from
is blunt. Graded labels from an LLM judge on a sample of rows would carry more
nuance. This also addresses the thinnest part of the current data: only 427
coding rows, which is why the coding confidence intervals are wide.

- **Time:** 1 week for a judge relabeling pass plus retraining
- **Compute:** a few hundred dollars in judge API calls
- **Talent:** engineer A, plus review time from human annotators to define the
  quality bar

---

## Track B: what to build regardless

### 4. Cascade routing

This is the most important item on the list, and it follows directly from the
finding. Send the query to the cheap model first, score the answer it actually
produced, and escalate to a stronger model only if that score is too low (or if
the uncertainty on that score is high).

The difference is that scoring an answer you can see is a much easier problem
than predicting one you cannot. It is the same reference-free quality estimation
technique, applied where it has more to work with. The trade-off is latency,
since escalated queries get answered twice, so it suits cost-sensitive customers
more than latency-sensitive ones.

- **Time:** 2 to 3 weeks
- **Compute:** moderate. Unlike the current prototype, which uses precomputed
  answers, a cascade has to actually call the models to get an answer to score,
  so this needs a real API budget
- **Talent:** engineer B

### 5. Latency

RouterBench has no latency data, so this prototype could not optimize for it and
nothing was simulated. Two steps to fix it.

Short term, estimate it. Most of the time a model takes is spent producing
tokens, and the dataset does contain every model's full answer, so we can count
how many tokens each answer was. Providers publish rough throughput figures
(tokens per second per model), so answer length divided by throughput gives an
estimate. It is an approximation with stated assumptions, not a measurement.

Longer term, measure it: send a sample of queries to the real endpoints and
record how long they take. Report p50 and p95, meaning the median (half of
queries are faster) and the 95th percentile (only 1 in 20 is slower). Report
both rather than an average, because the slow tail is what users actually
notice.

Once measured, latency becomes a third term in the same decision rule:
`utility = quality - lambda * cost - gamma * latency`, where gamma is a second
customer dial. Worth noting that latency is largely a function of answer length,
and answer length is far more predictable from a query than correctness is, so
the predictor architecture that came out flat here may work considerably better
for latency.

- **Time:** 2 to 3 days for the estimate, 1 week for the live measurement
  (setting up the calls, running the sample, analysing the results)
- **Compute:** $50 to $150 in API calls
- **Talent:** engineer B

### 6. Learning each customer's setting instead of asking for it

Right now lambda is a number someone has to choose, and it is not expressed in
units a customer thinks in. Two improvements. Make it interpretable: let a
customer say "keep me under $X per thousand queries" and solve for the lambda
that hits it. Then learn it: watch signals already in the logs, such as retries,
edits, and manual escalations, and adjust the setting over time. A customer on a
cost-first setting who keeps regenerating cheap answers is telling you their
setting is wrong. New customers can start from the average setting of similar
customers rather than from a default.

- **Time:** 1 week for the interpretable version, 2 to 3 weeks for the learned
  version
- **Compute:** negligible
- **Talent:** engineer B

---

## Keeping it working

Everything above assumes the model profiles stay accurate, and they will not.
Providers update models, and customer traffic drifts. So the profiles need
refreshing on two rhythms: a scheduled job that scores a sample of real traffic,
stratified so that rarer categories still get covered, and a triggered re-run
when either the query mix or a model's measured quality shifts.

To keep the cost of that down, use two tiers of scoring: cheap reference-free
quality estimation on everything, and escalate only the flagged cases to an
expensive judge or a human.

- **Time:** 2 weeks
- **Compute:** ongoing, controlled by the sampling rate
- **Talent:** engineer B, with infrastructure support

---

## Suggested sequencing

**Weeks 1 to 2.** Engineer A runs items 2 then 1, cheapest experiment first,
then the one that answers the central question. Engineer B builds item 4, the
cascade, and does the item 5 latency estimate.

**Weeks 3 to 5.** If item 1 moved the numbers, engineer A continues into item 3
and the router becomes genuinely per-query. If it did not, the cascade becomes
the main architecture and engineer A joins Track B. Engineer B runs live latency
measurement and starts item 6.

**Week 6 onward.** Continuous re-evaluation, which is what keeps any of this
accurate in production.

It does not make sense to build a more complex router on top of the current
predictor until items 1 to 3 move the per-query signal above chance, meaning
better than a coin flip. Extra machinery around a predictor with no per-query
signal would be solving the wrong problem.
