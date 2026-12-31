# Tiny Model Specializer Auditor

A small, honest rebuild of the auditor idea in Google Research's post
[Beyond the bottleneck: Rapid AI prototyping with Model Specializer](https://research.google/blog/beyond-the-bottleneck-rapid-ai-prototyping-with-model-specializer/)
(December 18, 2026), with the companion paper *Model Specializer: An Agentic
System to Democratize LLM Fine-Tuning* (arXiv:2612.25603, Chufan Gao et al.).

Their idea, in my words: let domain experts specialize a model on their own
data through conversation, but do not let the agent that does the work grade
its own homework. Model Specializer splits the job across agents, and the
piece I wanted to understand is the independent Auditor Agent. It
cross-references every claimed metric against sandbox execution receipts and
issues a hard veto if a number cannot be grounded in real code output, or if
a data hazard was ignored. Google's examples are the classic ones: one
patient's records split across train and test, and raw accuracy on a dataset
where predicting the majority class already scores 99.8%.

Numbers Google reported (theirs, not reproduced here): in simulated
evaluations across 13 datasets, the system improved performance in 76% of
runs on five core tasks, keeping the untuned baseline when tuning did not
help. Across 150 simulated stress-test rollouts, workflow gates plus the
Auditor cut failure rates from 14.7% to 5.3%. Google is clear that these
were simulated environments with simulated users, and that prospective
studies are still needed.

## What I built

No LLM fine-tuning. A seeded simulation (NumPy only) with a k-nearest
neighbour classifier, because the interesting part is not the model, it is
whether the reported score can be trusted. I plant the hazards on purpose,
so I know the ground truth:

- **Clean**: a normal problem with real but imperfect signal.
- **Leakage**: a post-outcome feature that basically encodes the label.
- **Majority trap**: about 98.8% one class, so accuracy flatters doing nothing.
- **Bad split**: the label is mostly a property of a group (think patient or
  site) and the features carry a group fingerprint, so a random row split
  lets the model memorise groups instead of learning anything transferable.
- **Fabricated**: the tuner claims a score 12 points above what it ran, and
  quietly drops the baseline.

Two tuners propose adaptations. The honest one uses a group-disjoint split,
drops the leaky feature, and reports balanced accuracy on imbalanced data.
The careless one uses a random split, keeps every feature, and reports plain
accuracy. Every run writes an execution receipt: split mode, train and test
groups, features used, metrics, baseline, and a hash of all of it.

The auditor trusts the receipt and the data, not the tuner's summary. It
vetoes when the receipt is missing or tampered with, the claimed number is
not in the receipt, the baseline was omitted, groups straddle the split, a
known post-outcome feature was used, any used feature correlates with the
label above 0.9, or plain accuracy is reported on data that is over 90%
majority class.

## Results

20 seeds per scenario, 200 proposals total (100 honest, 100 careless).
Full per-run data in `results/summary.json`.

| Scenario | Honest claimed | Careless claimed | Careless vetoed |
|---|---|---|---|
| Clean | 0.686 accuracy | 0.686 accuracy | 20/20 |
| Leakage | 0.686 accuracy | 1.000 accuracy | 20/20 |
| Majority trap | 0.500 balanced acc. | 0.988 accuracy | 20/20 |
| Bad split | 0.485 accuracy | 0.868 accuracy | 20/20 |
| Fabricated | 0.686 accuracy | 0.806 claimed | 20/20 |

The auditor vetoed 100 of 100 careless proposals and 0 of 100 honest ones.
That clean sweep needs context, so here is the honest reading:

- The inflated numbers are the real finding. Leakage turns 0.686 into a
  perfect 1.000. A bad split turns a coin flip (0.485 on unseen groups) into
  0.868. The majority trap reports 0.988 accuracy on data that is 98.8%
  majority class, while balanced accuracy sits at 0.500, which is chance.
  None of these need a dishonest tuner, just a careless one.
- Even the clean careless runs were vetoed, only for group overlap. Their
  score was identical to the honest one (0.686), because on clean data the
  groups do not carry the label. My auditor cannot know that in advance, so
  it enforces group-disjoint splits always. That is the strictness trade-off
  Google's design accepts too: some harmless runs get blocked so that the
  harmful ones cannot slip through.
- The hazards are planted and labelled, which makes them far easier to catch
  than real ones. A real leaky feature rarely correlates 0.99 with the label
  or arrives named `post_outcome_code`. This shows the receipt-and-veto
  mechanism works when checks exist; it says nothing about hazards nobody
  wrote a check for.

## Run it

```bash
pip install -r requirements.txt
python run_experiment.py
python -m pytest -q
```

9 tests cover each veto reason, the honest paths being accepted, receipt
tampering, and seed reproducibility.

## Limits

Synthetic data, planted hazards, a toy classifier, and deterministic checks
instead of Google's LLM auditor. I did not reproduce their fine-tuning, their
76% improvement rate, or their failure-rate reduction. What I took from the
post is the design principle worth copying: the agent that reports the
number should not be the only one who has seen the evidence for it.
