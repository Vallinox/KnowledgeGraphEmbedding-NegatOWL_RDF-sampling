# Validation of the Jena sampler corrections

Validated locally on 2026-11-18 with Python 3.14.5, PyTorch 2.12.0+cu126
(CPU execution), NumPy 2.4.6, scikit-learn 1.9.0, Maven 3.9.16 and Oracle
Java 26.0.1. Java source is compiled with `release=17`. CI is configured
separately for Python 3.11 and Java 17; local success is not a claim that
the remote workflow has already run.

## Checks

- Python unit tests, including seeded CPU training, an empty validation split,
  checkpoint resume, negative filtering, and functional-property opt-in.
- Real Maven/Java integration with external ontology IRIs and generated URNs.
- UTF-8 names, `*`, `~`, and filesystem paths containing spaces.
- Rejection of unmatched ontologies, empty caches, and inconsistencies detected
  by Jena's rule reasoner.
- End-to-end external ontology -> materialization -> reasoner training ->
  evaluation, checkpoint and negative-sample log output.
- `python -m compileall -q codes tests` and dependency consistency check.

## Experiment-runner smoke check

Executed uniform and reasoner runs with paired seeds 42 and 43, the `train`
negative filter, RotatE with hidden dimension 4, batch size 2, two negatives
per query, and two training updates. The synthetic fixture contains four
entities, one relation, two training triples, one validation triple and one
test triple. Its ontology declares disjoint domain and range classes.

All four runs completed and produced per-run metrics plus aggregate JSON.
Each run logged eight negative triples. Uniform runs reported source `uniform`
for all eight; reasoner runs reported source `reasoner` for all eight.

These are functional checks, not evidence of improved benchmark accuracy.
Full benchmark runs, multiple seeds, ontology quality checks and runtime
comparisons remain necessary before making performance claims. GPU/MPS and
full-scale benchmark execution were not validated in this local check.
