# KERONS — Knowledge Graph Embedding with RDF/OWL Negative Sampling

This repository extends the original PyTorch implementation of
[RotatE: Knowledge Graph Embedding by Relational Rotation in Complex Space](https://openreview.net/forum?id=HkgEQnRqYQ).

The codebase is based on the original
[DeepGraphLearning/KnowledgeGraphEmbedding](https://github.com/DeepGraphLearning/KnowledgeGraphEmbedding)
repository.

The original training pipeline is preserved. The original uniform negative
sampler remains available and is still the default. This fork adds an optional
Apache Jena guided negative sampler that can be selected explicitly at training
time.

The fork adds optional generation of corrupted triples guided by materialized
RDF/OWL constraints, explicit negative-filter policies, seeded experiments,
and diagnostics for ontology alignment and sampling fallback.

## Features

Supported models:

- [x] RotatE
- [x] pRotatE
- [x] TransE
- [x] ComplEx
- [x] DistMult

Evaluation:

- [x] MRR, MR, HITS@1, HITS@3, HITS@10
- [x] AUC-PR for Countries datasets

## Negative sampling:

- Original uniform negative sampling, selected with `--negative_sampling uniform`
- Optional Jena guided negative sampling, selected with `--negative_sampling reasoner`
- RotatE self-adversarial negative weighting, enabled with `-adv`
- Optional logging and comparison of corrupted triples generated during training

Accelerators:

- CUDA with `--cuda`
- Apple Silicon GPU through PyTorch MPS with `--mps`
- CPU by omitting both `--cuda` and `--mps`

## Data Format

Each dataset directory must contain:

```text
- entities.dict: a dictionary map entities to unique ids
- relations.dict: a dictionary map relations to unique ids
- train.txt: the KGE model is trained to fit this data set
- valid.txt: create a blank file if no validation data is available
- test.txt: the KGE model is evaluated on this data set
```

The format follows the original RotatE repository:

```text
id<TAB>entity_name
id<TAB>relation_name
head<TAB>relation<TAB>tail
```

The repository uses these dataset directories:

```text
data/FB15k
data/FB15k-237
data/wn18
data/wn18rr
data/countries_S1
data/countries_S2
data/countries_S3
data/YAGO3-10
```

## Installation

Use Python 3.10 or newer. Jena 5.6.0 requires Java 17 or newer and Maven.
Create an isolated Python environment, then install the Python dependencies:

Install Python dependencies:

```bash
pip install -r requirements.txt
```

On macOS with Homebrew:

```bash
brew install openjdk maven
```

For a GPU-specific PyTorch build, first install `torch` using the selector at
<https://pytorch.org/get-started/locally/>, then install `requirements.txt`.
On Windows, the Python materialization wrapper finds `mvn.cmd`; paths containing
spaces are supported. To reuse cached Maven dependencies without network access,
set `RONS_MAVEN_OFFLINE=1`.

## Negative Sampling Modes

The sampler is selected with `--negative_sampling`.

Use the original RotatE behavior:

```bash
--negative_sampling uniform
```

This is the default, so omitting `--negative_sampling` keeps the original
negative sampling implementation.

Use the Jena guided sampler:

```bash
--negative_sampling reasoner \
--reasoner_cache_path data/wn18/jena_reasoner
```

When `--negative_sampling reasoner` is used, `--reasoner_cache_path` is required.
If the reasoner cache cannot provide enough corrupted candidates for a training
triple, the dataloader falls back to the original uniform sampler for that case.
The first fallback in each batch direction emits a warning. Negative-sample logs
report how often each source appears in the logged sample.

Both samplers now use the same training negative filter, selected independently
of the sampler:

| Option | Triples excluded from training negatives |
| --- | --- |
| `--negative_filter train` (default) | Training only; preserves the original baseline policy |
| `--negative_filter train_valid` | Training and validation; explicitly uses held-out labels |
| `--negative_filter all` | Training, validation and test; explicitly uses test labels |

Filtered evaluation still uses all known triples for both samplers. For a
controlled comparison, keep the training filter identical. Prefer `train` for
experiments without held-out labels in negative construction. Before this update,
the reasoner used all splits while the uniform baseline used training only;
those results are not directly comparable to the new default.

## Ontology and Jena Materialization

The Jena guided sampler uses materialized RDF/OWL information based on:

- `rdfs:domain`
- `rdfs:range`
- `owl:disjointWith`
- `owl:AllDisjointClasses`
- `owl:complementOf`
- `owl:FunctionalProperty`
- `owl:InverseFunctionalProperty`
- `owl:IrreflexiveProperty`
- `rdfs:subClassOf`

The training loop does not run Java. Jena is used before training to create TSV
files, and PyTorch reads those TSV files during training.

Only entities are corrupted. The relation from the positive triple is kept
fixed for both the original sampler and the Jena guided sampler.

During training the sampler tries candidates in this order:

1. logical candidates from RDF/OWL constraints
2. original uniform sampling as fallback

Candidates from either sampler are filtered using `--negative_filter`.
Filtering known positives does not rule out unknown true triples under the
open-world assumption. If a query has no entities left after filtering, training
raises an error instead of entering an endless rejection-sampling loop.

Logical candidates from RDF/OWL constraints are sampled uniformly inside their
candidate set.

By default, functional and inverse-functional properties are exported but do not
generate alternative-entity negatives: OWL does not assume different names denote
different individuals. To use the KGE convention that different dataset IDs denote
distinct individuals, explicitly pass `--reasoner_assume_distinct_entities`.
This is an additional modelling assumption, not an OWL entailment, and is unsuitable
for datasets whose different IDs may represent the same individual. It is saved in
`config.json` and `metrics.json`. Disjointness and irreflexivity candidates do not
require this option. Jena's rule reasoner is not a complete OWL 2 DL reasoner;
explicit extraction of supported axioms is not a claim of complete OWL reasoning.

### Provide or Generate `ontology.ttl`

If you already have a verified ontology, place it in the dataset directory or
pass its path to `--ontology_path`.

### Align Dataset Identifiers with the Ontology

Absolute entity and relation IRIs (for example `http://example.org/worksFor`)
are preserved in Java and in generated ontologies. Plain names are encoded as
`urn:kge:entity:<percent-encoded-name>` or
`urn:kge:relation:<percent-encoded-name>`. Python and Java use the same encoding,
including spaces, `*`, `~`, and UTF-8 characters. Ontology axioms must refer to
these exact resources; an `rdfs:label` alone does not establish equivalence.

For example, a plain dataset relation `worksFor` needs axioms on
`<urn:kge:relation:worksFor>`. A dataset relation
`http://example.org/worksFor` needs axioms on that original IRI.

Materialization reports how many dataset relations have recognized constraints,
rejects a graph that Jena detects as inconsistent, and fails if no dataset relation
matches domain/range or supported property constraints. Partial coverage warns
and may result in uniform fallback. Regenerate existing caches after this update,
especially when the dataset contains absolute IRIs. Python also rejects a cache
with no recognized dataset relations. Jena validation is limited by its supported
inference rules and does not establish full OWL 2 consistency.

For a heuristic ontology generated from the benchmark triples:

```bash
python codes/generate_ontology.py --data_path data/wn18
```

This writes:

```text
data/wn18/ontology.ttl
```

Important: the generated ontology is heuristic. It is useful for experiments,
but it should not be described as a verified domain ontology unless you review
and validate the axioms.

Functional properties are generated only if requested:

```bash
python codes/generate_ontology.py \
  --data_path data/wn18 \
  --infer_functional_properties
```

Inverse functional properties can also be inferred heuristically:

```bash
python codes/generate_ontology.py \
  --data_path data/wn18 \
  --infer_inverse_functional_properties
```

Both inference flags can be combined. Other axioms such as
`owl:IrreflexiveProperty`, `owl:AllDisjointClasses`, `owl:complementOf`, and
`rdfs:subClassOf` should usually come from a reviewed ontology.

### Materialize with Apache Jena

```bash
python codes/materialize_with_jena.py \
  --data_path data/wn18 \
  --ontology_path data/wn18/ontology.ttl \
  --output_path data/wn18/jena_reasoner
```

The output directory contains:

```text
entity_types.tsv
relation_domain.tsv
relation_range.tsv
disjoint_classes.tsv
functional_relations.tsv
inverse_functional_relations.tsv
irreflexive_relations.tsv
```

These files are the reasoner cache passed to training with
`--reasoner_cache_path`.

## Training Examples

### Original RotatE Baseline on WN18

This uses the original uniform negative sampler:

```bash
python -u codes/run.py \
  --do_train --do_valid --do_test \
  --mps \
  --data_path data/wn18 \
  --model RotatE \
  --negative_sampling uniform \
  -b 512 -n 1024 -d 500 -g 12.0 \
  -a 0.5 -adv \
  -lr 0.0001 \
  --max_steps 80000 \
  --test_batch_size 8 \
  -save models/RotatE_wn18_uniform \
  -cpu 0 \
  -de
```

### Jena Guided RotatE on WN18

First create the Jena cache:

```bash
python codes/generate_ontology.py --data_path data/wn18
python codes/materialize_with_jena.py \
  --data_path data/wn18 \
  --ontology_path data/wn18/ontology.ttl \
  --output_path data/wn18/jena_reasoner
```

Then train with the reasoner sampler:

```bash
python -u codes/run.py \
  --do_train --do_valid --do_test \
  --mps \
  --data_path data/wn18 \
  --model RotatE \
  --negative_sampling reasoner \
  --reasoner_cache_path data/wn18/jena_reasoner \
  -b 512 -n 1024 -d 500 -g 12.0 \
  -a 0.5 -adv \
  -lr 0.0001 \
  --max_steps 80000 \
  --test_batch_size 8 \
  -save models/RotatE_wn18_jena \
  -cpu 0 \
  -de
```

### Jena Guided RotatE on Countries S1

```bash
python codes/generate_ontology.py --data_path data/countries_S1
python codes/materialize_with_jena.py \
  --data_path data/countries_S1 \
  --ontology_path data/countries_S1/ontology.ttl \
  --output_path data/countries_S1/jena_reasoner
```

```bash
python -u codes/run.py \
  --do_train --do_valid --do_test \
  --mps \
  --countries \
  --data_path data/countries_S1 \
  --model RotatE \
  --negative_sampling reasoner \
  --reasoner_cache_path data/countries_S1/jena_reasoner \
  -b 512 -n 64 -d 1000 -g 0.1 \
  -a 1.0 -adv \
  -lr 0.000002 \
  --max_steps 40000 \
  --test_batch_size 8 \
  -save models/RotatE_countries_S1_jena \
  -cpu 0 \
  -de
```

For CUDA, replace `--mps` with `--cuda`. For CPU, remove `--mps`.

## Logging and Comparing Corrupted Triples

To inspect the corrupted triples used during training, pass:

```bash
--negative_sample_log_path logs/RotatE_wn18_jena_negatives.tsv \
--negative_sample_log_limit 10000
```

The log contains the positive triple, the corrupted triple, the batch mode, and
the source used to generate the negative sample.
Missing parent directories are created automatically. Logging uses one data-loading
process to avoid concurrent file writes; the configured limit applies separately
to the head and tail datasets for each invocation. Resuming with `--init_checkpoint`
appends to the existing negative log instead of deleting it.

The `source` column can contain:

```text
uniform
reasoner
reasoner_fallback_uniform
```

The logged corrupted relation is always the same relation as the positive
triple. For `head-batch` only the head is replaced; for `tail-batch` only the
tail is replaced.

Summarize one log:

```bash
python codes/negative_sample_log.py summarize \
  --log_path logs/RotatE_wn18_jena_negatives.tsv \
  --limit 50
```

Compare the original sampler against the Jena guided sampler:

```bash
python codes/negative_sample_log.py compare \
  --left_log logs/RotatE_wn18_uniform_negatives.tsv \
  --right_log logs/RotatE_wn18_jena_negatives.tsv \
  --left_name uniform \
  --right_name jena \
  --limit 50
```

## Best Configurations

The original best configurations are still listed in:

```text
best_config.sh
```

At the end of the file there is an additional section for all RotatE datasets.
For each dataset the order is:

1. generate `ontology.ttl`
2. materialize the Jena cache
3. train RotatE with `--negative_sampling reasoner`
4. train the original baseline with `--negative_sampling uniform`
5. compare the logged corrupted triples

The commands in that section are explicit shell commands, so you can copy only
the block for the dataset you want to run.

Example original command style:

```bash
bash run.sh train RotatE wn18 0 0 512 1024 500 12.0 0.5 0.0001 80000 8 -de
```

The original `run.sh` uses CUDA. On macOS, use the direct `codes/run.py`
commands with `--mps`.

## Reproducible Comparisons

`--seed` defaults to 42 and seeds Python, NumPy, PyTorch, and data-loader workers.
Use the same seed, filter, model, and hyperparameters for paired runs. Bitwise
reproducibility across devices or library versions is not guaranteed. Resuming
restores the saved sampling policy unless explicitly overridden, but does not
restore the exact random-generator/iterator state of an interrupted run.

Run a paired multi-seed experiment after materializing the cache:

```bash
python codes/compare_samplers.py \
  --data_path data/wn18 \
  --reasoner_cache_path data/wn18/jena_reasoner \
  --output_path experiments/wn18_comparison \
  --seeds 42 43 44 \
  --negative_filter train \
  --model RotatE --device cpu \
  --max_steps 1000 --hidden_dim 64 --batch_size 128 --negative_sample_size 64
```

For Countries datasets add `--countries`. This is an experiment template, not the
original tuned RotatE configuration. The runner uses identical settings for both
samplers, writes per-run `config.json`, `metrics.json`, and negative logs, and
aggregates results in `results.json` and `summary.json` (mean and sample standard
deviation). It refuses to overwrite existing run directories.

`wall_seconds` includes process startup, training, and evaluation. Source fractions
describe the logged prefix of samples, not a whole-run coverage estimate when
logging is capped. Compare baseline and reasoner MRR/Hits (AUC-PR for Countries),
runtime, and fallback fractions. Ontologies inferred from training observations
are heuristic and should be evaluated separately from reviewed domain ontologies.
No benchmark improvement is claimed solely because the pipeline executes.

## Tests

Run the Python tests:

```bash
python -m unittest discover -s tests -v
```

Run the real Java/Maven integration tests as well:

```bash
RONS_RUN_JENA_TESTS=1 python -m unittest discover -s tests -v
```

In PowerShell, set `$env:RONS_RUN_JENA_TESTS='1'` before the same Python command.
Integration tests compile Java and exercise external IRIs, generated ontology
encoding, mismatched ontologies, inconsistent graphs, and paths containing spaces.
GitHub Actions runs both suites with Python 3.11 and Java 17.

## Implementation Notes

The original sampler is still implemented in `codes/dataloader.py` and selected
with `--negative_sampling uniform`.

The Jena guided sampler is implemented through:

- `codes/reasoner.py`
- `codes/generate_ontology.py`
- `codes/materialize_with_jena.py`
- `jena-materializer/`

The command-line selection is handled in `codes/run.py`.

## Citation

Original source code:
[DeepGraphLearning/KnowledgeGraphEmbedding](https://github.com/DeepGraphLearning/KnowledgeGraphEmbedding).

If you use the original RotatE implementation or models, cite:

```bibtex
@inproceedings{
  sun2018rotate,
  title={RotatE: Knowledge Graph Embedding by Relational Rotation in Complex Space},
  author={Zhiqing Sun and Zhi-Hong Deng and Jian-Yun Nie and Jian Tang},
  booktitle={International Conference on Learning Representations},
  year={2019},
  url={https://openreview.net/forum?id=HkgEQnRqYQ}
}
```

