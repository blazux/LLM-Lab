# Prepare a small English/French Qwen4 preview model

This example prepares a randomly initialized text backbone based on
Qwen3.8-Flash-Next. It has 16 decoder layers, alternating three Gated DeltaNet
layers with one QSA layer, four gated residual streams, n-gram embeddings and
16 routed experts per layer. Two experts are selected per token, alongside a
shared expert.

With a shared vocabulary of 8,192 tokens, the graph contains **204,629,744 total
parameters**. This count includes every expert and both vocabulary matrices;
it is not the number of parameters active for each token. The model dimension
is 704, the attention uses 24 query heads and two KV heads, and the default
context is 512 tokens. This is an experimental model trained from scratch,
not a compressed official Qwen checkpoint or an instruction-tuned assistant.

Use Python 3.11+ with the project's pinned dependencies, including
Transformers 5.20.1. See [installation](installation.md). Preparation does not
require a GPU, download a model or start training.

## Select the training and validation documents

Create two local JSONL files: one for training and one for validation. Each
line contains a complete document in a string named `text`:

```json
{"text":"The child found a small wooden box under the tree."}
{"text":"L'enfant trouva une petite boîte en bois sous l'arbre."}
```

Combine the selected English and French training documents in the training
file. Combine their held-out documents in the validation file. Keep the
validation documents out of training before fitting the tokenizer. Shuffle
the training documents so one language does not occupy a contiguous half of
the stream, or interleave them. Document proportions and token proportions can differ; record
both when assessing the mixture.

Choose corpora with a suitable license, provenance and separate held-out
documents. Short stories can test basic language learning; broader text is
needed to assess other domains. A short pilot does not establish bilingual
competence or general-purpose quality.

For a bounded web-text example, the corpus helper streams pinned revisions of
FineWeb-Edu for English and FineWeb2's French subset:

```bash
python examples/prepare_bilingual_web.py \
  --output-dir my-corpus \
  --train-documents 5000 \
  --validation-documents 128
```

This command requires Internet access. By default it selects the first eligible
complete documents between 200 and 12,000 characters, removes normalized exact
duplicates across every split, and alternates English/French
documents in the merged files. English validation uses a disjoint prefix of
the selected training stream; French validation uses the native test split.
`corpus.json` records source revisions, selection rules and file hashes. The
document counts are per language. These stream prefixes are reproducible, not
random or representative samples of either language. Read the dataset cards and their database
license terms before redistributing the selected content or trained model.

## Prepare the experiment

From the repository root, with the input files already present:

```bash
python examples/qwen4_small_pretraining.py \
  --train my-corpus/train.jsonl \
  --validation my-corpus/validation.jsonl \
  --output-dir outputs/qwen4-en-fr-prepared \
  --steps 200 \
  --sequence-length 512 \
  --batch-size 1 \
  --accumulation 1
```

The output directory must be new. The helper copies and deduplicates complete
documents, excluding training duplicates from validation. It fits one byte-level
BPE tokenizer on the prepared training documents only, checks that it reaches
8,192 entries, and writes the actual EOS ID into the n-gram layer. A corpus too
small to fill the vocabulary is rejected instead of silently changing the
model size.

The helper counts parameters using virtual `meta` tensors. It does not allocate
the 204M model on a CPU or GPU. The resulting files are:

```text
qwen4-en-fr-prepared/
  preparation.json       preparation status, counts and file hashes
  data/                  copied train/validation JSONL
  tokenizer/             shared tokenizer fitted on training only
  model_config.json      complete executable architecture
  training_config.json   local data paths and planned optimizer settings
  training_request.json  request body for the registered training API
  recipe.toml            standalone CLI recipe using the prepared tokenizer
```

The default pilot plans 200 optimizer updates and 102,200 training tokens.
These are budgets, not measurements. One optimizer update includes one
batch of 511 next-token targets. Adjust the step count after
measuring the actual throughput and memory use. `--train-documents` and
`--validation-documents` can bound preparation to a selected number of distinct
documents.

To preserve named held-out subsets for later evaluation, add:

```bash
  --validation-en my-corpus/validation-en.jsonl \
  --validation-fr my-corpus/validation-fr.jsonl
```

Every subset document must belong to the prepared merged validation file.
The files are saved under `evaluation/en.jsonl` and `evaluation/fr.jsonl` with
counts and hashes. Their labels come from the supplied files; the helper does
not detect their language or evaluate the model.

## Start a recorded run

Use one of the following execution paths. Each starts training only when
explicitly requested.

### Registered training API

The API server must be able to read the prepared files at their saved absolute
paths. With LLM-Lab running locally on port 8000:

```bash
curl --fail-with-body \
  -H 'Content-Type: application/json' \
  --data-binary @outputs/qwen4-en-fr-prepared/training_request.json \
  http://127.0.0.1:8000/api/training/start
```

The response contains a `run_id`. The normal training registry stores this run's
configuration, status, metric events and checkpoints. It appears in the recorded
run selectors and its checkpoints become available in Model Tools. No project
is created by the helper. To associate the run with an existing project,
add that project's `project_id` to the request before submitting it.

The API currently does not apply the generated recipe's experiment seed.
Do not treat an API run as an exact seeded replay of a CLI run.

### Standalone recipe CLI

For the recipe runner's seeded before/after evaluation and automatic verified
export, start a new run directory:

```bash
python src/cli.py validate outputs/qwen4-en-fr-prepared/recipe.toml --check-data
python src/cli.py run outputs/qwen4-en-fr-prepared/recipe.toml \
  --output-dir outputs/qwen4-en-fr-run
```

This run copies the prepared data and local tokenizer into its own snapshot.
It does not fit the tokenizer again. The default recipe explicitly requests
CUDA; it refuses silent CPU fallback. The checked-in
[recipe](../recipes/qwen4-small-model.toml) also works directly after replacing
its corpus paths, and fits its tokenizer on training when the run starts.

The CLI writes validation cross-entropy, perplexity, token counts, timing,
before/after continuations and checkpoint files. It keeps training objectives
containing auxiliary MoE/QSA losses distinct from language cross-entropy.
See [recipe commands](experiments.md) for stop, resume, extension and export.
Create a **Pretrain** project and use **Run → Import an existing pretraining
run** to select the CLI output folder. The import restores the saved model,
tokenizer, data and training settings in the project, then selects its checkpoint
and final evaluation. It does not start training. Earlier CLI curves are not
reconstructed in the UI. New runs use a fresh output folder; use **Resume saved
checkpoint into a new run folder** to continue from the imported weights.

## Evaluate and export

Evaluate English and French held-out documents separately as well as together.
Use the same checkpoint and evaluation settings, report the token coverage, and
compare real continuations in both languages. A lower mixed validation loss can
hide deterioration in one language. Do not use training continuations or
training loss alone to judge generalization.

The 25M-parameter limit applies to the workshop's quick forward/backward probe;
it does not cap registered pretraining. All weights, including inactive routed
experts, normally reside on the selected device. Reference kernels and the
QSA indexer objective can be expensive, especially with longer sequences.

The exported assembly preserves the graph and uses the pinned Transformers
runtime. Loading it requires `trust_remote_code=True`. Generation currently
recomputes the prefix rather than using an optimized hybrid inference cache.
Choose the exported weight license before sharing it; `other` is a placeholder.
