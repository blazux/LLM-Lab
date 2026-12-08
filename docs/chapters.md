# Build a network, then learn how it works

Open **Curriculum** and choose a chapter. The 44 chapters progress from a first
multilayer perceptron (MLP) to modern text-model mechanisms and a personal project.
Prerequisites suggest an order without restricting access. The workshop is
available in French and English; the examples below use English interface labels.

## Follow one guided experiment

Each chapter has the same learning sequence:

1. **Introduction:** the problem, central concept and an explanatory diagram.
2. **Guided experiment:** the starting model or data, the procedure and the
   observation to examine.
3. **Workshop steps:** prepare the model and data, run the experiment and read
   the results beside their explanations. Tokenization, runtime measurements and
   export have their own steps instead of an unnecessary training phase.
4. **Conclusion:** the main idea and a link to the next chapter.
5. **Optional exploration:** concrete changes, each paired with a question to
   investigate. Reuse the guided settings and change the indicated factor.

Diagrams explain the mechanism; they are not measured outputs. Saved training
captures, predictions and runtime reports contain the actual computed values.
A component is opened in detail when introduced and can be summarized when
reused. Expanding or collapsing a block changes its display, not its computation.

Projects retain their graphs and settings. Opening a chapter does not start a
calculation. Reuse a previous construction where the chapter requests one;
changing an editable setting does not silently train the model or repair its graph.

## First MLP and learning: chapters 1–4

These chapters use **classic MNIST**, with handwritten digit labels from 0 to 9.
Each image is 28 × 28 pixels, so the input contains 784 values. Unit scaling
divides raw pixels by 255. Of the 60,000 official training images, 54,000 are used
to learn and 6,000 to follow progress in validation; the 10,000 official test
images remain separate.

Training and image preparation run on the server. Image previews load requested
examples rather than sending the full dataset to the browser. The official
archives are cached locally after the first download. See
[data preparation](datasets.md#curriculum-classic-mnist) and the
[image source notice](../gui/frontend/public/images/education/NOTICE.md).

| Chapter | Guided experiment and main observation |
| --- | --- |
| 1 — First MLP | Assemble the digit recognizer, train it, then draw digits and inspect its output probabilities, inputs, weights and contributions. |
| 2 — How weights learn | Reuse the network, train with SGD and follow loss, gradients and recorded weight updates. There is no drawing exercise in this chapter. |
| 3 — Build a dataset | Add labeled drawings, inspect counts and examine which digits the model confuses. |
| 4 — Generalization | Compare a baseline, dropout only and image variations only on MNIST, then reuse the same saved drawings with all three models. Distinguish overfitting from differences in handwriting style. Capacity and weight decay are optional variations. |

### Build and test the first recognizer

The guided chapter 1 construction is:

```text
Input 784 → Linear 256 → ReLU → Linear 128 → ReLU
          → Linear 64 → ReLU → Linear 10
```

Each layer's input size must match the preceding output. The ten final scores
are passed directly to cross-entropy, the loss comparing them with the expected
digits. Do not add softmax before that loss. Softmax converts the output scores
to the probabilities shown when testing.

Use the displayed starting settings: Adam, learning rate `0.001`, batch size
`64`, `3` epochs and random seed `42`, with weight decay `0`. Choose CPU or a
compatible CUDA GPU explicitly. Small shifts, rotations and resizing are active
for training images; validation, test and prediction do not receive those random
variations.

A drawn digit is sent as drawn, without automatic cropping or centering, and
receives the saved model's normalization. Draw, predict, inspect the ten
probabilities and clear the drawing to try another digit. Editing a drawing
invalidates its previous prediction. A high probability can accompany a wrong
answer. Click a neuron to inspect its input values, weights and contributions.

The optional chapter 1 variations change width, depth or activation. Keep
adjacent layer sizes consistent and train again after changing the construction.

### Follow the update in chapter 2

Start the guided run with SGD, learning rate `0.05`, weight decay `0`, batch size
`64`, `3` epochs and seed `42`. Move **Training capture** to browse the recorded
updates. Choose a layer and cell to read its weight before the update, batch
gradient and weight afterward. For this SGD setting, the change is
`−learning_rate × gradient`.

The gradient comes from the mean error of the batch, while an individual image
has its own activations and loss. Captures are spaced: read their epoch and
update number. Curves report the progress over training; moving a capture
slider does not update any weights.

Optional variations reduce the learning rate or use Adam. Adam also uses past
gradients, so the current batch gradient alone cannot reconstruct its update.

### Keep learning and evaluation separate

- Training images adjust the weights.
- Validation images help compare settings.
- Test images measure the selected model after those choices.

Chapter 3 drawings keep their explicitly chosen group. Keep copies of one
drawing in one group and reserve different drawings for validation and test.
Counts and per-class results help interpret sparse or unbalanced examples.
Repeatedly choosing settings from test results makes that test part of selection.

Chapter 4 compares three versions with the same MLP, MNIST splits, seed,
optimizer and training budget:

- **Baseline:** no dropout and no image variations.
- **Dropout only:** dropout probability `0.2`, with no image variations. Dropout
  randomly masks activations during training and is disabled for evaluation and
  prediction.
- **Image variations only:** no dropout. During training only, images receive
  shifts of up to `4` pixels, rotations of up to `15` degrees and scaling by a
  factor from `0.7` to `1.2`. Evaluated images stay unchanged.

Save comparison drawings locally with their expected digits and evaluate all
three models on those same pixels. These drawings do not adjust the weights.
Falling training loss alongside rising MNIST validation loss can indicate
overfitting. Good MNIST results with poor drawing predictions may instead
reflect differences in position, size or strokes. Neither dropout nor image
variations guarantee improvement, and a few drawings cannot establish which
method works best in general. If those drawings are used to choose further
settings, use other examples for an independent final measurement.

Fashion-MNIST, the legacy 8 × 8 digits dataset and two-coordinate datasets remain
readable for existing projects and results. They are not extensions of the
current first four chapters. Keep their saved preprocessing with their models.

## Language-model foundations: chapters 5–11

| Chapter | Concept and guided experiment |
| --- | --- |
| 5 — Next-character prediction | Learn fictional names with token IDs → one-hot → Flatten → MLP; generate from a beginning such as `al`. |
| 6 — Learned representations | Replace one-hot with an embedding, a learned list of values for each token, and follow its changes. |
| 7 — Tokenization | Compare characters, UTF-8 bytes and BPE pieces, replay learned merges and reconstruct the text. No network training or generation is required. |
| 8 — Attention | Connect Q/K/V, scores, causal masking, softmax and value mixing. Inspect which positions can contribute. |
| 9 — Positions and heads | Add position information, then split and reunite several attention heads. |
| 10 — First transformer | Combine attention, normalization, residual paths and the small MLP called the FFN. |
| 11 — Depth | Repeat the transformer block and inspect gradients through the deeper construction. Initialization and gradient limiting are optional experiments. |

Choose a reference before preparing its data. A language project supplies
preparation defaults; the graph is built or explicitly reused in the workshop.
Names are short invented strings; the small bilingual sentences provide repeated
patterns involving people, actions, colors and objects. Personal text documents
are introduced where they are relevant to the exercise.

The tokenizer learns its vocabulary from training documents. Inspect the actual
vocabulary size before setting the embedding and output dimensions. Construction
instructions display the resulting sizes; a requested BPE size is a limit, not a
promise that enough merges exist to reach it.

In chapter 5, a token is a character. A short beginning is completed on the left
with padding symbols so the MLP always receives the same number of positions.
A start-of-text marker precedes the first letter. One-hot represents each token
with one active vocabulary entry; Flatten places the positions' vectors end to
end for the MLP without changing their values.

An MLP predicts one next token from its fixed context. A sequence model predicts
a next token at each valid position. Their losses use different targets, so
compare them only with matching data, tokenization and prediction tasks.
The causal attention mask controls readable positions; the loss mask decides
which expected answers contribute to the error. They have separate roles.

For attention, each map row is a reading position and each column a position it
can read. Future positions are blocked by a causal mask. The attention weights
combine internal values; output probabilities describe the next-token choices
of the entire network. An attention map alone does not explain an answer.

**Inspect computation** calculates a result for the entered text without adding
a token. **Review training captures** switches back to recorded updates without
losing that text calculation. Chapter 5 generates continuations and provides a
temperature variation; additional sampling controls and saved-result replay are in **Model Tools**.
See [sampling](sampling.md) and [context and attention](context-attention.md).

## Data, training and attention choices: chapters 12–20

| Chapter | Main experiment | Optional directions |
| --- | --- | --- |
| 12 — Prepare text | Inspect sources, duplicates and data groups before fitting the tokenizer. | Example construction and data preparation choices. |
| 13 — Training budget | Use 20 updates, one batch per update and a constant rate of `0.003`; follow work completed. | Accumulate two batches; then try a gradually rising and decreasing rate. |
| 14 — Controlled comparison | Compare the same construction with GELU and ReLU, changing the activation alone. | Further changes under matching data and budgets. |
| 15 — Gated FFN | Build SwiGLU while retaining LayerNorm and learned positions; follow the product of its two branches. | Gate variants and a separate RMSNorm comparison. |
| 16 — Rotary positions | Replace learned positions with RoPE on Q/K and inspect position-dependent rotations. | Change the rotation settings consistently. |
| 17 — Shared K/V heads | Keep four Q heads while sharing two K/V heads. | Other sharing ratios with compatible sizes. |
| 18 — Local attention | Set window size 4 at unchanged depth and inspect allowed positions. | Widen the window; then separately combine local and global layers. |
| 19 — Cache | Generate the same text with and without K/V reuse. | Longer texts and context-window limits. |
| 20 — Compute cost | Compare CPU int8 linear weights with the float32 reference. | Change attention implementation or floating-point precision separately. |

Read counters alongside the status. A budget can complete before all epochs
finish. Compatible continuation restores the saved weights, optimizer and
progress; increase the total budget beyond the saved work before continuing.

Caching requires a supported graph and a context without padding. Compare
cached and uncached generation using the same input protocol. A fixed,
left-padded input can produce a different prediction from the unpadded input.
When the context is full, the cache is rebuilt for the retained window with
positions reset. Unsupported combinations report an error.

The runtime report separates time, parameter storage, cache storage and memory
peaks. Int8 quantization and 16-bit floating-point calculations are different
changes. PyTorch's optimized attention path depends on the available hardware;
a local attention mask alone does not guarantee sparse execution or faster work.
One timing does not establish a general speed improvement.

## Modern mechanisms: chapters 21–33

| Chapter | Main concept |
| --- | --- |
| 21 — Experts | Route each token to two selected experts out of four and combine their outputs. |
| 22 — Balance | Compare balancing coefficients `0` and `0.01` with the same experts; the shared FFN is optional. |
| 23 — Memory | Follow causal convolution and a gated delta memory's reads, writes and retained state. |
| 24 — Memory and attention | Feed the memory result into an attention block. |
| 25 — Compressed K/V | Expand keys and values from a smaller shared representation, called a latent. |
| 26 — Shared K/V across layers | Connect several layers to the same K/V-producing operations. |
| 27 — Token identity | Add a gated token-identity branch to the residual path. |
| 28 — Residual streams | Follow separate streams and their learned exchanges. |
| 29 — N-gram memory | Map token sequences to a finite table; examine shared entries. |
| 30 — Selected attention | Score past blocks, select them and inspect the positions actually read. |
| 31 — Matrix updates | Compare AdamW and Muon using the recorded corrections. |
| 32 — Future-token objectives | Keep final normalization, insert MTP before the output layer and compare auxiliary coefficients `0` and `0.2` at horizon 3. |
| 33 — Speculative generation | Let a smaller draft propose tokens and have the target verify them. |

These are small, explicit implementations. The selected-attention indexer learns
from an additional full-attention target, which adds training work. Compressed
caching retains the smaller source and expands K/V when needed. A mechanism's
storage saving does not by itself establish a speed or quality improvement.

MTP adds training objectives for later tokens; the main generation still
predicts one token at a time. Its horizon must be at least 2. At horizon 3, some
positions have no second or third future target and are excluded from those losses.

Speculative generation requires a saved target and draft with the same tokenizer
and context length. The target verifies proposals by choosing its most likely
token. At the first rejection it emits its own token and leaves later proposals
in that round unverified. The report also runs a separate target-only generation
and compares token identities. Read actual target calls and durations; a draft
can add more work than it saves.

## Compose model families: chapters 34–37

These chapters assemble previously introduced mechanisms into reduced models:

- **34 — GPT:** repeat a causal transformer with learned positions, LayerNorm
  and a GELU FFN.
- **35 — Llama-inspired:** combine RMSNorm, RoPE, shared K/V heads and SwiGLU.
- **36 — Local and global attention:** use two reduced blocks with a local
  window in the first and global attention in the second.
- **37 — Attention and hybrid memory:** compare the attention reference with
  three memory stages followed by attention, using byte tokenization.

The reference cards identify source variants and documented configurations.
The editable educational constructions use small dimensions, random weights and
the workshop tokenizer. They do not load a vendor's published model or establish
its trained quality. Vision, audio and other omitted components remain outside
these text exercises.

## Adaptation, export and a personal project: chapters 38–44

| Chapter | Guided task |
| --- | --- |
| 38 — Supervised adaptation | Train on supplied question/answer examples; only assistant answers and their end tokens supply targets. |
| 39 — LoRA | Keep base weights fixed and learn small adapter matrices on selected linear layers. |
| 40 — Preferences | Compare preferred and rejected answers against a fixed reference model. |
| 41 — Group rewards | Generate arithmetic answers, verify them and relate each reward to its group. |
| 42 — Distillation | Compare an existing teacher's probabilities with a student's predictions. |
| 43 — Export | Save a standalone package, reload it and compare token IDs with the reference calculation. |
| 44 — Personal project | Define an objective, build a demonstrator and record evaluation examples. |

Use a trained language base whose tokenizer covers the examples. The supplied
adaptation examples are small arithmetic tasks; they do not train a general
instruction-following assistant. The base tokenizer remains fixed.

The four-bit adapter option stores uniformly quantized linear weights and
converts them back for floating-point multiplication. It does not implement NF4
or a fused four-bit calculation. Weight-storage counts exclude activations,
optimizer state and memory-management overhead.

Post-training uses float32 and one batch per update. A reward group with
identical scores has zero relative advantage. Distillation requires compatible
teacher and student tokenization. Read each stage's own measurements rather
than comparing unrelated loss values as if they were the same objective.

The chapter 43 archive includes graph, weights, tokenizer and a PyTorch generation
script. It includes the fixed base and adapters when needed, but omits raw
personal documents and conversations. The learned vocabulary may still contain
text fragments. No model or dataset is uploaded automatically.

## Local achievements and persistence

Visible achievements show their conditions; some surprises stay hidden until
unlocked. They never restrict chapter access. Awards use saved training results
and observations, with references to the relevant runs. Opening an award's
recorded result does not rerun training.

Keep the installation's data directory and referenced model files across
restarts. Progress and browser language are local; a server restart can interrupt
running work. See [installation](installation.md) and [interface](interface.md)
for startup, storage, backup and the scope of the optional profile connection.
