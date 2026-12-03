# Build a network, then learn how it works

Open **Curriculum** and choose a chapter. The curriculum contains 44 chapters, from
a first multilayer perceptron (MLP) to a personal language-model project.
Chapters 1–4 provide the numerical classification workshop. Chapters 5–11 provide
language-model foundations. Chapters 12–20 cover corpus preparation, pretraining,
modern dense blocks, caching and measurement. Chapters 21–33 introduce advanced
operations, 34–37 examine documented model families, and 38–44 cover adaptation,
export and a personal project.
Prerequisites suggest an order; they do not restrict access.
Use the language selector to read the workshop and chapter instructions in
French or English.

## Start with an empty workshop

Each available chapter introduces its problem and objective before assembly.
The concepts section opens when a chapter introduces a mechanism. Familiar
concepts remain available as expandable reminders. Chapter 1 explains a multilayer perceptron
with diagrams of one neuron and a network. These explanatory diagrams are
distinct from the assembled model and its computed values.

Each new chapter project starts with an empty graph and empty training settings.
Follow the numerical workshop from top to bottom: build the network, prepare
data, train, inspect the saved calculations, then try a prediction. Instructions
and field help appear beside the relevant controls. The suggested widths and training
budgets are editable choices.

In **Network**, numerical layers display neurons and their actual graph
connections. An MNIST input has 784 pixel positions, arranged as a 28×28 image, and a
ten-class output has ten class scores. Large layers use labeled previews: select an index or
page through neurons to inspect the rest. The compact view can be expanded.
To connect two numerical layers, click **Output →** on the first layer and
**← Input** on the next. The **Connect bricks** controls also provide source
and destination selectors. Open **Drag to connect and arrange bricks** for
the operation canvas.

Choose which values to display: architecture only, a selected saved training
capture, or the last computed prediction. Training captures show activations
and parameters from before their recorded update. Missing or truncated values
remain unknown.

For a saved numerical model, **Compute this neuron** requests
a new CPU evaluation using the saved preprocessing. It shows the selected
neuron's inputs, weights, products, bias and output, with bounded input windows
that can be traversed. Its checkpoint step is separate from the training capture.
Saved neuron inspections can be replayed without another forward pass.

Language graphs provide expandable MLP/FFN and attention mechanisms. Their
contents are the original operations and connections. New mechanisms are open
in the relevant chapter; reused ones can be summarized. Expanding a standard
FFN reveals its neuron view, including values from a selected captured position
when available. Collapsing a mechanism changes its display only.

For the first digit recognizer, a useful starting graph is:

```text
Input 784 → Linear 128 → ReLU → Linear 64 → ReLU
         → Linear 16 → ReLU → Linear 10
```

The dimensions of successive layers must agree. Each input image contains
28 × 28 pixels flattened in row order into 784 numbers. The final linear layer
produces ten logits, one per class from 0 to 9. Use cross-entropy on the logits
and integer class labels. Softmax is used to display probabilities; do not add
it before this loss.

In **Data**, choose a dataset and one of the visible normalization options.
For MNIST and Fashion-MNIST, **Unit scale (0 to 1)** divides raw pixel values
by 255; **No normalization** keeps their 0–255 range. Enter noise, the fractions
used to divide the official training images, and the random seed before preparing
data. The official test images remain separate.
Missing or invalid settings are marked before preparation or training begins.
No setting is filled in automatically.

A saved capture has its own expandable neuron view beside its recorded values.
Opening this view replays saved values without starting a calculation.

In **Test the model**, use the pencil to draw and the eraser to correct a stroke.
Click **Predict the example**, inspect the digit and probabilities, then **Clear
drawing** to try another digit. Editing a drawing removes its previous result.
Trial drawings are separate from examples added to the training data.
Prediction and continuing training require a saved model from an inactive attempt.

For a first MNIST run, try Adam with learning rate `0.001`, batch size `64`,
`3` epochs and seed `42`. CPU and compatible CUDA GPUs are supported. Enter those values in the workshop and start the run
explicitly. Changing the graph does not silently change the training settings.
An incompatible graph produces a recorded error for inspection and correction.

Choose **MNIST · digits 28 × 28**, **Unit scale** normalization, noise `0`,
training fraction `0.9` and validation fraction `0.1`. These values divide the
60,000 official training images into 54,000 training and 6,000 validation images.
The 10,000 official test images remain held out. Choose a device and enter weight
decay `0`. These settings begin empty and must be entered before the first run.

Save a personal block and insert it explicitly into another project.
Open an inserted block to inspect and modify its construction.

## Choose and inspect the data

Chapter 1 uses [MNIST](https://keras.io/api/datasets/mnist/) and
extends the exercise to [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist).
Both contain 60,000 official training images and 10,000 official test images.
Each grayscale image has 28×28 pixels with raw values from 0 to 255. Preparing
data retrieves the official archives on first use and retains them in the
installation cache. Training runs in the backend; the browser receives summary
counts and the page of examples currently being inspected. Filters and page
controls load further images on demand.

Fashion-MNIST has ten clothing categories: T-shirt/top, trouser, pullover, dress,
coat, sandal, shirt, sneaker, bag and ankle boot. Keep the 784-input, 10-output
construction and start a new experiment to train its weights on these labels.
Use the test-image gallery to compare expected categories with predictions.
The procedure is shared; accuracy and error patterns must be measured for each
experiment. Introductory images are official test examples; see their
[source and license notice](../gui/frontend/public/images/education/NOTICE.md).

Chapters 2–4 continue with the MNIST recognizer.

The earlier 1,797-image `digits` dataset from scikit-learn remains available
offline for existing projects. This 8×8 dataset comes
from UCI's Optical Recognition of Handwritten Digits corpus; see its bundled
[provenance and notice](../src/education/data/README.md). LLM-Lab creates new
training, validation and test splits inside this subset, rather than reproducing
the original UCI evaluation protocol. Its original pixels use a 0–16
scale; selecting **Unit scale** normalizes them to `[0, 1]` before the network.
Drawings added to these legacy 8×8 projects use raw pixels on the 0–16 scale
and receive the same normalization during training and prediction. Check the image preview, label,
orientation and background before adding a drawing to the data.

The alternative two-circle dataset uses two coordinates and two classes. Build
an input of width `2` and an output of width `2`; set the hidden layer dimensions. Its decision boundary helps connect predictions to positions in the
plane.

Keep distinct training, validation and test examples:

- Training examples contribute gradients and parameter updates.
- Validation examples help compare architectures and settings.
- Test examples provide a final measurement after those choices.

Check example counts for each class. Keep copies or close variants of a personal
drawing in the same split. Repeatedly choosing a model based on test results
turns that test into selection data. Personal drawings remain local unless they are exported or transmitted.

## The first four chapters

1. **First MLP:** build a digit recognizer, inspect activations and output
   probabilities, then try handwritten drawings.
2. **How weights learn:** connect prediction loss to gradients and weight
   updates; compare learning rates, SGD and Adam.
3. **Build a dataset:** label personal drawings, inspect preprocessing, and
   investigate noise and class imbalance.
4. **Learn beyond memorization:** compare training and validation, change
   capacity or regularization, and measure predictions on unseen examples.

Each chapter includes instructions, a data guide, observations to inspect,
optional experiments, ways to use the trained model, and formulas with explained
PyTorch code. Reading that code does not execute a separate training run.

### Chapter 2: follow a weight update

Build the digit recognizer, prepare the data, then start with SGD, learning rate
`0.05`, weight decay `0`, batch size `64`, `3` epochs and seed `42`. In
**Training attempts**, choose a capture under **Replay a recorded computation**.
In **Follow one update**, select a linear layer, neuron and input. Read the
weight before the update, batch gradient, calculated correction and recorded
weight after the update. For this SGD setting, the correction is
`−learning_rate × gradient`.

The displayed image has its own loss and activations. Weight gradients come
from the **mean batch loss**. Captures record the first training batch of each
epoch; curves report measurements at the end of each epoch. Read the capture's
update number and the curve's epoch when comparing values.

For an optional Adam comparison, load the saved SGD configuration into the
workshop, select Adam with learning rate `0.001`, then **Run the experiment** to
start a new training run. Keep the same data, split, seed, batch size and epoch
count. Use **Overlay and compare** to compare these two optimization settings.

### Chapters 3–4: data and generalization

Added examples appear with a preview, label and split. **Edit example N** loads
the drawing or coordinates into the collection form. Change the image, label or
split, then **Save correction**; **Cancel correction** leaves the stored example
unchanged. **Remove example N** removes only that added example. Prepare the data
again after changing examples to inspect updated counts.

Added examples keep their explicitly selected splits. The split fractions divide
the supplied MNIST training images between training and validation; its official
test images stay separate. Prepared counts show the resulting combined dataset.
Training noise is added before normalization and affects only training examples.

For chapter 4, train a baseline, then load its saved configuration before each
variant. Change one factor, start a new experiment and compare validation
results. Capacity experiments require matching adjacent layer dimensions.
Insert dropout between hidden operations and reconnect both sides. Read training
captures with dropout active separately from final evaluation and predictions,
where dropout is disabled.

## From character prediction to a transformer: chapters 5–11

Language workshops begin with **Data**. Prepare a corpus and tokenizer, inspect
examples and record the actual vocabulary size `V` before setting graph
vocabulary dimensions. Then build and connect **Language network**, set
**Training**, inspect saved calculations and generate or inspect a context.
Each stage has its own instructions and field help. Optional experiments and
formulas can be expanded separately.

5. **Predict the next character:** connect token IDs, one-hot encoding, flattening
   and a manually sized MLP to generate fictional names.
6. **Learn representations:** replace one-hot vectors with a learned embedding
   table and build fixed-context completion.
7. **Build a tokenizer:** fit character, UTF-8 byte and byte-pair tokenizers on
   training documents; inspect IDs, pieces and the actual counts behind BPE merges.
8. **Build attention:** connect Q/K/V projections, scaled scores, a causal mask,
   softmax and value mixing as separate graph operations.
9. **Multiple heads and an order:** add learned position embeddings and explicitly
   split and merge attention heads.
10. **Assemble a first transformer:** connect pre-normalization, attention,
    residual additions and a feed-forward network with its activation.
11. **Train a deep network:** connect additional editable blocks and compare
    initialization, gradient clipping, depth and gradient flow.

Every language workshop starts with empty graph, data and training settings.
The chapter suggests dimensions and connections; enter or change them yourself.
An addition exposes `a`/`b` ports, scores expose `q`/`k`, and value mixing exposes
`weights`/`v`. Incompatible dimensions and incomplete graphs produce recorded
attempt errors. The model-size estimate warns without changing the construction.

Choose the offline fictional names or English/French structured sentences, or
enter personal documents with explicit splits. Documents are split before fitting
the tokenizer. Examples retain document boundaries; left padding receives target
`-100` and does not contribute to loss. Read the actual vocabulary size after
preparation: a BPE target of 300 need not produce 300 tokens. The model's input
table and output width must match the constructed tokenizer.

A flattened MLP produces `[batch,vocabulary]` logits and predicts the last target.
A sequence graph produces `[batch,positions,vocabulary]` and predicts all valid
targets. Their losses and perplexities have different evaluation protocols.
Compare losses with matching data, tokenizer, context and output protocol.
The causal attention mask and the loss mask are separate: padding targets can
be ignored by loss while padding positions remain visible in attention.

Inspect saved context/target examples, embeddings, Q/K/V tensors, attention
scores and masks. Choose a head and query to read actual attention weights.
Future positions are blocked only when the constructed graph applies the causal
mask; an unmasked-attention warning allows the experiment to run. Attention
weights describe internal mixing and are distinct from output token probabilities.
Norm statistics and gradients refer to the recorded batch and update; captures
show whether clipping or a parameter update was applied.

After training, explicitly generate text from a prompt or inspect a new prompt.
Generation records IDs, raw model probabilities and the sampling distribution,
with the chosen seed, temperature and optional top-k. A recorded trace can be
replayed without another model call. New generations and prompt inspections are
saved as run artifacts. Empty or repetitive continuations remain inspectable
results; these small synthetic corpora do not train a general assistant.

Save incomplete projects, insert additional versioned blocks, stop and resume a
compatible checkpoint, or export the model with its tokenizer and generation
code. Raw personal documents are omitted from the model export; the learned
vocabulary can still contain text fragments. Inspect the vocabulary before
sharing an export. No corpus or model is uploaded automatically.

## Pretrain and build dense variants: chapters 12–20

12. **Choose and prepare a corpus:** record source, language and license; inspect
    lengths and exact/normalized duplicates across splits. Apply explicit filters
    and deduplication, and choose source weights for training sampling.
13. **Pretrain methodically:** use document-bounded shifted blocks, actual active
    target budgets, gradient accumulation, AdamW, warmup and schedules, clipping,
    precision and periodic checkpoints. Resume a selected compatible checkpoint.
14. **Compare carefully:** inspect data/tokenizer fingerprints, protocols, seeds,
    requested and consumed budgets, configuration differences and contamination.
    Missing metadata is unknown. Perplexity deltas require compatible evaluation.
15. **Normalize and gate:** build RMSNorm and SwiGLU using separate projections,
    SiLU and elementwise multiplication with named `a`/`b` ports.
16. **Represent positions with RoPE:** rotate adjacent feature pairs of Q/K with
    explicit rotary dimension and base; inspect positions, angles and tensors.
17. **Share K/V heads:** size Q/K/V projections independently and use `RepeatKV`
    to build MHA, MQA or GQA. The cache stores unreplicated K/V tensors.
18. **Choose the attention field:** set a causal window and/or independent block
    size per mask. Construct alternating layers and add RoPE where desired.
19. **Reuse generation computation:** explicitly choose compact causal inputs,
    compare cached/uncached predictions, inspect prefill/decode and actual cache
    storage. Context overflow rebuilds the retained window with positions reset.
20. **Measure and reduce cost:** run explicit precision, dynamic CPU int8 and
    manual/SDPA scenarios; inspect measured times, operations, storage, memory
    scopes and differences from the float32 reference. Saved reports are replayable.

Prefix examples retain the original fixed-context, left-padded protocol. Block
examples cover shifted targets without repeating all prefixes and require sequence
logits. Target budgets count active targets actually used by optimizer updates.
An accumulation window that would exceed the budget is not applied. Checkpoints
are taken at update boundaries and preserve progress and random state.

For generation, the historical fixed-left-padding protocol and compact causal
protocol can produce different predictions: they use different PAD tokens and
positions. Caching requires an explicit compact causal choice. Compare cached
and uncached execution with that same protocol. Unsupported graphs or runtime
combinations report errors rather than silently switching settings. A dense
local mask does not itself guarantee sparse execution or a speed improvement.

Quantization applies actual dynamic int8 conversion to CPU linear layers.
Floating-point precision changes are separate experiments. SDPA calls PyTorch's
scaled-dot-product attention path; the kernel selected depends on the hardware
and graph. Reported speed and memory apply to the measured device and workload.

## Read the observations

Select an example and inspect its activations, predicted class and probabilities.
Read the captured weights and gradients with their attempt and step. A training
gradient belongs to the batch used for that update; it does not automatically
belong to a new drawing selected afterward.

Loss and accuracy describe different things. Cross-entropy measures prediction
error; accuracy counts correct class choices. Separate training and evaluation
measurements, and examine per-class errors as well as overall accuracy. A high
probability can accompany a mistake.

Dropout randomly masks activations during training and is disabled during
evaluation. Compare captures with their mode in mind. Saved observations can be
reopened without executing the model again. Failed attempts retain their
configuration and available observations; non-finite values and execution errors
should be read as failures of that attempt.

Compare runs with the same data, split, seed and budget while changing one
factor. Record the change and repeat with another seed when a small difference
matters. Good results on the supplied digits do not establish recognition of
every handwriting style.

## Advanced operations and documented architectures

Chapters 21–33 assemble mixture-of-experts routing, shared experts, causal
convolution, gated DeltaNet recurrence, hybrid attention, latent K/V storage,
cross-layer K/V sharing, per-layer embeddings, multiple residual streams,
hashed n-gram lookup, selected-block attention, Muon, multi-token prediction
and speculative decoding. Saved observations include the actual selected
experts or blocks, auxiliary objectives and parameter updates.

These are small, explicit PyTorch implementations. Selected-block attention
computes the chosen keys; its indexer can learn from a detached dense attention
target. The indexer and its training target add work. Latent caching stores a
shared compressed source and reprojects K/V. Cache support depends on the
assembled operations; unsupported combinations report an error.

Speculative decoding requires two saved models with the same tokenizer. The
draft proposes tokens and the target verifies them in greedy mode. The report
records acceptance, actual forward calls, timings and a separate ordinary
target generation for token-by-token comparison. A single measured request
does not establish a general speed improvement.

The architecture references in chapters 34–37 identify a model variant, source
revision and official references. Reduced constructions train from random
initialization with the workshop tokenizer. They are separate from the vendor's
published weights and tokenizer. An architectural overview without a complete
published configuration is labeled as an overview.

## Adaptation and standalone export

Start chapter 38 with a saved language model. Select the base attempt and
explicitly load its construction. Its tokenizer and vocabulary remain fixed.
Prepare the adaptation data before training; the preview identifies supervised
assistant tokens, preference pairs or arithmetic answers. User messages and role
headers provide context; SFT supervises assistant content and its end token.

LoRA trains low-rank A/B matrices while freezing the base. The four-bit variant
stores uniformly quantized Linear weights, two per byte, with a scale per row.
It dequantizes for floating-point matrix multiplication. Embeddings,
normalizations and biases retain floating storage. This path does not implement
NF4 or a four-bit compute kernel. Recorded storage counts exclude activations,
optimizer state and allocator overhead.

DPO compares preferred and rejected answers against a frozen reference. GRPO
samples groups of arithmetic answers and uses a deterministic answer verifier.
A group with identical rewards has zero normalized advantage; zero reward is
reported as zero reward. Distillation combines supervised cross-entropy with
temperature-scaled KL divergence to a frozen teacher sharing the tokenizer.
These stages use float32 and one batch per update.

Chapter 43 exports a self-contained checkpoint, tokenizer, graph and generation
script. Adapted checkpoints include their frozen base tensors and adapters.
Raw custom conversations and preference examples remain in local experiment
data and are excluded from the exported configuration and checkpoint. The
generation script requires PyTorch; it does not fetch another model. Chapter
44 combines these operations in an independently configured project.

## Local achievements

Browse achievements from the curriculum overview or any workshop. Visible
achievements show their conditions and progress. A few laboratory surprises
remain concealed until unlocked. Achievements never restrict access to chapters.

Awards are derived from recorded attempts and saved observations. Their receipts
retain the rule version, measured values and references to the attempts. Open a
referenced attempt to inspect its saved state without rerunning the model.
Awards and notification acknowledgments persist in the installation across
browser sessions.

Some achievements require a compatible saved comparison or profile. Merely
opening the comparison view does not establish matching conditions. For exact
resume verification, select a completed continuous baseline and a completed
resumed attempt from the same project in the comparison view, then explicitly
choose **Verify exact resume**. The check compares the final checkpoint
parameters, optimizer, progress and random generator states; it does not train
or generate. Missing evidence or differing states do not unlock that achievement.

## Run LLM-Lab locally

Follow the [installation guide](installation.md) for the environment. From an
installed source checkout, start the graphical application with:

```sh
LLMLAB_DEVICE=cpu bash gui/start.sh
```

The first numerical experiments run on CPU. Keep the application’s local data
directory when restarting so projects, personal blocks and attempt history stay
available. Existing text-model projects remain accessible through **Projects**.

For frontend development, run these commands from `gui/frontend`:

```sh
npm test
npm run build
```
