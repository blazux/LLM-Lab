# Model Assembly Workshop

Build a model by connecting real operations, then pretrain and export the graph
you assembled. The first version supports a dense causal decoder. Each available
layer changes the computation and is preserved in checkpoints and exports.

For a known starting architecture, see [editable Llama, Gemma and Qwen templates](architecture-templates.md).

## Start exploring

1. Run `bash gui/start.sh`, create a pretraining project, and open **Model**.
2. Choose **Explore a small Transformer**. The example uses `d_model = 64` and
   two decoder blocks. It is a starting point for learning, not a trained model.
3. Select **Tokenizer / Input IDs**, enter a local tokenizer directory or a
   Hugging Face ID, and click **Read tokenizer**. Vocabulary size affects the
   parameter count and is read again before training.
4. Read the diagram **from bottom to top**: Input IDs → Token Embedding →
   Decoder Block × N → RMSNorm → LM Head. Arrows show data flow.
5. Double-click the repeated block to inspect its layers. This example uses a
   modern **pre-norm** layout: RMSNorm → Causal Self-Attention → Residual Add →
   RMSNorm → Feed-Forward Network → Residual Add. The bypasses run around the
   sublayers. It is not an exact reproduction of the original post-norm
   Transformer in *Attention Is All You Need*.
6. Select a layer to read its explanation and equation. Change the number of
   repetitions and watch the parameter count change. Each repetition has its
   own weights.
7. Click **Test forward & backward**. This builds the model, computes a loss and
   checks gradients. Success means the computation runs; it does not measure
   the quality of a trained model.
8. Select your data and a short training run in the following steps. Use dataset
   name `text`, `json` or `parquet` with a local file path if desired. Observe
   the loss, then export your checkpoint.

You can also **Start from a blank canvas**: connect Input IDs → Token Embedding →
LM Head. This is a valid small model. Add attention to let it use context.
Drag from a layer’s **top output** to the next layer’s **bottom input**.
Add has two equivalent inputs, `a` and `b`; its left port is `b`.
**Arrange layers** lays out the current graph and its nested blocks upward;
existing diagrams using the old downward convention are migrated when opened.

## Find a brick and follow its connections

The **Layers & blocks** library groups embeddings, attention, feed-forward
networks, positions, normalization and modern mechanisms. Search for a name such
as **GQA**, **SwiGLU**, **PLE** or **DeltaNet**. Click a brick to add it, or drag it
to the desired position. MHA, GQA, MQA and MLA start with different attention
settings; changing the settings updates the brick's title and head diagram.
RoPE and ALiBi are settings of attention. Additive position embeddings have their
own bricks.

Select a brick to open **Inspector**. **Highlight selected connections** emphasizes
its incoming and outgoing links. The connection legend identifies token IDs,
hidden states, per-layer inputs, shared K/V and addition branches. A residual
bypass is identified when the graph contains the parallel path through a
sublayer; two parallel FFN outputs are addition branches. The Inspector and
library can be hidden independently to enlarge the canvas.
Use **Zoom to brick** to read the selected operation at a larger scale; the
canvas's **fit view** control returns to the whole graph.

## Compact layer stacks

**Compact layers** groups chains of four or more connected decoder blocks into
a stack. A 128-layer architecture can appear as one stack between its embeddings
and output head. The card lists its composition, including hybrid attention and
feed-forward variants. Blocks keep their individual architecture and settings.

Select a stack to browse its layers in **Inspector**. Search for **Layer 64**, use
the layer selector, or page through the list. **Open layer** opens that block's
actual subgraph. **Layer settings** selects its saved settings while keeping the
overview compact. An existing block repeated N times remains one entry with N
copies; editing its body changes the architecture of those copies, whose
trainable weights are independent.

PLE and shared K/V connections remain visible. A connection labelled
**Per-layer inputs × 64** represents 64 original links to the stack's layers.
The inspector lists the contributing sources and internal K/V reuse. Layers
with different mixers or settings remain distinguishable in the list.

**Expand stack** shows all its blocks. **Collapse all stacks** restores the
compact view. **Show all layers**, or clearing **Compact layers**, enables
full-model wiring, movement and deletion on the canvas. Open an individual layer
to edit its operations directly. Switching views and browsing layers do not
change the saved model or its positions.

Double-click a decoder block to open its graph. Use the breadcrumbs to return to
the model or a containing block. **Your model** contains global dimensions and
whole-model resizing; the selected brick's controls affect that operation.

## Inspect attention, PLE and DeltaNet

The **Inside this brick** panel contains interactive explanations. These are
labelled illustrations, not recorded activations or attention weights. Their
controls change the drawing; the model settings below change the saved graph.

- **Attention:** choose a query position to see which keys its causal mask
  permits. A local window and Llama's fixed chunks are drawn differently.
  MHA, MQA, GQA and MLA show their key/value organization. For QSA, change the
  example length and indexer ranking to inspect complete compressed groups and
  the incomplete tail. The ranking is an explicit example, not a prediction
  of the learned indexer.
- **Per-layer embeddings:** follow the graph's actual PLE connections into each
  consuming layer. **Inspect** opens the connected injection, including inside
  nested blocks. Each injection selects its configured layer slice and applies
  its learned gate, projection, normalization and addition.
- **Gated DeltaNet:** advance through example positions and select the
  convolution, memory retention, correction, query read or output gate. The
  diagram distinguishes the recurrent matrix state from token history and
  explains its symbols. The displayed head dimensions and convolution size
  come from the selected brick's settings.

The decoder blocks remain editable graphs. Internal operations of the composed
modern modules are explained by these panels; they are not independent editable
subgraphs. Modern architectures remain experimental.

## Learn by changing a residual connection

Add takes two tensors of the same shape. In the example, `a` receives
the sublayer output and `b` receives the original residual stream. Delete a
connection and read the validation error to see which input is missing.
To try a model without a residual connection, remove the addition and connect
the sublayer directly to the following layer.

Compare runs with the same data and settings. Change one thing at a time.
**Undo** and **Redo** let you retrace your steps. Changing the architecture
requires a new run; a valid model can still learn poorly, which is a useful
experimental result.

## Names and diagram fidelity

The palette uses common terminology: **Token Embedding**, **Positional Encoding**,
**RMSNorm**, **LayerNorm**, **Causal Self-Attention**, **Feed-Forward Network
(FFN / MLP)**, **Residual Add**, **Decoder Block × N**, and **LM Head**.
Select a layer to configure it; settings belong to that specific layer, including
inside repeated blocks.

| Layer | Available configurations |
| --- | --- |
| FFN | SwiGLU, GeGLU, ReGLU, GELU, ReLU, ReLU², SiLU, Leaky ReLU; hidden dimension and linear biases |
| Self-Attention | MHA, MQA, GQA, simplified MLA with shared latent KV compression; head counts, latent dimension, optional Q/K RMSNorm and sigmoid output gate |
| Attention mask | Full causal or a sliding window, counted including the current token |
| Positions inside attention | RoPE with fraction/base settings, ALiBi distance bias, or None |
| Additive Positional Encoding | Fixed sinusoidal encoding with configurable base, or learned position embeddings |
| Normalization | RMSNorm or LayerNorm, with epsilon and dimension settings |

Gated FFNs use three learned projections; standard FFNs use two. Their parameter
counts, equations and outputs change with the selected activation.

### Where positional information belongs

For sinusoidal or learned absolute positions, add **Positional Encoding** after
Token Embedding and connect it into the data path. Set each attention layer’s
positional method to **None** for an absolute-position baseline. Combining
methods is allowed as an explicit experiment.

For **RoPE**, select it inside Self-Attention: it rotates queries and keys,
rather than adding vectors to embeddings. **ALiBi** similarly belongs inside
attention because it adds a distance-dependent bias to attention scores. The
selected method is visible on the attention node. **YaRN** is a context-extension
technique and is not presented as a base-model layer.

Attention is still a compound operation: its Q/K/V projections, optional Q/K
RMSNorm, positional method, attention and output projection cannot yet be wired
separately. The MLA option is a simplified shared low-rank KV bottleneck, not an
exact DeepSeek architecture or an optimized compressed KV cache. Sparse
attention, Per-Layer Embeddings and MoE require additional executable layers.
LM Head returns logits; Softmax converts them to probabilities when needed.

## What the graph means

- **Connections** define execution. Moving or arranging nodes only changes the
  presentation, including the positions stored in the project.
- Tensor dimensions and exact parameter counts come from the model runtime.
- Repeated blocks contain editable subgraphs with independent weights.
- Disconnected layers, cycles and unknown parameters prevent validation.
- The graph signature ignores node positions. Resuming a checkpoint with a
  different architecture is rejected rather than silently ignoring edits.

## Export and current limits

Exports contain weights, tokenizer, `assembly.json`, configuration and standalone
Transformers model code. Loading this custom format requires
`trust_remote_code=True`. Publishing to the Hub remains an explicit action in
the existing export flow; a local export does not publish anything.

The [experimental modern integration](modern-architectures.md) adds MoE, QSA, Gated DeltaNet, PLE and gated residual streams. Visual training workflows and dropout layers remain pending. Generation recomputes the prefix;
an optimized KV cache is still pending. The exported Transformers adapter
supports unpadded sequences. SFT and RL inherit their architecture from the
selected checkpoint instead of letting project settings replace it.

## Verification

```bash
LLMLAB_TEST_DEVICE=cuda python -m unittest discover -s tests -p test_visual_assembly.py -v
cd gui/frontend
npm test -- --maxWorkers=1
npm run build
```

Tests cover rewiring effects, dimensions, independent repetitions, exact resume,
and Transformers reload in an independent process. DOM tests cover editing,
terminology, variant settings, upward layout and port direction, using mocked network responses.
These do not replace a visual review in a browser.

For choosing a corpus and configuring held-out documents in the interface, see
[the dataset guide](datasets.md).

## Run metrics

The Run view plots training and validation loss, reported training and validation
perplexity, and learning rate. Throughput appears when supplied by the backend.
Perplexity has a logarithmic scale by default; turn it off for a linear view.
Latest training/validation perplexities include the step of each observation.
The frontend merges training and evaluation messages at matching steps, so one
series does not overwrite the other. Charts collect live events while the view
is open; full history is not restored after a reload.

The current trainer reports `exp(loss)`, with a numerical cap. Some model losses
include auxiliary objectives (MoE balancing and QSA indexer losses for Qwen4), so
this reported value is an approximation of language perplexity. The UI labels
it accordingly and never silently invents perplexity from an incoming loss.
Pure next-token perplexity requires exponentiating the token-averaged language
cross-entropy alone. The running training process is not restarted to change
that convention when updating this view. Compare like-for-like tokenizers,
validation data and metric definitions.
