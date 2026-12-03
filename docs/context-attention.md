# How does a model use context?

Compare two pieces of text with the same trained checkpoint. Inspect their
tokens, next-token probabilities and an attention map from one layer and head.
Changing the text changes the input; it does not update the learned weights.

## Prepare a checkpoint

Follow [installation](installation.md), open **Learn**, then choose **Explore
context and attention** under **Understand a language model**. You can also append `#experiment=context-attention` to your own Lab
address. Select a checkpoint from a recorded run and choose a compute device.
The tokenizer must be available locally or already in the local cache.

If you do not have a checkpoint, complete
[What does a small model learn?](learning-path.md) first, then open this experiment.
That model learned short English sentence patterns. Start with:

| Context A | Context B |
| --- | --- |
| `Ada finds a` | `Ada finds a red` |

The second prompt adds a fragment. On this corpus it often changes the kind of
token expected next, but the actual probabilities come from your checkpoint.
You can edit either prompt, replace a word or remove a fragment. A short training
run does not guarantee fluent text or general language understanding.

The [Understanding AI experiment](https://www.thelastserver.com/understanding-ai/#experiment-context-attention)
explains the mechanism and supplies portable settings. Importing those settings
does not select a checkpoint from another machine, download a model, start
training or run the comparison.

## Compare the contexts

Choose a layer and attention head, then explicitly run the comparison. Both
contexts use the same checkpoint, tokenizer, device and inspection protocol.
The observation records their identities and the measurements that were made.

Read the token rows before comparing the results. The two prompts are tokenized
separately. Adding or removing text can change token boundaries and positions;
position 3 in one prompt need not represent the same fragment as position 3 in
the other. Token IDs identify vocabulary entries, rather than positions or
scores.

The model computes predictions for every position in each input. Select a
position to inspect its prefix and next-token candidates. The probabilities
shown here are the complete model's predictions at temperature 1, without
top-k or top-p filtering. Use [the generation experiment](sampling.md) to explore
how a token is subsequently chosen from that distribution.

## Read a position correctly

At position `q`, the model can use the token at `q` and the tokens before it.
Its output at that position predicts token `q + 1`. It does not predict the
token already present at `q`.

For example, if the tokens are `Ada`, ` finds`, ` a`, ` red`, selecting the
position containing ` a` examines the prediction after `Ada finds a`. The
later ` red` is masked for that position even though it is visible elsewhere
in the input. The tokenizer may split your actual text differently from this
illustrative four-token example.

Each context has its own selected position. The final position examines the
prediction after the entire prompt. Selecting an earlier position examines
the earlier prefix.

## Read the attention map

Rows correspond to query positions and columns to key positions. Select a row
to see how the chosen head combines information from the positions it can read.
Read the numerical values alongside the color scale and legend. Future positions
are masked, rather than ordinary low-scoring candidates.

Inside this calculation:

- A **query**, or `Q`, is projected from the representation at the examined
  position.
- **Keys**, or `K`, are projected from representations at the readable positions.
- The query/key scores are scaled, masked and passed through softmax to obtain
  attention weights.
- **Values**, or `V`, are the vectors mixed using those weights. The resulting
  vector continues through the model.

For a readable row, the attention weights sum to approximately one. They are
different from next-token probabilities: attention weights combine positions
inside a layer, while prediction probabilities describe possible output tokens.
Selecting another head or layer changes the map being inspected, not which head
is allowed to produce the final answer. The full model still supplies the
next-token prediction.

## Token representations

A token embedding is a learned vector looked up from the token ID. Saved
observations include its dimension, norm and first recorded coordinates. These
are input vectors; later layers create contextualized representations from them.

An individual coordinate has no built-in label such as topic, meaning or
sentiment. A larger component or vector norm does not by itself make a token
more important. Position information and the surrounding transformations also
participate in the computation.

## Interpret changes carefully

Changing a prompt and comparing the resulting probabilities measures the effect
of that input change on this checkpoint. It can also change tokenization,
positions and every later computation. The comparison does not isolate the
contribution of one internal operation.

An attention map shows one head's mixing weights at one layer. It does not, by
itself, establish a token's causal importance or explain the complete prediction.
Other heads, value vectors, projections, residual paths and feed-forward layers
also contribute. Similar predictions can accompany different maps, and changed
predictions need not appear as a dramatic shift in one selected map.

## Inspection protocol and saved observations

The attention inspector uses an explicit mathematical attention path so that
the displayed weights are the weights used in the observed computation. Both
contexts use that path. Floating-point results can differ slightly from a fused
attention kernel; the observation records its protocol. Training and ordinary
generation retain their default path outside inspection.

The view has a separate observation budget of 128 input tokens per context.
This budget bounds the inspection; it does not redefine the checkpoint's context
window. Inputs must also fit the model's actual window. Unsupported attention
implementations are reported explicitly rather than displayed as a fabricated
map. The inspector currently supports native dense MHA, MQA and GQA models and
dense visual assemblies. Hybrid, sparse and other reference architectures retain
their separate experimental scope.

Saved observations keep their prompts, tokenization, selected layer/head,
probabilities and matrices under the Lab's data directory. Reopening one displays
those measurements without rerunning the model. A new comparison is explicit;
changing the checkpoint does not rewrite an old observation.

Read [the Transformer explanation](https://www.thelastserver.com/understanding-ai/#tech-transformer)
for the surrounding computation, and
[BPE](https://www.thelastserver.com/understanding-ai/#tech-bpe) for the text units.
Continue with [residual connections](residual-connections.md) to compare the
architecture's bypass paths.
