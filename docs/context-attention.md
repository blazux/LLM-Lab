# How does a model use context?

Compare two contexts with the same saved language model. Inspect their actual
tokens, next-token probabilities and attention weights. Changing the input text
leaves the checkpoint's weights unchanged.

## Open chapters 8 and 9

In **Curriculum**, chapter **8 — Build attention** decomposes causal attention.
Chapter **9 — Multiple heads and an order** adds heads and positions. The direct
Lab routes are `#view=curriculum&chapter=08` and
`#view=curriculum&chapter=09`.

Assemble and train the model, select its saved attempt, then open **Compare two
contexts**. Enter two prefixes and explicitly run the comparison. Both sides
use the same checkpoint and tokenizer. For a model trained on the structured
sentences, useful starting prefixes are `Ada finds a` and `Ada finds a red`.
The actual probabilities depend on the trained model.

## Read tokenization before comparing

The two inputs are tokenized separately. Adding or removing a fragment can
change token boundaries and positions. Position 3 in one context need not be
the same fragment in the other. IDs identify vocabulary entries rather than
positions or importance scores.

Select a query position, layer and head in each recorded observation. For a
position `q`, the causal model can read that token and its predecessors; its
output predicts the next token. Future positions are masked at that query,
even when their text is visible elsewhere in the input.

For example, the illustrative tokens `Ada`, ` finds`, ` a`, ` red` put the
prediction after `Ada finds a` at the position of ` a`. The actual tokenizer
may split this text differently.

## Read attention alongside predictions

An attention map's rows are queries and its columns are keys:

- A query `Q` describes the representation at the examined position.
- Keys `K` describe the readable positions.
- Scaled query/key scores pass through the causal mask and softmax.
- The resulting attention weights mix the corresponding value vectors `V`.

Weights in a readable attention row sum to approximately one. These are
internal mixing weights across positions. Next-token probabilities describe
possible output tokens after the full network has computed its answer.
Selecting another head or layer changes the displayed calculation; all
configured heads and layers still contribute to the model's answer.

Each context keeps its own observation and position selection. Saved
calculation A/B selectors reopen those results without another forward pass.
Inspect recorded truncation, padding and device settings when comparing them.

## Interpret differences

Changing an input can affect tokenization, positions and every later
transformation. A comparison measures that combined input effect on the chosen
checkpoint. One attention map does not establish a token's causal importance
or explain the entire prediction. Other heads, value vectors, projections,
residual paths and feed-forward layers also participate.

Token embeddings are learned vectors indexed by token ID. Individual
coordinates have no built-in topic or sentiment label. A larger coordinate or
norm alone does not make that token more important.
