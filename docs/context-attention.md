# How does a model use context?

Context is the text available for a prediction. Changing that text changes the
input to the model while its learned weights stay fixed.

## Chapters 8 and 9: inspect attention

Open **Curriculum → 8 — Build attention**
(`#view=curriculum&chapter=08`). The guided experiment builds the attention
calculation from separate operations. Chapter 9 then adds learned positions and
several attention heads, each using its own part of the representation.

Train the construction and select its saved model. At the observation step,
enter text and choose **Inspect computation**. This calculates the next-token
probabilities and the intermediate values without adding a generated token.
Use a beginning from the model's training texts, such as `al` for fictional names
or `Ada finds` for structured sentences.

Inspect one text, then change it and calculate again. Keep the same model and
settings. Longer inputs can be shortened to the model's context limit. Read the
actual tokens shown rather than assuming that a word is one token.

## Read the map

Attention combines information from positions in the context:

- **Q, the query**, describes what the reading position is looking for.
- **K, the keys**, describe what the available positions offer.
- Comparing Q and K produces scores. The causal mask blocks future positions.
- **Softmax** turns the remaining scores into weights between 0 and 1 whose
  sum is approximately 1.
- **V, the values**, provide the information combined using those weights.

In an attention map, each row is a position that reads and each column is a
position it can read. A causal row can read its own position and earlier ones;
future positions receive zero weight after masking. Chapter 18 later restricts
which earlier positions are accessible.

Select the operation and head to inspect. Attention weights describe how values
are mixed across positions. Output probabilities describe which token the entire
network proposes next; they measure a different part of the calculation.

Training captures and a calculation for newly entered text are separate views.
After inspecting text, **Review training captures** returns to the recorded
updates; **View computation for the entered text** restores the text calculation.
Switching views does not train the model or discard that calculation.

## Interpret differences

Adding text can change token boundaries, positions and later computations.
Compare the tokens as well as the probabilities. One attention map does not
establish why a token was chosen: other heads, value vectors, linear layers,
residual paths and the FFN also contribute.

An embedding is a learned list of values selected by token ID. Its individual
coordinates have no built-in topic or sentiment label. A larger value alone
does not make a token more important.
