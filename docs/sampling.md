# How does a model choose the next token?

A language model computes scores for possible next tokens. Sampling controls
turn those scores into a distribution from which a token can be selected.
Changing these controls leaves the checkpoint's weights unchanged.

## Open chapters 5 and 7

In **Curriculum**, chapter **5 — Predict the next character** introduces
predictions and generation. Chapter **7 — Build a tokenizer** makes token units
explicit. The direct Lab routes are `#view=curriculum&chapter=05` and
`#view=curriculum&chapter=07`.

Build and train a model in the workshop, then select its saved attempt. Use the
generator to inspect a context or generate a continuation. A token budget of
one isolates one prediction. Inspecting a context computes its probabilities
without drawing a token.

## Read the sampling controls

- **Temperature** changes concentration. Lower positive values emphasize the
  strongest scores. At zero, generation selects a highest-scoring token.
- **Top-k** keeps the highest-ranked candidates before renormalization. A value
  of one keeps a single candidate; leaving the control empty disables it.
- **Top-p** keeps a ranked prefix whose accumulated probability reaches the
  selected threshold, then renormalizes it. A value of one adds no filtering.
- **Seed** initializes the random stream for the recorded runtime. Different
  distributions can produce different text with the same seed.

The calculation order is temperature, top-k and then top-p. The model's raw
probabilities and the distribution used to draw a token are distinct values.
A token removed by a filter has zero probability in that final draw.

For example, consider probabilities `50%, 25%, 15%, 10%`. Top-k of 3 removes the
last candidate and renormalizes the others to about `55.6%, 27.8%, 16.7%`.
Top-p of `0.8` then keeps the first two, whose cumulative mass crosses 80%.
Their final probabilities are `66.7%` and `33.3%`. These numbers illustrate the
filtering rule; they are separate from measurements of a saved checkpoint.

## Compare two generations

Open **Compare two generations** and enter one prefix, seed and token budget.
Keep the checkpoint and tokenizer fixed. Enter settings A and B, changing one
sampling control first, then explicitly execute the comparison.

Read the generated text, token IDs and recorded options. Once A and B select
different tokens, their later predictions use different contexts. More varied
text, repetition or a high chosen-token probability alone does not establish
better language quality. Repeat with other seeds when assessing a difference.

Each inference is saved with its attempt. The **Saved calculation A/B** selectors
reopen recorded results without drawing tokens or running the model again.
The generation can finish before its budget when it emits an end token. The
checkpoint's context length and selected padding/cache protocol determine the
input used at each step; inspect those recorded options when comparing runs.
