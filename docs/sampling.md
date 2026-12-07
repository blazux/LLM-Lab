# How does a model choose the next token?

A language model computes a score for every possible next token, the unit of
text it reads and predicts. These scores are converted to probabilities.
Generation chooses a token, adds it to the text and repeats the calculation.
Changing how a token is chosen does not change the learned weights.

## Chapter 5: generate a continuation

Open **Curriculum → 5 — Predict the next character**
(`#view=curriculum&chapter=05`). Follow the guided experiment: prepare the names,
build the MLP using the displayed vocabulary size, train it and select the saved
model. In the observation step, enter a beginning such as `al`, set a token
budget and choose **Generate**.

- **Temperature 0** chooses the most likely token each time.
- A **positive temperature** allows a random choice. Increasing it generally
  spreads the chances across more candidates and can produce more varied text.
- The **token budget** limits the continuation length. An end-of-text token can
  stop generation earlier.

Read the generated text and move the generation slider to inspect each recorded
step. The bars show the candidates for that step. Once two continuations choose
different tokens, their later predictions use different contexts.

The optional experiment changes temperature while keeping the trained model and
starting text. More varied text is not automatically better text. Check several
beginnings and record repetitions or implausible continuations as well as successes.

Chapter 7 is a separate tokenization experiment. It compares characters, bytes
and BPE pieces and reconstructs the original text; it does not train a network
or generate continuations.

## More sampling controls in Model Tools

Open a saved curriculum language model in **Model Tools → Curriculum**. The
controls provide additional ways to choose tokens. To compare settings, generate
with one setting, change a single control, generate again and use **Replay a saved
computation** to reopen either result. Keep the model and starting text fixed:

- **Top-k** keeps the `k` highest-ranked candidates before redistributing their
  probabilities. Leaving it empty disables this filter.
- **Top-p** keeps enough highest-ranked candidates to reach the chosen cumulative
  probability, then redistributes their probabilities. A value of `1` adds no filter.
- A **random seed** makes the random choices reproducible for the recorded
  configuration. Different distributions can still produce different text with
  the same seed.

The order is temperature, Top-k and Top-p. Probabilities before filtering and
probabilities used for the final random choice are different values. A removed
token has zero probability in that final choice.

For example, `50%, 25%, 15%, 10%` becomes approximately
`55.6%, 27.8%, 16.7%` after Top-k `3`. Top-p `0.8` then keeps the first two,
giving `66.7%` and `33.3%`. These numbers illustrate the rule; the interface's
measured probabilities come from the selected model.

Saved calculations retain their options and token choices. Reopening one reads
its recorded result without running the model again. The saved context length
and execution options determine which text is read at each step.
