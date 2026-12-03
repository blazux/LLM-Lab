# How does a model choose what comes next?

Explore generation using a checkpoint you have already trained. Inspect the
model's next-token probabilities, change the sampling settings, and generate one
token at a time. Compare continuations made from the same checkpoint and prompt.
Changing these settings does not train the model or change its learned weights.

## Open the experiment

Follow [installation](installation.md), open **Learn**, then choose **Explore
sampling** under **Understand a language model**. You can also append `#experiment=sampling` to your own Lab address. Choose a
recorded checkpoint. Opening the page does not train or download a model.

If you do not have a checkpoint, complete
[What does a small model learn?](learning-path.md) first. Its supplied corpus
contains short English sentence patterns. For that model, try `Ada finds`,
`Ben carries a` or `Lina shares`. A small model trained on those patterns is not
a general-purpose assistant.

The [Understanding AI experiment](https://www.thelastserver.com/understanding-ai/#experiment-sampling)
explains the process and supplies portable settings. Importing settings does
not select a checkpoint from another person's machine or launch generation.

## Follow one prediction

Enter a prompt and choose the seed and generation budget before starting an
exploration. The budget allows 1–64 new token selections, within the checkpoint's
actual context window. The tokenizer converts the prompt into token IDs. A token may be
a word, part of a word, punctuation or bytes; token boundaries are not necessarily
word boundaries.

At the current position:

1. The model reads the preceding tokens and produces a score, or **logit**, for
   each possible next token. Softmax converts these scores to probabilities.
2. **Temperature** rescales the logits. For positive temperature `T`, the
   distribution is `softmax(logits / T)`.
3. **Top-k** retains the `k` highest-ranked candidates. Zero disables this filter.
4. **Top-p** retains the smallest leading set whose cumulative probability
   reaches `p`, including the candidate that crosses the threshold. Here it is
   applied after top-k, so its threshold refers to the remaining distribution.
5. The retained probabilities are normalized to sum to one. A random draw chooses
   the next token, which becomes part of the input for the following prediction.

The view distinguishes model probabilities, temperature-adjusted probabilities,
filtered candidates and the final distribution used for the draw. A displayed
candidate list may show only part of the vocabulary; read the counts and legend.

Previewing a distribution does not choose a token or advance the random
generator. Change a setting and inspect the same position before advancing.
Each generated step records the settings actually used. Once a token is added,
the model sees a different context, so its next distribution can change too.

## Understand the controls

- **Temperature below 1** concentrates probability on already likely tokens.
  Above 1, it spreads probability more evenly. It does not add knowledge or
  guarantee better ideas.
- **Temperature 0** selects the highest-scoring token deterministically. Top-k
  and top-p do not change that greedy choice.
- **Top-k** sets a maximum candidate count. At `k = 1`, only the highest-ranked
  token remains.
- **Top-p** adapts the candidate count to the distribution. At `p = 1`, it
  imposes no additional filtering.
- **Seed** selects a reproducible random sequence in the recorded runtime. It
  does not make different distributions produce the same text, or guarantee
  identical numerical results across devices and library versions.

For an illustrative example, suppose four tokens have probabilities
`50%, 25%, 15%, 10%`. Top-k of 3 removes the fourth and renormalizes the first
three to approximately `55.6%, 27.8%, 16.7%`. Top-p of `0.8` then keeps the first
two: together they cross 80%. Their final drawing probabilities are `66.7%` and
`33.3%`. This example is not a measurement from your checkpoint.

## Compare continuations

Use the same checkpoint, prompt and seed for A and B, then vary one sampling
setting first. For example, compare temperatures `0.5` and `1.2` with top-k
disabled and top-p set to `1`. Then hold temperature fixed and explore the
filters. Generate continuations explicitly and inspect their recorded settings.

Compare the generated text and its token choices. Once the continuations diverge,
later predictions use different preceding tokens; they no longer describe the
same context. Repeated phrases, more varied text or a higher probability for a
chosen token do not by themselves establish correctness or better language
quality. Repeat with other seeds before drawing conclusions from one pair.

## Saved observations and stopping

An exploration keeps its checkpoint identity, prompt, settings, token IDs and
recorded steps under `sampling/` in the Lab's data directory. Keep that directory and the original
checkpoint and tokenizer when reopening it. A replaced or missing checkpoint
must not silently be treated as the original model.

Generation stops when the model selects its end-of-sequence token, the requested
token budget is reached, or the context window is full. These are different
events. An end token can finish a continuation before the requested budget.
That end token remains visible in the recorded choices, but is not printed as
ordinary continuation text.
The experiment does not silently discard old context to continue beyond the
model's supported length.

## Connect the observations to the ideas

- [Sampling](https://www.thelastserver.com/understanding-ai/#experiment-sampling):
  turn next-token probabilities into a continuation.
- [BPE](https://www.thelastserver.com/understanding-ai/#tech-bpe): understand the
  units being selected and why a token is not necessarily a word.
- [Transformer](https://www.thelastserver.com/understanding-ai/#tech-transformer):
  understand where the scores come from and how the preceding context enters
  the computation.
