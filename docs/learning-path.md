# What changes during language-model training?

Build a next-token model from random weights, then compare what it predicts
before and after training. The supplied structured sentences contain controlled
patterns. Measured improvement on those patterns does not establish general
language understanding or an instruction-following assistant.

## Open chapter 13

Follow [installation](installation.md), open **Curriculum** and choose
**13 — Pretrain methodically**. The direct Lab route is
`#view=curriculum&chapter=13`. Chapters 5–11 introduce the data, tokenizer,
attention and graph operations used by this workshop.

The graph and training settings start empty. Prepare the data, read the actual
vocabulary size, construct the model and enter a device, batch size, seed and
training budget. The field instructions provide editable starting points.
Opening the chapter or preparing data does not start training.

## Compare initial and trained weights

A new training attempt retains its initial checkpoint before applying parameter
updates. After the attempt finishes or stops with saved checkpoints, open
**Compare before and after training**. Enter a prefix, token budget,
temperature and seed, then explicitly run the comparison.

Both calculations use this attempt's saved graph and tokenizer. The initial
side uses its retained initial weights; the trained side uses its recorded
checkpoint. Identical generation settings isolate the checkpoint change.
Check the saved step and checkpoint identity alongside each result. An older
attempt without a retained initial checkpoint cannot supply an initial result.

The two generated continuations may diverge. Subsequent predictions then use
different token histories, so the first differing token is particularly useful
when examining the effect of training. A short run can still produce repetitions,
incorrect text or an early end token.

## Read the measurements

- **Cross-entropy** measures average next-token error on the stated split.
- **Perplexity** is its exponential. Compare values only with matching data,
  tokenizer and output protocol.
- **Training curves** record prediction loss and learning rate over actual updates.
- **Tokens and timings** describe work completed in the recorded environment.
  Their scope includes more than matrix kernels when evaluation or checkpoint
  writing occurs inside the measured interval.
- **Saved generations** retain their options and token choices for later review.
  Reopening a saved calculation does not run inference again.

Keep validation and test documents out of tokenizer fitting and parameter
updates. The test split measures the selected model after choosing settings.
Closing the browser does not stop the backend worker. Use the stop control when
needed; a server restart interrupts work rather than silently completing it.

The [Transformer explanation](https://www.thelastserver.com/understanding-ai/#tech-transformer)
and [learning from text](https://www.thelastserver.com/understanding-ai/#tech-gpt1)
connect these observations to next-token modeling. For a larger experiment, see
[TinyStories pretraining](reference-pretraining.md).
