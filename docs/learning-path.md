# Follow a language model's learning budget

The model learns to predict the next token in the supplied text. Each batch
provides examples, the prediction error produces gradients, and the optimizer
uses them to correct the weights. Improvement on the small supplied corpus does
not establish general language understanding.

## Chapter 13: set an update budget

Open **Curriculum → 13 — Set a training budget**
(`#view=curriculum&chapter=13`). Reuse the chapter 12 model and data before
preparing its examples. The guided experiment keeps a constant learning rate of
`0.003`, uses one batch per update and stops at a total budget of `20` updates.
Follow the remaining training settings shown beside the controls.

An update budget and an epoch count measure different work. An epoch goes
through the training examples; an update corrects the weights. The update budget
can be reached before all requested epochs finish. Read the status and the
actual update and token counters rather than treating that planned stop as a crash.

Opening the chapter or preparing data does not start training. Choose a device
and start explicitly. Closing the browser does not stop the server's worker;
use **Stop** when needed. A server restart interrupts work.

## Inspect before and after training

A new training run saves its initial model before the first weight update.
Once the run is inactive and has a saved model, enter a text beginning and use
**Model state** to
select **Before training**. Choose **Inspect computation** and read its next-token
probabilities. Select **After training**, inspect the same text and compare.
Neither inspection adds a token or changes the weights.

Both states use the run's graph and tokenizer. The initial result describes the
untrained weights; the final result describes the selected saved weights. An
older run without an initial saved model cannot supply an initial calculation.
Generated continuations can also be studied through the saved model in
**Model Tools**.

## Read the measurements

- **Loss** measures prediction error on the stated data group. Lower validation
  loss means higher probabilities for the expected tokens in that group.
- **Perplexity** expresses that error on another scale. Compare it only on the
  same text, tokenization and prediction task.
- **Counters** show actual updates and tokens used. Captures record selected
  batches; they do not represent every update.
- **Durations** describe work completed on the selected hardware. Check which
  loading, evaluation or saving operations are included before comparing times.

The optional variations introduce accumulating two batches before each update,
then a learning rate that rises gradually and decreases. Keep the other settings
fixed. At an equal number of updates, accumulation can consume more tokens, so
those two experiments do not necessarily use an equal amount of training data.

A compatible saved training state can continue with its weights, optimizer and
recorded progress. Increase the total budget beyond the saved work before
choosing **Continue training**. Changing the graph or tokenizer starts a new
experiment instead of continuing the same calculation.

For a larger experiment, see [TinyStories pretraining](reference-pretraining.md).
