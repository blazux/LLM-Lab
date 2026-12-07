# Choose training data

Choose the training stage before choosing a dataset:

| Stage | Input | What the model learns from it |
| --- | --- | --- |
| Pretraining | Plain text documents | Next-token prediction in the corpus's languages, styles and topics. |
| SFT | Conversation or instruction demonstrations | How an existing model should respond to instructions. |
| DPO | A prompt with a chosen and a rejected response | A preference between two responses, relative to a reference model. |
| PPO / GRPO | Prompts | Responses are generated during training and scored by the configured reward model. |

SFT and reinforcement learning need a trained policy checkpoint. They do not
replace learning language from scratch. Select examples in your target language;
a reward model used for French prompts must also evaluate French appropriately.

## Curriculum: classic MNIST

Chapters 1–4 use MNIST handwritten digits. Each grayscale image has 28 × 28
pixels and a digit label from 0 to 9. The network receives 784 pixel values and
produces ten output scores. Raw pixels range from 0 to 255; unit scaling divides
them by 255 to obtain values between 0 and 1.

The official archives are downloaded on first use and cached locally. Of the
60,000 official training images, 54,000 are used to learn and 6,000 to follow
progress in validation. The 10,000 official test images remain separate.
Training runs on the server. Image previews load the requested examples rather
than sending the full dataset to the browser.

Small shifts, rotations and resizing are applied to training images. Validation,
test and drawn predictions do not receive these random variations. A drawing is
sent as drawn, without automatic cropping or centering, and receives the saved
model's normalization. These treatments help expose different handwriting;
they do not guarantee that every drawing will be recognized.

Chapter 3 adds personal drawings with an explicit digit label and a chosen
training, validation or test group. Keep copies of one drawing in the same
group, and use other drawings to measure recognition of new examples.

Fashion-MNIST and the older 8 × 8 digits dataset remain readable for existing
projects and saved results. They are not offered as extensions of chapters 1–4.
Their preprocessing must stay with their original saved models.

Source: [MNIST dataset reference](https://keras.io/api/datasets/mnist/).
Image attribution is in the
[image notice](../gui/frontend/public/images/education/NOTICE.md).

## Pretraining: choose a language and a goal

Open **Projects → your project → Dataset**. The pretraining guide filters by
**Corpus language**, then offers a **Learning goal**. Changing either selector
only changes the description; it does not replace configured sources.

| Goal | Corpus and configuration | Language | Main limitation |
| --- | --- | --- | --- |
| First small-model experiment | [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), `train`, column `text` | English | Short synthetic stories have narrow vocabulary and topics; they do not teach a general assistant. |
| Broader educational web text | [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), `sample-10BT`, `train`, `text` | English | Educational classifier scores are a proxy. Web noise and content errors remain. |
| French text | [FineWeb2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2), `fra_Latn`, `train`, `text` | French | General filtered web pages, with varied styles and content quality. |
| Synthetic educational material | [SmolLM-Corpus / Cosmopedia v2](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus), `cosmopedia-v2`, `train`, `text` | English | Generated articles and textbooks can repeat patterns and factual errors. |
| Mathematical text | [OpenWebMath](https://huggingface.co/datasets/open-web-math/open-web-math), `train`, `text` | Mainly English | Mathematical web documents are not verified worked solutions. |

The guide shows each dataset's source card, published size and license.
TinyStories declares CDLA-Sharing 1.0; the other pretraining entries declare
ODC-By 1.0 at the dataset level. Individual web documents can have their own
content terms. Check attribution and redistribution requirements on the linked
cards before sharing data or a trained model.

### Apply a bounded sample

1. Choose **2,000 · pipeline check**, **40,000 · initial experiment**, or
   **200,000 · larger sample**. These limits count source rows before text
   extraction, including empty rows that tokenization later skips.
2. Select **Use … — replace data sources** to replace the training and validation
   lists with the selected corpus and ranges. The preset pins an immutable Hub
   commit. All source options remain editable.
3. For a mixture, apply the first corpus, select the next one, and choose
   **Add … to mixture**. Its training and validation sources are added to the
   existing lists. This can combine FineWeb-Edu English with FineWeb2 French.
4. Set **Document sampling weight** in each source's options. Equal weights
   mean equal document sampling probabilities, not equal token counts. A long
   web page contributes more tokens than a short document. A finite mixture
   stops when one source is exhausted, then the trainer starts another pass.
5. Use **Add custom dataset** for another Hub corpus or a local file. Clearing
   **Take documents (optional)** explicitly removes the row cap.

A document cap and an update budget are separate. The trainer repeats finite
streams until **Max steps** is reached. Repeated passes may encourage
memorization. Streaming still transfers and caches data: reading a bounded
number of rows can fetch a larger underlying shard.

**Apply short test training settings** configures 1,000 optimizer updates,
batch size 1, accumulation 4, 100 warmup updates, and evaluation every 100 updates
on up to 20 batches. It does not change the model, tokenizer or source selection.
With sequence length 512, the nominal budget is
`1000 × 1 × 4 × (512 − 1) = 2,044,000` predicted tokens. This tests the training
pipeline; it does not guarantee fluent text. Check the model's memory estimate
and token budget in **Training**, then launch explicitly from **Run**.

For small models, vocabulary size matters: the embedding and output layers can
consume a large part of the parameter budget. A French–English run needs a
tokenizer that covers both languages efficiently. Keep the same tokenizer when
comparing prediction errors across runs.

### Understand the validation sources

- TinyStories uses 512 documents from its native `validation` split.
- FineWeb2 French uses 512 documents from its native `test` split as validation.
  Those selected rows are therefore not an independent final benchmark.
- Other presets reserve the first 512 rows of the selected training source for
  validation and start training at row 512. This is a deterministic diagnostic,
  not a random or necessarily representative sample.
- The loader rejects overlapping row ranges of the same named source and split.
  This does not detect duplicate text across rows, splits, aliases or corpora.
- Without separate validation sources, the legacy fallback reserves 10% of
  packed sequences. A long document can contribute to both training and
  validation. Separate documents provide a stronger check.

If training loss falls while validation loss stalls or rises, inspect
memorization, the amount of unique data, and differences between the two source
distributions. Compare loss and perplexity only with the same tokenizer, corpus
and evaluation procedure.

## SFT and preference or reward training

These stages have separate suggestions and formats. The current suggestions
are English; custom sources can supply another language using the same schema.

| Stage | Suggested source | Split / schema | License |
| --- | --- | --- | --- |
| SFT | [Smol-SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) | `default`, `train`; `messages` with `role` and `content` | Apache 2.0 |
| SFT | [UltraChat 200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) | `default`, `train_sft`; `messages` | MIT |
| DPO | [Anthropic HH-RLHF](https://huggingface.co/datasets/Anthropic/hh-rlhf) | `train`; full conversation strings in `chosen` and `rejected` | MIT |
| PPO / GRPO | [UltraChat prompts](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) | `default`, `train_gen`; nonempty `prompt` strings | MIT |

Choose a suggestion, read its format and limits, then select
**Use … — replace data sources** or **Add … to sources**. The editor keeps the
Hub dataset name, subset, split and sampling weights available. Set **Max steps**
in **Training** to bound the run. These stage loaders do not apply the
pretraining document caps, local-file controls or pinned revisions.

For custom SFT data, supported formats include `messages`, ShareGPT
`conversations`, Alpaca `instruction`/`input`/`output`, and string
`prompt`/`completion` pairs. The chat template formats the messages and the loss
uses assistant tokens.

For custom DPO data, use string `prompt`, `chosen` and `rejected` fields, or the
full HH conversation-string format. Lists of role/content messages in
`chosen`/`rejected` need conversion first. Plain conversation demonstrations do
not provide preference judgments.

For PPO and GRPO, use nonempty prompt strings matching the behavior you want to
score. The generated responses are evaluated by your reward model; a high reward
is not an independent guarantee that the response is correct or useful.

## Custom pretraining files

Each pretraining source supports `name`, `subset`, `split`, `revision`,
`text_field`, `data_files`, `skip`, `take`, and `weight`. Ranges apply before
text extraction and tokenization. Nonempty text must be a string. Missing sources
or columns fail explicitly. Documents are EOS-terminated and packed into
sequences.

For JSONL use `name: "json"`, `data_files: "/absolute/path/corpus.jsonl"`,
and `text_field: "text"`. Builders `text` and `parquet` are also supported.
Plain text uses one document per line. Files must be accessible to the training
process. Keep the held-out files or ranges distinct from training data.

Keep dataset IDs, revisions, configurations, ranges, licenses, tokenizer and
training settings with a shared model. The run saves its training configuration;
changing source identity, order or ranges can change the stream and checkpoint
resume behavior.

## Extend a capped pretraining run

An explicit `additional_steps` extension may increase (or remove) `take` for a
single training source. Its dataset ID, revision, subset, split, skip, text
column, files and weight must stay identical; validation also stays unchanged.
The checkpoint's weights, optimizer and current-pass data cursor are retained,
and a new warmup/decay phase begins at the checkpoint step. Earlier completed
passes cannot be undone. This is a continued experiment with a larger available
corpus, not an exact reproduction of the original capped training plan.
Changing source identity/order, shrinking the cap or changing mixtures still
requires a separate training setup. A normal resume without `additional_steps`
continues to require exactly the saved data configuration.
