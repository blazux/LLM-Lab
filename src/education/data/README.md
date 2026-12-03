# Offline handwritten digits

`digits.csv.gz` contains the unmodified `digits` dataset distributed with
scikit-learn 1.9.0. It is the 1,797-image test subset of the UCI **Optical
Recognition of Handwritten Digits** dataset, attributed to E. Alpaydin and
C. Kaynak. Scikit-learn's dataset description identifies July 1998 as its date.

Each gzip-compressed CSV row contains 64 integer pixel values, in row order,
followed by one integer class label from 0 to 9. Images are 8 × 8 pixels;
pixel values range from 0 to 16. There is no header row. The file is 57,523
bytes, with SHA-256:

```text
09f66e6debdee2cd2b5ae59e0d6abbb73fc2b0e0185d2e1957e9ebb51e23aa22
```

Sources:

- Scikit-learn package path: `sklearn/datasets/data/digits.csv.gz`.
- Scikit-learn description: `sklearn/datasets/descr/digits.rst`.
- [Scikit-learn source](https://github.com/scikit-learn/scikit-learn).
- [UCI dataset](https://archive.ics.uci.edu/ml/datasets/Optical+Recognition+of+Handwritten+Digits).

The scikit-learn BSD 3-Clause notice is retained in
[SCIKIT-LEARN-LICENSE.txt](SCIKIT-LEARN-LICENSE.txt).

LLM-Lab creates its own training, validation and test splits inside this small
subset. These splits do not reproduce the original UCI train/test protocol.
Personal drawings are separate, user-provided examples. Neither this dataset nor
a short classroom run establishes performance on general handwriting.

The runtime reads this file with Python's standard `gzip` and `csv` libraries;
scikit-learn and network access are not required to load it.

## Offline language corpora

`language-names.txt` contains fictional names formed from a fixed Cartesian
product of 16 invented prefixes and 16 suffixes. `language-sentences.txt` contains
English and French sentence patterns formed from fixed lists of fictional
speakers, colours and objects. Each line is a separate document. These examples
were authored for LLM-Lab and are provided under this repository's MIT licence.
They contain no downloaded text or personal records.

The names are intended for character prediction; the sentences are intended
for controlled autocomplete and attention experiments. They do not measure
general language ability. LLM-Lab splits whole documents before fitting a
character, byte or BPE tokenizer using only the training split. No examples
join two documents or cross a split boundary. Personal text documents are
accepted separately when selected in the workshop.
