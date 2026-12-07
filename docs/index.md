# LLM-Lab documentation

Start with [installation](installation.md), then choose a guided experiment or
build a custom model. The [capability guide](capabilities.md) describes the current
release candidate and the scope of experimental features. Read the
[changelog](../CHANGELOG.md) before upgrading an existing environment or checkpoint.

## Learning curriculum

Start with the [first four chapters](chapters.md): build a multilayer perceptron,
observe learning, add personal examples, and compare training with held-out data.
The workshop opens from **Curriculum** and supports French and English.

## Language-model experiments in the curriculum

Each chapter provides a guided experiment and optional variations:

- [Prediction and generation](sampling.md), chapter **5**: inspect next-token
  probabilities and compare temperature settings. Chapter **7** separately
  studies tokenization and text reconstruction without training.
- [Context and attention](context-attention.md), chapters **8/9**: change the
  entered text and inspect attention maps alongside model predictions.
- [Residual connections](residual-connections.md), chapters **10/11/14**: follow
  the bypass path and compare a separate construction when studying its effect.
- [Learning from text](learning-path.md), chapter **13**: set a 20-update budget
  and inspect the same text with the initial and trained model states.

Generation and inspection use a saved language model from the chapter workshops.
**Projects** contains additional model workflows; **Model Tools** provides
checkpoint generation and export according to the supported checkpoint format.

## Build and train a model

- [First graphical experiment](first-run.md): from model selection to a saved
  checkpoint, generation and local export.
- [Visual assembly workshop](visual-workshop.md): layers, connections, dimensions,
  forward/backward checks and graph editing.
- [Architecture templates](architecture-templates.md): dense families, size presets
  and explicit global/local changes.
- [Choose training data](datasets.md): language and goal, bounded document samples, stage-specific formats and held-out
  validation.
- [Modern architecture templates](modern-architectures.md): experimental hybrid,
  recurrent, sparse and MoE text backbones.

## Recipes, persistence and exports

- [Recipe CLI](experiments.md): validate, train, stop, resume, extend and export a
  saved experiment.
- [Minimal pretraining lifecycle](minimal-pretraining.md): an offline example with
  tiny local data, checkpoint semantics and recorded GUI runs.
- [Train on TinyStories](reference-pretraining.md): a pinned public corpus, a larger
  recipe and before/after evaluation.

## Advanced training reference

The [complete training guide](full-guide.md) covers model configuration, SFT,
LoRA and policy-optimization entry points. SFT and RLHF remain experimental;
read the capability guide before choosing them for a project.

For reproducible environment and container commands, use the installation guide.
Report errors with the version, device, relevant settings and a short reproduction;
remove credentials and private dataset content from shared logs.
