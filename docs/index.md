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

The chapter workshops include these comparisons:

- [Prediction and generation](sampling.md), chapters **5/7**: inspect next-token
  probabilities, change sampling settings and compare saved continuations.
- [Context and attention](context-attention.md), chapters **8/9**: compare two
  contexts and inspect real attention maps alongside model predictions.
- [Residual connections](residual-connections.md), chapters **11/14**: retrain a
  separate graph with bypass additions removed and check comparison conditions.
- [Before and after training](learning-path.md), chapter **13**: compare retained
  initial weights with the trained checkpoint using the same generation options.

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
