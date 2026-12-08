# 🧪 LLM-Lab

**Learn how neural networks work by building and experimenting with them.**

<p align="center">
  <img src="assets/image.png" alt="LLM-Lab logo" width="200">
</p>

LLM-Lab is a local learning and experimentation environment for neural networks
and language models. Its **44-chapter curriculum** progresses from a first
network that recognizes handwritten digits to modern transformer architectures.
Build models, train them on real data, inspect their calculations and explore
how changes to the network, data or training affect the results.

The interface and chapter instructions are available in **French and English**.
Training runs on the Lab server, with **CPU or compatible NVIDIA GPU** execution.
Projects, measurements and saved model states remain available for further experiments.

**1.0.0-rc.1 — development snapshot.** Source code is available under the
[MIT license](LICENSE). See the [capability guide](docs/capabilities.md) for
supported workflows and experimental features.

## Learn through experiments

**Curriculum** is the starting point. Each chapter introduces one central concept
and follows the same sequence:

1. **Understand:** a concrete problem, a clear explanation and a diagram of the
   mechanism being studied.
2. **Experiment:** a guided procedure using the model, data and settings relevant
   to that concept.
3. **Observe:** calculated values and visualizations, with explanations of what
   they show, how to interpret them and signs of a problem.
4. **Explore:** a conclusion followed by optional variations, such as changing
   layer sizes, the optimizer or the amount of context a model can read.

The experiments execute real computations. Inspect inputs, weights, gradients,
attention or predictions as these concepts are introduced. A gradient indicates
how a weight affects the error and guides its adjustment during training.
Change one factor and compare the results with the guided experiment.

## From a first network to modern language models

| Chapters | Main subjects |
| --- | --- |
| **1–4 · Learning foundations** | Recognize classic MNIST handwritten digits with a multilayer perceptron (MLP), a network of connected layers. Follow weight updates, build a dataset and study performance on new images. |
| **5–11 · Language and transformers** | Predict the next piece of text, represent text as tokens, learn their numerical representations and assemble attention and transformer blocks. |
| **12–20 · Training and execution** | Prepare text collections, set training budgets, compare experiments, study transformer variants and measure execution time and memory use. |
| **21–33 · Advanced mechanisms** | Route work to selected networks in a mixture of experts (MoE), study recurrent memory including Gated DeltaNet, select which positions receive attention, and predict several future tokens. |
| **34–37 · Model families** | Explore reduced constructions based on GPT, Llama, Gemma and Qwen architecture references. |
| **38–44 · Adaptation and projects** | Adapt models with example responses, preferences and rewards; learn from another model’s predictions through distillation; export a model and build a final project. |

Start chapter 1 by assembling an MNIST recognizer, training it and drawing digits
to test its predictions. Chapter 2 then examines how training changes its weights.
Later chapters add concepts gradually, with their own experiments and observation tools.
See the [chapter guide](docs/chapters.md) for the full progression.

The guided exercises use small models and datasets. Architecture templates use
reduced dimensions and random initial weights; they do not load published
pretrained models. Results describe the experiment that was run and do
not establish the quality or performance of a full-size model.

## Continue with independent experiments

- **Projects** reopens saved chapter projects and provides an independent
  language-model workshop. Choose the architecture, data and training settings,
  then examine the recorded results.
- **Model Tools** opens saved language models for generation, inspection and
  supported exports. Additional project tools include optional Hugging Face
  publication and merging trained adapters into a base model.
- **Profile** contains local progress, achievements and an optional Hugging Face
  connection. See the [interface guide](docs/interface.md) for storage and
  connection details.

Modern architecture templates and advanced model-adaptation workflows remain
experimental. The [capability guide](docs/capabilities.md) describes their scope.

## Start the interface

Use Linux with Python 3.11–3.13, Node 20+, Git, curl and Python venv support.
CUDA additionally requires a compatible NVIDIA GPU and driver. The launcher
installs the constrained Python dependencies and the frontend dependencies.

```bash
git clone https://github.com/blazux/LLM-Lab.git
cd LLM-Lab
bash gui/start.sh
```

Open the GUI address printed by the launcher, normally
**http://127.0.0.1:5174**. Keep the terminal open. The launcher installs CUDA
support when an NVIDIA GPU is detected, otherwise CPU support. Choose the
installation explicitly with `LLMLAB_DEVICE=cpu` or `LLMLAB_DEVICE=cuda`.
Each experiment has its own device setting.

See [installation](docs/installation.md) for environment checks, ports, containers
and optional accelerators. The checked-out source and locally built images use
the current code; an older published image may not contain the same features.

## Set up an independent experiment

From **Projects**, choose **New Project**, create a **Pretrain** project and
choose an architecture template or a blank canvas. Follow
**Model → Dataset → Training → Run**:

1. Connect layers and operations in the [visual workshop](docs/visual-workshop.md).
   Check their dimensions and test the model's calculations.
2. Select [training and validation documents](docs/datasets.md). Validation uses
   separate text to measure progress. Inspect how the tokenizer divides text into
   pieces called tokens and read its vocabulary.
3. Choose the training settings and the number of weight updates to run.
4. Start training, inspect the curves and generate text from a saved model.
   Saved checkpoints retain the state needed to stop and resume training.

Moving a layer changes the drawing; changing a connection changes the
computation. A valid graph can still learn poorly. Changing the graph or
vocabulary starts a new experiment rather than silently replacing a saved model.

The [graphical first-run guide](docs/first-run.md) explains the complete workflow.
See [architecture templates](docs/architecture-templates.md) for editable starting
models and [modern architectures](docs/modern-architectures.md) for their scope.
The [TinyStories tutorial](docs/reference-pretraining.md) and
[bilingual Qwen4-preview example](docs/qwen4-small-model.md) provide larger
pretraining experiments with explicit data and training budgets.

## Run a saved recipe

For repeatable experiments, the command-line interface can validate, train,
stop, resume, generate and export a model using a TOML configuration file:

```bash
python src/cli.py validate recipes/small-model-learning.toml --check-data
python src/cli.py run recipes/small-model-learning.toml --output-dir outputs/my-first-model
python src/cli.py status outputs/my-first-model
python src/cli.py generate outputs/my-first-model --prompt "Ada finds"
```

Activate the installed Python environment first, or replace `python` with
`.venv/bin/python`. This supplied recipe uses CPU by default; edit its
`experiment.device` to `cuda` for a compatible CUDA runtime. The GUI offers its
own visible device selector. Use a new output directory for each new run.

See [recipes and CLI commands](docs/experiments.md) for exact resume, extensions,
artifact contents and export verification.

## Saved projects, runs and exports

Chapter work and curriculum progress are saved automatically on the Lab server,
including construction, data choices and training settings. Reopening a chapter
restores its saved work and recorded experiments. A browser recovery copy keeps
pending edits available if the server is temporarily unreachable. Restoring a
model or report does not restart training or generation.

Browsers connected to the same installation share its saved projects and progress.
Independent projects previously kept in the browser are imported on the first
successful connection; an existing server project takes precedence over that
legacy copy. See the [interface guide](docs/interface.md) for storage details.

The API stores its registry in `data/runs.sqlite3` and its default outputs under
`data/runs/<run-id>/`. Set `LLMLAB_DATA_DIR` before startup to choose another
location. In Docker, persist `/app/data`. Back up the complete data directory,
including project storage and the run registry, together with any checkpoint
and tokenizer folders stored elsewhere. CLI recipes write to the directory
specified with `--output-dir`.

**Model Tools** loads recorded checkpoints for generation and export. A local
export contains the weights, tokenizer, configuration and standalone model code.
Custom exports require `trust_remote_code=True`; review that code before loading
an unfamiliar package. Publishing to the Hugging Face Hub is an explicit action,
with private repositories selected by default.

The source license does not replace dataset or model-license requirements.
Review the dataset license and choose the exported model's license before sharing.

## Documentation and checks

Start at the [documentation index](docs/index.md). The
[changelog](CHANGELOG.md) includes checkpoint and runtime migration guidance.

With the development dependencies installed in the same environment:

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
python tests/smoke_test.py
python tests/export_fidelity_test.py
npm --prefix gui/frontend ci
npm --prefix gui/frontend test
npm --prefix gui/frontend run build
```

The fixtures use local data and tokenizers. CUDA checks use
`LLMLAB_TEST_DEVICE=cuda` and require an accessible compatible GPU. The
[capability guide](docs/capabilities.md) includes reproducible architecture and
profiling commands; timings depend on the device, shape, precision and protocol.
