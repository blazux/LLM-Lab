# 🧪 LLM-Lab

> **Development version.** The curriculum and experimental model workflows
> continue to evolve. See the [capability guide](docs/capabilities.md) for their scope.

**1.0.0-rc.1 — development snapshot.** Build, train and inspect small language models
locally. Source code is available under the [MIT license](LICENSE).

<p align="center">
  <img src="assets/science.jpg" alt="LLM-Lab logo" width="200">
</p>

LLM-Lab is a visual workshop for learning to build and train neural networks.
The **Curriculum** starts with four chapters on multilayer perceptrons: assemble
a network on an empty canvas, train on MNIST handwritten digits, try drawings,
and inspect weights, activations and gradients. Chapters 1–4 use classic MNIST.
Each chapter introduces a concept, provides a guided experiment and explains
its observations, followed by a conclusion and optional variations.
Data stay in the backend; the image inspector loads examples on demand.
Chapters **5–11** continue with character prediction, embeddings, character/byte/BPE
tokenizers, decomposed attention, multiple heads, learned positions and manually
assembled transformers. Train the graph, inspect its calculations and generate
text from its saved checkpoint. Instructions and workshop controls are available
in French and English. Chapters **12–20** add corpus preparation, budgeted
pretraining and comparisons, SwiGLU gates, RoPE, K/V head sharing, attention
windows, a real KV cache and hardware profiling. Chapters **21–33** add MoE,
recurrent and hybrid blocks, compressed and shared caches, sparse attention,
Muon, multi-token prediction and measured speculative decoding. Chapters
**34–37** examine versioned model references and reduced constructions;
**38–44** cover SFT, LoRA, four-bit adaptation, DPO, GRPO, distillation,
standalone export and a personal project. See the
[chapter guide](docs/chapters.md) for the 44-chapter curriculum.

**Projects** and **Model Tools** provide additional language-model workflows
and saved checkpoint tools. **Profile** contains local progress, achievements
and an optional Hugging Face connection. See the [interface guide](docs/interface.md).
The [capability guide](docs/capabilities.md) distinguishes the dense pretraining workflow from experimental architecture and post-training options.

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
**http://127.0.0.1:5174**. Keep the terminal open. Device selection defaults to
CUDA when a working NVIDIA GPU is detected, otherwise CPU. Choose an explicit
installation device with `LLMLAB_DEVICE=cpu` or `LLMLAB_DEVICE=cuda`.

See [installation](docs/installation.md) for environment checks, ports, containers
and optional accelerators. The checked-out source and locally built images use
the current code; an older published image may not contain the same features.

## Build a custom model

From **Projects**, choose **New Project**, create a **Pretrain** project and
choose an architecture template or a blank canvas. Follow
**Model → Dataset → Training → Run**:

1. Connect operations in the [visual workshop](docs/visual-workshop.md), inspect
   tensor dimensions and parameters, then test forward and backward computation.
2. Select [training and validation documents](docs/datasets.md). Read the
   tokenizer's actual vocabulary before training.
3. Set the optimizer-update budget, batch, accumulation and evaluation frequency.
4. Start a new run. Stop and resume saved checkpoints, inspect curves and compare
   generations using the checkpoint's own configuration.

Moving a layer changes the drawing; changing a connection changes the
computation. A valid graph can still learn poorly. Changing the graph or
vocabulary starts a new experiment rather than silently replacing a saved model.

The [graphical first-run guide](docs/first-run.md) explains the complete workflow.
The [architecture templates](docs/architecture-templates.md) are editable,
scaled educational models initialized with random weights. Modern hybrid and
MoE templates, SFT and policy optimization remain experimental; see
[architecture scope](docs/modern-architectures.md) before using them.

For an experimental bilingual hybrid model, see [the small Qwen4-preview
example](docs/qwen4-small-model.md). It prepares a 204.6M-parameter text model
with a shared English/French tokenizer and a bounded training recipe.

## Study language models in the curriculum

The chapters add concepts gradually and keep the experiment beside its tools:

- **1–4 — numerical learning:** build an MNIST recognizer, follow weight updates,
  add labeled drawings, then compare generalization with dropout.
- **5 — prediction and generation:** train a character model, read next-token
  probabilities and vary temperature. See [sampling](docs/sampling.md).
- **7 — tokenization:** compare character, byte and BPE pieces and reconstruct
  the text. This chapter does not train a model or generate a continuation.
- **8–10 — attention and transformers:** inspect the entered text, readable
  positions, attention heads and residual paths. See
  [context and attention](docs/context-attention.md) and
  [residual connections](docs/residual-connections.md).
- **13–14 — budgets and comparisons:** follow a 20-update experiment, inspect the
  same text before and after training, then compare one controlled change.
  See [learning from text](docs/learning-path.md).

Optional variations follow each chapter's conclusion. Saved language models
can also be opened in **Model Tools** for generation, additional sampling controls and saved-result replay.

Choose the data, construction, device, budget and seed before starting. Opening
an exercise does not start training or inference. Recorded attempts and model
calculations remain available after reloading the page.

Small synthetic exercises measure learning on the selected patterns. They do
not establish general language competence or guarantee an architecture ranking.
For a larger corpus, see the [TinyStories pretraining tutorial](docs/reference-pretraining.md).

## Run a saved recipe

The noninteractive CLI can validate, train, stop, resume, generate and export a
model from a TOML recipe:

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

Projects are saved by the Lab server in its configured data directory. Browsers
connected to the same installation can open the same project links. Existing
browser projects are imported on the first successful connection; a project
already saved on the server takes precedence over an old browser copy.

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
