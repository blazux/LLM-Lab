# LLM-Lab graphical interface

Build a language model, prepare its data and follow its training in the browser.
Use **Curriculum** for chapter workshops, **Projects** for additional model
workflows, and **Model Tools** for saved checkpoints. **Profile** contains local
progress, achievements and an optional Hugging Face connection. The interface
defaults to French; the language selector is available in every section. See the
[bilingual interface guide](../docs/interface.md).

## Start locally

Follow the [installation guide](../docs/installation.md) for Python, Node and
CPU/CUDA requirements. From the repository root:

```bash
bash gui/start.sh
```

Open **http://127.0.0.1:5174** and keep the terminal open. The launcher installs
both model and API dependencies, starts or reuses the API on port **8000**, then
starts the frontend. `Ctrl+C` stops the servers it started. Use
`LLMLAB_DEVICE=cpu` or `LLMLAB_DEVICE=cuda` before the command to select the
installation explicitly. Port and environment overrides are documented in the
[installation guide](../docs/installation.md#start-the-interface).

Opening the interface or a learning path does not start training. Run controls
start the work explicitly.

## Interface sections

| Menu | What you can do |
| --- | --- |
| **Curriculum** | Follow 44 chapters from MNIST recognition to modern text-model mechanisms. Each chapter provides a concept, guided experiment, explained results and optional variations. Chapter 7 studies tokenization without training. |
| **Projects** | Reopen saved curriculum projects or prepare an independent LLM project through Model, Dataset, Training and Run. |
| **Model Tools** | Select a saved checkpoint for Playground, Export & Push, or Merge LoRA. Select Curriculum or LLM projects to use the appropriate checkpoint format. See the [capability matrix](../docs/capabilities.md). |
| **Profile** | View local progress and achievements; connect or remove an optional Hugging Face account for this installation. |

## Create a project

1. In **Projects**, select **New Project**, enter a name and choose **Pretrain**.
   SFT and RLHF are marked experimental.
2. In **Model**, choose an architecture template or edit the visual graph.
   Read its tokenizer vocabulary and validate the graph. Templates configure a
   model with random weights; they do not download a pretrained checkpoint.
3. In **Dataset**, select the text sources and held-out validation data.
   Review the dataset's license and download requirements.
4. In **Training**, set the batch size, learning rate and update budget.
   Check the token budget before starting.
5. In **Run**, start when ready. Follow recorded metrics and logs, stop a run,
   or resume an available checkpoint. A few updates verify the workflow; use
   validation data and generated samples to assess what the model has learned.
6. Open **Model Tools** to try the checkpoint in **Playground** or export it.
   A local export writes files on the Lab server. Publishing to the Hub requires
   the separate **Push to Hub** action.

The [first-run guide](../docs/first-run.md) walks through these steps. The
[visual workshop guide](../docs/visual-workshop.md) explains graph connections,
repeated blocks and layer settings.

## Projects and results

Projects are saved on the Lab server, including their graph and settings.
Another browser connected to the same installation sees the same saved
projects. Keep the server's data directory and the referenced tokenizer, data
and checkpoint files across upgrades. Paths refer to the server or container,
not to the computer running the browser.

The **Run** view restores recorded history; **Model Tools** can filter
checkpoints by recorded run. See [recorded runs](../docs/minimal-pretraining.md#recorded-runs-in-the-interface)
for storage and resume details, and [project storage](../docs/installation.md#projects-and-browser-access)
for migration, backups and save conflicts.

## Guides

- [Datasets and validation splits](../docs/datasets.md)
- [Small-model learning](../docs/learning-path.md)
- [Sampling and token-by-token generation](../docs/sampling.md)
- [Context and attention](../docs/context-attention.md)
- [Residual connections](../docs/residual-connections.md)
- [Supported and experimental capabilities](../docs/capabilities.md)

## Frontend development

After installing the runtime and frontend dependencies:

```bash
npm --prefix gui/frontend test
npm --prefix gui/frontend run build
```

The frontend uses React, TypeScript and Vite. The FastAPI backend exposes its
interactive API reference at **http://127.0.0.1:8000/docs** while running.
