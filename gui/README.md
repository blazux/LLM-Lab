# LLM-Lab graphical interface

Build a language model, prepare its data and follow its training in the browser.
Use **Projects** for your models, **Model Tools** for saved checkpoints, and
**Learn** for guided experiments linked to
[Understanding AI](https://www.thelastserver.com/understanding-ai/).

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

## Find your way around

| Menu | What you can do |
| --- | --- |
| **Projects** | Create or reopen a model project and work through Model, Dataset, Training and Run. |
| **Model Tools** | Select a saved checkpoint for Playground, Export & Push, or Merge LoRA. Available operations depend on its format; see the [capability matrix](../docs/capabilities.md). |
| **Learn** | Explore prediction and generation, small-model learning, context and attention, and residual connections. Sampling and attention experiments require a recorded checkpoint. |

## Create a project

1. In **Projects**, select **New Project**, enter a name and choose **Pretrain**.
   SFT and RLHF are marked experimental.
2. In **Model**, choose an architecture template or edit the visual graph.
   Read its tokenizer vocabulary and validate the graph. Templates configure a
   model with random weights; they do not download a pretrained checkpoint.
3. In **Dataset**, select your text sources and held-out validation data.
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

## Keep your projects and results

Projects are saved on the Lab server, including their graph and settings.
Another browser connected to the same installation sees the same saved
projects. Keep the server's data directory and the referenced tokenizer, data
and checkpoint files across upgrades. Paths refer to the server or container,
not to the computer running your browser.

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
