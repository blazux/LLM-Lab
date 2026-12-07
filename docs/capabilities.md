# Capabilities and limitations

LLM-Lab provides a **44-chapter curriculum** and a separate **Projects** workflow.
Graph connections define executable computation; runs keep their configuration,
measurements and checkpoints. Modern templates and policy optimization in
Projects remain experimental. This is a development version, with the scope
described below.

## Curriculum

Chapters 1–20 cover classification, language modeling, explicit transformers,
pretraining and dense inference. Chapters 21–33 add reference implementations of
expert routing, recurrence, compressed and shared caches, selected-block
attention, Muon, multi-token prediction and greedy speculative decoding.
Chapters 34–37 provide versioned architecture references and reduced executable
constructions. Chapters 38–44 provide SFT, LoRA, uniform packed four-bit
adaptation, DPO, arithmetic GRPO, distillation and standalone export.

Chapter 5 introduces generation, chapter 7 studies tokenization without
training, chapters 8/9 inspect context and attention, and chapter 13 inspects
initial and trained model states. Saved language models also open in Model
Tools for generation, additional sampling controls and saved-result replay. These calculations use the
configuration and tokenizer recorded with the model.

The post-training path uses float32 and one batch per update. Four-bit bases
are dequantized for floating-point multiplication; this is not an NF4 or fused
four-bit implementation. Speculative verification compares its generated tokens
with an independently executed greedy target. Timing and storage observations
describe the measured configuration and scope. See the [chapter guide](chapters.md).

## Projects workflows

| Feature | Scope |
| --- | --- |
| Dense visual graph, raw-text pretraining, checkpoint stop/resume | Core learning workflow |
| Durable run history, language CE/perplexity, checkpoint generation/export tools | Core learning workflow |
| A/B comparison | Checks data, tokenizer, initialization, budgets, training settings and runtime; missing measurements remain unknown |
| Local export and optional private Hub sharing | Explicit user actions; custom exports include executable model code |
| Modern text backbones, MoE, recurrent/sparse attention | Experimental |
| SFT / PPO / DPO / GRPO, MAXIS, full-model compilation | Experimental |
| Visual training-workflow graph, multimodal training | Not provided by the current workshop |

Small synthetic exercises demonstrate computation and learning of patterns.
They do not establish pretrained-model quality or performance at billion-parameter
scale. A graph that computes and differentiates can still learn poorly.

## Architecture templates

Templates initialize random weights and scale dimensions for local exploration.
They do not download the corresponding pretrained model or reproduce its complete
training recipe. The [template guide](architecture-templates.md) explains sizing;
[modern architectures](modern-architectures.md) describes the experimental layers.

| Templates | Architectural scope |
| --- | --- |
| `llama3`, `gemma1`, `qwen25` | Scaled dense causal decoders |
| `qwen35_dense`, `qwen35_moe` | Experimental hybrid text backbones |
| `llama4_scout`, `llama4_maverick` | Experimental text backbones with routed FFNs |
| `gemma4_e2b`, `gemma4_e4b`, `gemma4_31b`, `gemma4_moe` | Experimental text backbones with explicit local/global and per-layer connections |
| `qwen4_preview` | Experimental Qwen3.8-Flash-Next text architecture |

Modern bricks adapt the pinned Transformers **5.20.1** implementations. Their
configuration and model modules are installed dependencies; constructing a
template does not fetch remote executable code. The relevant primary references
include:

- [Gemma 4](https://huggingface.co/docs/transformers/model_doc/gemma4): local/global
  attention and per-layer embeddings.
- [Llama 4](https://huggingface.co/docs/transformers/model_doc/llama4): text backbones,
  expert routing and RoPE/NoPE conventions.
- [Qwen 3.5](https://huggingface.co/docs/transformers/model_doc/qwen3_5): hybrid
  DeltaNet/attention layers and routed/shared FFNs.
- [Qwen3.8-Flash-Next](https://github.com/QwenLM/Qwen3.8-Flash-Next): the source of
  the template explicitly named Qwen4 **preview**.

Image/audio towers, MTP training heads and full published model sizes are outside
these templates. The QSA indexer KL auxiliary objective is an experimental Lab
training option; it does not reproduce the authors' complete training objective.

## Execution and measurement

Dense Self-Attention offers **Auto** (PyTorch SDPA dispatch) and **Math reference**.
Auto may choose a fused kernel only for compatible shapes, precision and masks.
The profiling tools record the operator actually dispatched. A setting alone does
not guarantee a particular kernel or speedup.

Modern reference attention uses eager execution. Reference recurrent and causal
convolution fallbacks remain available without optional accelerators, with
substantial performance limits. Optional FLA and causal-convolution packages are
not installed as part of the default environment. Compilation is optional.

Projects graph generation currently recomputes the prefix; it does not implement
an optimized hybrid KV cache or asynchronous n-gram offload. Weights normally
reside on the selected device. Assembly exports support unpadded sequences and
require their declared dependency versions and `trust_remote_code=True`.

The trainer separates token-weighted language cross-entropy from auxiliary
objectives. Language perplexity is its exponential. Compare metrics only with
the same tokenizer, held-out data and metric definition. Historical runs can
retain an older, approximate definition; see the [migration notes](../CHANGELOG.md).

## Run your own checks

```bash
python scripts/qualify_architectures.py --device cpu --output /tmp/qualification-cpu.json
python scripts/qualify_architectures.py --device cuda --output /tmp/qualification-gpu.json
python scripts/profile_training.py --family llama3 --output /tmp/profile-dense.json
python scripts/profile_training.py --family qwen4_preview --output /tmp/profile-hybrid.json
python scripts/profile_training.py --family llama3 --compile-ffn --output /tmp/profile-compiled.json
```

Qualification checks construction, differentiation, optimizer replay and export
reload using short synthetic inputs. Profiling compares microbatches at a fixed
effective batch, performs warmup, synchronizes timed GPU work and records peak
allocation. Its timed region excludes data loading, validation and checkpoint I/O.
These results are different from the guided interface's mean training-loop rate,
which includes validation and checkpoint overhead. Keep hardware, precision,
shape and measurement scope alongside any results you compare.
