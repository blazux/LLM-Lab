import type { Localized } from './curriculum'

export interface ArchitectureSource { title: string; url: string }
export interface ArchitectureDossier {
  id: string; chapter: number; publisher: string; model: string; variant: string; revision: string;
  configuration: Record<string, string | number | boolean>; configUrl?: string;
  sources: ArchitectureSource[]; scope: Localized; mechanisms: Localized<string[]>; limits: Localized<string[]>;
}

export const ARCHITECTURE_DOSSIERS_VERSION = '2026-12-03.1'
export const ARCHITECTURE_DOSSIERS: ArchitectureDossier[] = [
  {
    "id": "openai-gpt2-124m",
    "chapter": 34,
    "publisher": "OpenAI",
    "model": "GPT-2 124M",
    "variant": "124M",
    "revision": "9b63575ef42771a015060c964af2c3da4cf7c8ab",
    "configuration": {
      "n_vocab": 50257,
      "n_ctx": 1024,
      "n_embd": 768,
      "n_head": 12,
      "n_layer": 12
    },
    "configUrl": "https://openaipublic.blob.core.windows.net/gpt-2/models/124M/hparams.json",
    "sources": [
      {
        "title": "OpenAI reference implementation",
        "url": "https://github.com/openai/gpt-2/blob/9b63575ef42771a015060c964af2c3da4cf7c8ab/src/model.py"
      },
      {
        "title": "OpenAI 124M hyperparameters",
        "url": "https://openaipublic.blob.core.windows.net/gpt-2/models/124M/hparams.json"
      }
    ],
    "scope": {
      "fr": "Reconstruction réduite du décodeur GPT-2.",
      "en": "Reduced reconstruction of the GPT-2 decoder."
    },
    "mechanisms": {
      "fr": [
        "Positions apprises, LayerNorm avant attention et MLP, GELU, résidus."
      ],
      "en": [
        "Learned positions, LayerNorm before attention and MLP, GELU, residuals."
      ]
    },
    "limits": {
      "fr": [
        "Proposition : deux blocs de largeur 16, quatre têtes, contexte 32 et vocabulaire local V.",
        "Le moteur utilise GELU exact, tandis que le code GPT-2 utilise une approximation tanh. La tête de sortie est indépendante dans cet exercice ; les poids officiels et le tokenizer GPT-2 ne sont pas chargés."
      ],
      "en": [
        "Suggested exercise: two width-16 blocks, four heads, context 32 and local vocabulary V.",
        "The engine uses exact GELU, while GPT-2 code uses a tanh approximation. The output head is independent in this exercise; official weights and the GPT-2 tokenizer are not loaded."
      ]
    }
  },
  {
    "id": "openai--gpt-oss-20b",
    "chapter": 34,
    "publisher": "OpenAI",
    "model": "gpt-oss-20b",
    "variant": "openai/gpt-oss-20b",
    "revision": "6cee5e81ee83917806bbde320786a8fb61efebee",
    "configuration": {
      "model_type": "gpt_oss",
      "hidden_size": 2880,
      "num_hidden_layers": 24,
      "num_attention_heads": 64,
      "num_key_value_heads": 8,
      "head_dim": 64,
      "intermediate_size": 2880,
      "num_local_experts": 32,
      "num_experts_per_tok": 4,
      "vocab_size": 201088,
      "max_position_embeddings": 131072,
      "sliding_window": 128
    },
    "configUrl": "https://huggingface.co/openai/gpt-oss-20b/blob/6cee5e81ee83917806bbde320786a8fb61efebee/config.json",
    "sources": [
      {
        "title": "Official model card",
        "url": "https://huggingface.co/openai/gpt-oss-20b/blob/6cee5e81ee83917806bbde320786a8fb61efebee/README.md"
      },
      {
        "title": "Published configuration",
        "url": "https://huggingface.co/openai/gpt-oss-20b/blob/6cee5e81ee83917806bbde320786a8fb61efebee/config.json"
      },
      {
        "title": "OpenAI architecture model card",
        "url": "https://deploymentsafety.openai.com/gpt-oss/architecture"
      }
    ],
    "scope": {
      "fr": "Décodeur de texte ; exercice réduit entraîné sur le corpus choisi.",
      "en": "Text decoder; a reduced exercise trained on the selected corpus."
    },
    "mechanisms": {
      "fr": [
        "RMSNorm, MoE top-4, GQA et alternance fenêtre/globale."
      ],
      "en": [
        "RMSNorm, top-4 MoE, GQA and alternating window/global attention."
      ]
    },
    "limits": {
      "fr": [
        "Étudier ces mécanismes avec des dimensions réduites. La SwiGLU spécifique, les sinks d’attention, YaRN et MXFP4 du modèle publié ne sont pas reproduits par le graphe simplifié."
      ],
      "en": [
        "Study these mechanisms at reduced dimensions. The published model’s specialized SwiGLU, attention sinks, YaRN and MXFP4 are not reproduced by the simplified graph."
      ]
    }
  },
  {
    "id": "meta-llama--llama-3.2-1b",
    "chapter": 35,
    "publisher": "Meta",
    "model": "Llama 3.2 1B",
    "variant": "meta-llama/Llama-3.2-1B",
    "revision": "4e20de362430cd3b72f300e6b0f18e50e7166e08",
    "configuration": {
      "published_variant": "Llama-3.2-1B",
      "architecture": "autoregressive dense transformer"
    },
    "configUrl": "https://huggingface.co/meta-llama/Llama-3.2-1B/blob/4e20de362430cd3b72f300e6b0f18e50e7166e08/config.json",
    "sources": [
      {
        "title": "Official model card",
        "url": "https://huggingface.co/meta-llama/Llama-3.2-1B/blob/4e20de362430cd3b72f300e6b0f18e50e7166e08/README.md"
      },
      {
        "title": "Published configuration",
        "url": "https://huggingface.co/meta-llama/Llama-3.2-1B/blob/4e20de362430cd3b72f300e6b0f18e50e7166e08/config.json"
      },
      {
        "title": "Meta reference repository",
        "url": "https://github.com/meta-llama/llama-models/tree/0e0b8c519242d5833d8c11bffc1232b77ad7f301/models/llama3_2"
      }
    ],
    "scope": {
      "fr": "Décodeur de texte ; exercice réduit entraîné sur le corpus choisi.",
      "en": "Text decoder; a reduced exercise trained on the selected corpus."
    },
    "mechanisms": {
      "fr": [
        "Décodeur dense, RMSNorm, SwiGLU, RoPE et GQA."
      ],
      "en": [
        "Dense decoder, RMSNorm, SwiGLU, RoPE and GQA."
      ]
    },
    "limits": {
      "fr": [
        "Exercice texte réduit : largeur 16, quatre têtes Q et deux têtes K/V ; vocabulaire appris localement. Les paramètres du modèle publié ne sont pas chargés."
      ],
      "en": [
        "Reduced text exercise: width 16, four Q heads and two K/V heads; locally fitted vocabulary. Published model parameters are not loaded."
      ]
    }
  },
  {
    "id": "meta-llama--llama-4-scout-17b-16e-instruct",
    "chapter": 35,
    "publisher": "Meta",
    "model": "Llama 4 Scout 17B-16E Instruct",
    "variant": "meta-llama/Llama-4-Scout-17B-16E-Instruct",
    "revision": "92f3b1597a195b523d8d9e5700e57e4fbb8f20d3",
    "configuration": {
      "published_variant": "Scout 17B-16E Instruct",
      "experts": 16,
      "active_parameters": "17B",
      "total_parameters": "109B",
      "modalities": "text + image → text"
    },
    "configUrl": "https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E-Instruct/blob/92f3b1597a195b523d8d9e5700e57e4fbb8f20d3/config.json",
    "sources": [
      {
        "title": "Official model card",
        "url": "https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E-Instruct/blob/92f3b1597a195b523d8d9e5700e57e4fbb8f20d3/README.md"
      },
      {
        "title": "Published configuration",
        "url": "https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E-Instruct/blob/92f3b1597a195b523d8d9e5700e57e4fbb8f20d3/config.json"
      },
      {
        "title": "Meta reference model arguments",
        "url": "https://github.com/meta-llama/llama-models/blob/0e0b8c519242d5833d8c11bffc1232b77ad7f301/models/llama4/args.py"
      }
    ],
    "scope": {
      "fr": "Décodeur de texte ; exercice réduit entraîné sur le corpus choisi.",
      "en": "Text decoder; a reduced exercise trained on the selected corpus."
    },
    "mechanisms": {
      "fr": [
        "Architecture MoE publiée, 16 experts, 17B paramètres actifs et 109B au total."
      ],
      "en": [
        "Published MoE architecture, 16 experts, 17B active parameters and 109B total."
      ]
    },
    "limits": {
      "fr": [
        "L’exercice isole routage top-1 et branche partagée à petite échelle. Il exclut vision, entraînement officiel et protocole multimodal ; ce graphe ne charge pas Scout."
      ],
      "en": [
        "The exercise isolates top-1 routing and a shared branch at small scale. It excludes vision, official training and multimodal protocol; this graph does not load Scout."
      ]
    }
  },
  {
    "id": "google--gemma-4-e2b",
    "chapter": 36,
    "publisher": "Google DeepMind",
    "model": "Gemma 4 E2B",
    "variant": "google/gemma-4-E2B",
    "revision": "433813a669639fd7eaa83155828e9000ed357d53",
    "configuration": {
      "model_type": "gemma4_text",
      "hidden_size": 1536,
      "num_hidden_layers": 35,
      "num_attention_heads": 8,
      "num_key_value_heads": 1,
      "head_dim": 256,
      "intermediate_size": 6144,
      "vocab_size": 262144,
      "max_position_embeddings": 131072,
      "sliding_window": 512,
      "hidden_size_per_layer_input": 256,
      "num_kv_shared_layers": 20
    },
    "configUrl": "https://huggingface.co/google/gemma-4-E2B/blob/433813a669639fd7eaa83155828e9000ed357d53/config.json",
    "sources": [
      {
        "title": "Official model card",
        "url": "https://huggingface.co/google/gemma-4-E2B/blob/433813a669639fd7eaa83155828e9000ed357d53/README.md"
      },
      {
        "title": "Published configuration",
        "url": "https://huggingface.co/google/gemma-4-E2B/blob/433813a669639fd7eaa83155828e9000ed357d53/config.json"
      },
      {
        "title": "Google Gemma 4 model card",
        "url": "https://gemma.ai/models/gemma-4/model-card/"
      }
    ],
    "scope": {
      "fr": "Décodeur de texte ; exercice réduit entraîné sur le corpus choisi.",
      "en": "Text decoder; a reduced exercise trained on the selected corpus."
    },
    "mechanisms": {
      "fr": [
        "Décodeur texte dense, attention locale/globale, injections par couche et partage K/V décrits par la configuration."
      ],
      "en": [
        "Dense text decoder, local/global attention, per-layer inputs and K/V sharing described by the configuration."
      ]
    },
    "limits": {
      "fr": [
        "L’exercice étudie séparément une période locale/globale, une injection par couche et un partage K/V à faible largeur.",
        "Vision, audio, vocabulaire 262144, softcapping et l’ensemble des35 couches du modèle publié restent hors de ce petit graphe."
      ],
      "en": [
        "The exercise separately studies a local/global period, a per-layer injection and K/V sharing at small width.",
        "Vision, audio, vocabulary262144, softcapping and the published model’s full 35 layers are outside this small graph."
      ]
    }
  },
  {
    "id": "qwen--qwen3-0.6b",
    "chapter": 37,
    "publisher": "Qwen",
    "model": "Qwen3 0.6B",
    "variant": "Qwen/Qwen3-0.6B",
    "revision": "c1899de289a04d12100db370d81485cdf75e47ca",
    "configuration": {
      "model_type": "qwen3",
      "hidden_size": 1024,
      "num_hidden_layers": 28,
      "num_attention_heads": 16,
      "num_key_value_heads": 8,
      "head_dim": 128,
      "intermediate_size": 3072,
      "vocab_size": 151936,
      "max_position_embeddings": 40960
    },
    "configUrl": "https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/config.json",
    "sources": [
      {
        "title": "Official model card",
        "url": "https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/README.md"
      },
      {
        "title": "Published configuration",
        "url": "https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/config.json"
      }
    ],
    "scope": {
      "fr": "Décodeur de texte ; exercice réduit entraîné sur le corpus choisi.",
      "en": "Text decoder; a reduced exercise trained on the selected corpus."
    },
    "mechanisms": {
      "fr": [
        "Décodeur dense, RMSNorm, SwiGLU, GQA et RoPE."
      ],
      "en": [
        "Dense decoder, RMSNorm, SwiGLU, GQA and RoPE."
      ]
    },
    "limits": {
      "fr": [
        "Exercice réduit avec vocabulaire local et petits tenseurs. Les dimensions, poids préentraînés et comportements du modèle publié sont distincts."
      ],
      "en": [
        "Reduced exercise with a local vocabulary and small tensors. Published dimensions, pretrained weights and behaviors are distinct."
      ]
    }
  },
  {
    "id": "qwen--qwen3.5-0.8b",
    "chapter": 37,
    "publisher": "Qwen",
    "model": "Qwen3.5 0.8B",
    "variant": "Qwen/Qwen3.5-0.8B",
    "revision": "2fc06364715b967f1860aea9cf38778875588b17",
    "configuration": {
      "model_type": "qwen3_5_text",
      "hidden_size": 1024,
      "num_hidden_layers": 24,
      "num_attention_heads": 8,
      "num_key_value_heads": 2,
      "head_dim": 256,
      "intermediate_size": 3584,
      "vocab_size": 248320,
      "max_position_embeddings": 262144,
      "linear_num_key_heads": 16,
      "linear_num_value_heads": 16,
      "linear_key_head_dim": 128,
      "linear_value_head_dim": 128,
      "linear_conv_kernel_dim": 4
    },
    "configUrl": "https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/config.json",
    "sources": [
      {
        "title": "Official model card",
        "url": "https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/README.md"
      },
      {
        "title": "Published configuration",
        "url": "https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/config.json"
      }
    ],
    "scope": {
      "fr": "Décodeur de texte ; exercice réduit entraîné sur le corpus choisi.",
      "en": "Text decoder; a reduced exercise trained on the selected corpus."
    },
    "mechanisms": {
      "fr": [
        "Trois couches de mémoire linéaire pour une couche d’attention complète dans la configuration publiée."
      ],
      "en": [
        "Three linear-memory layers per full-attention layer in the published configuration."
      ]
    },
    "limits": {
      "fr": [
        "Reproduire le calendrier3:1 avec les primitives de mémoire et d’attention du laboratoire. Le graphe réduit exclut le système multimodal et les poids officiels."
      ],
      "en": [
        "Reproduce the 3:1 schedule with the lab’s memory and attention primitives. The reduced graph excludes the multimodal system and official weights."
      ]
    }
  },
  {
    "id": "qwen--qwen3.5-35b-a3b",
    "chapter": 37,
    "publisher": "Qwen",
    "model": "Qwen3.5 35B-A3B",
    "variant": "Qwen/Qwen3.5-35B-A3B",
    "revision": "2508b2437e382c605eb0fc52b83f5545960f6b4a",
    "configuration": {
      "model_type": "qwen3_5_moe_text",
      "hidden_size": 2048,
      "num_hidden_layers": 40,
      "num_attention_heads": 16,
      "num_key_value_heads": 2,
      "head_dim": 256,
      "num_experts": 256,
      "num_experts_per_tok": 8,
      "vocab_size": 248320,
      "max_position_embeddings": 262144,
      "linear_num_key_heads": 16,
      "linear_num_value_heads": 32,
      "linear_key_head_dim": 128,
      "linear_value_head_dim": 128,
      "linear_conv_kernel_dim": 4
    },
    "configUrl": "https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/2508b2437e382c605eb0fc52b83f5545960f6b4a/config.json",
    "sources": [
      {
        "title": "Official model card",
        "url": "https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/2508b2437e382c605eb0fc52b83f5545960f6b4a/README.md"
      },
      {
        "title": "Published configuration",
        "url": "https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/2508b2437e382c605eb0fc52b83f5545960f6b4a/config.json"
      }
    ],
    "scope": {
      "fr": "Décodeur de texte ; exercice réduit entraîné sur le corpus choisi.",
      "en": "Text decoder; a reduced exercise trained on the selected corpus."
    },
    "mechanisms": {
      "fr": [
        "Mélange mémoire/attention, MoE256 experts et top-8 dans la configuration publiée."
      ],
      "en": [
        "Memory/attention mixture, MoE256 experts and top-8 in the published configuration."
      ]
    },
    "limits": {
      "fr": [
        "L’exercice utilise moins d’experts et une largeur réduite. Les compteurs d’experts actifs viennent de la tentative locale, sans reprendre les coûts du modèle35B."
      ],
      "en": [
        "The exercise uses fewer experts and a smaller width. Active-expert counters come from the local attempt rather than the 35B model’s costs."
      ]
    }
  },
  {
    "id": "qwen4-max-overview",
    "chapter": 37,
    "publisher": "Qwen",
    "model": "Qwen4-Max — aperçu documenté",
    "variant": "Qwen4-Max, announcement 2026-11-16",
    "revision": "official-announcement-2026-11-16",
    "configuration": {
      "backbone_parameters": "2.4T",
      "active_parameters": "71B",
      "ngram_parameters": "328B",
      "gated_residual_streams": 4,
      "schedule": "3 GDN : 1 QSA"
    },
    "sources": [
      {
        "title": "Qwen4-Max official announcement",
        "url": "https://qwen.ai/blog?id=qwen4-max"
      }
    ],
    "scope": {
      "fr": "Aperçu des mécanismes publiés, sans checkpoint Qwen4 chargé.",
      "en": "Overview of published mechanisms without loading a Qwen4 checkpoint."
    },
    "mechanisms": {
      "fr": [
        "Gated DeltaNet, indexeur QSA par micro-blocs, quatre flux Gated Residual et mémoire n-grammes."
      ],
      "en": [
        "Gated DeltaNet, micro-block QSA indexer, four Gated Residual streams and n-gram memory."
      ]
    },
    "limits": {
      "fr": [
        "Cette annonce ne fournit pas de configuration complète ni de petits checkpoints ouverts.",
        "Les exercices21–30 permettent d’étudier ces mécanismes séparément ; ils ne constituent pas une reproduction du modèle propriétaire."
      ],
      "en": [
        "This announcement does not provide complete configurations or smaller open checkpoints.",
        "Exercises21–30 study these mechanisms separately; they do not reproduce the proprietary model."
      ]
    }
  }
]
