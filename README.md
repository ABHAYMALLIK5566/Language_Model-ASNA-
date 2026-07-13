# ASNA (Adaptive Scalable Neural Approximation)

## Overview

ASNA is a **LLaMA‑style causal language model** designed for high‑throughput inference on modern GPUs.  It is distributed as a ready‑to‑use checkpoint in the `./ASNA/` directory and includes a full HuggingFace‑compatible tokenizer.  The repository also provides a **fine‑tuning notebook (`sft.ipynb`)** that turns the base model into an *instruction‑tuned sign‑language assistant*.

---

## Repository Layout

```text
Upload/
├── ASNA/                     # Base model checkpoint
│   ├── config.json           # Model hyper‑parameters
│   ├── generation_config.json
│   ├── model.safetensors      # Weights (safetensors format)
│   ├── merges.txt            # BPE merge table
│   ├── tokenizer.json        # HF‑compatible tokenizer
│   ├── tokenizer_config.json
│   └── vocab.json            # Vocabulary (49 152 tokens)
├── ASNA(Instruction_Model)/  # Fine‑tuned instruction model
│   ├── config.json           # Same hyper‑params as base (may differ after SFT)
│   ├── generation_config.json
│   ├── model.safetensors      # Fine‑tuned weights
│   ├── tokenizer.json        # Tokenizer (matches base)
│   ├── tokenizer_config.json
│   └── training_metrics.json # Metrics from SFT training
├── base_inference.py         # Simple CLI inference script
├── model.ipynb               # Training → conversion → `model.safetensors`
├── sft.ipynb                 # Supervised fine‑tuning notebook
└── README.md                 # This file
```

---

## Model Architecture

The architecture mirrors the original LLaMA configuration with a few key adjustments for the ASNA use‑case.

| Parameter                             | Value                                            |
| ------------------------------------- | ------------------------------------------------ |
| **Vocabulary size**             | `49152`                                        |
| **Context length (block size)** | `8192` tokens                                  |
| **Number of hidden layers**     | `32`                                           |
| **Hidden size (`n_embd`)**    | `960`                                          |
| **Intermediate size**           | `2560`                                         |
| **Attention heads**             | `15`                                           |
| **Key‑value heads**            | `5`                                            |
| **RMS‑norm epsilon**           | `1e‑05`                                       |
| **Activation**                  | `silu`                                         |
| **RoPE theta**                  | `100000.0`                                     |
| **Dropout**                     | `0.0`                                          |
| **FFN type**                    | SwiGLU (gate + up projection)                    |
| **Torch dtype**                 | `bfloat16` (FP16 fallback if BF16 unsupported) |
| **Model type**                  | `llama`                                        |
| **Architectures**               | `ASNAForCausalLM`                              |
| **Transformers version**        | `4.x`                                          |

The model uses **RMSNorm** (`rms_norm_eps=1e‑05`) and **SwiGLU** for the feed‑forward block, providing a good balance between speed and expressive power on GPUs with BF16 support.

**Parameter Count**

- Token embeddings: 49,152 × 960 ≈ 47.2 M parameters
- Transformer layers (32 × ≈ 8.60 M) ≈ 275.3 M parameters
- Total (excluding tied LM head): ≈ 322.5 M parameters
- With tied LM head (embeddings shared) the trainable parameter count remains ≈ 322.5 M.

---

## Tokenizer

ASNA ships with a **Byte‑Pair Encoding (BPE)** tokenizer:

- `vocab.json` – token ↔ id mapping (49 152 entries).
- `merges.txt` – BPE merge rules.
- `tokenizer.json` – full HF‑compatible definition, including special tokens:
  - `<|im_start|>` and `<|im_end|>` for system/user/assistant role‑tags (used by the SFT pipeline).
  - `bos_token_id = 1`, `eos_token_id = 2`, `pad_token_id = 0`.

The tokenizer can be loaded with:

```python
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("./ASNA")
```

If `pad_token` is missing, the inference script automatically maps it to `eos_token`.

---

## Training & Conversion (`model.ipynb`)

1. **Dataset preparation** – multiple public datasets are streamed and sampled.
2. **Training loop** – standard causal LM training with AdamW, cosine LR schedule, mixed‑precision BF16.
3. **Checkpoint saving** – intermediate checkpoint `asna.pt` is saved.
4. **Conversion** – the PyTorch checkpoint is converted to the more portable **safetensors** format (`model.safetensors`).

The resulting files (`config.json`, `generation_config.json`, `model.safetensors`, …) end up in `./ASNA/`.

---

## Supervised Fine‑Tuning (`sft.ipynb`)

The notebook builds an **instruction‑tuned assistant** for sign‑language translation.

- **Dataset** – a synthetic sign‑language to English corpus created on‑the‑fly (`create_sign_language_dataset`).
- **Collator** – masks the *assistant header* (`<|im_start|assistant`) so that loss is computed only on the generated response.
- **Trainer** – `trl.SFTTrainer` with the following training config:
  ```python
  SFTConfig(
      output_dir="./ASNA_SFT_config",
      num_train_epochs=3,
      per_device_train_batch_size=4,
      gradient_accumulation_steps=4,  # effective batch size = 16
      learning_rate=5e-5,
      lr_scheduler_type="cosine",
      warmup_steps=308,
      optim="adamw_torch",
      bf16=True if torch.cuda.is_bf16_supported() else False,
      fp16=False if torch.cuda.is_bf16_supported() else True,
      logging_steps=50,
      eval_steps=500,
      save_steps=500,
      metric_for_best_model="eval_loss",
      load_best_model_at_end=True,
  )
  ```
- **Result** – after training the fine‑tuned checkpoint is saved to `./ASNA(Instruction_Model)/` (both `model.safetensors` and a matching tokenizer).

---

## Inference (`base_inference.py`)

A minimal command‑line script that loads the base ASNA model and runs a generation loop:

```bash
python base_inference.py
#> Prompt: <your text>
```

It uses:

```python
from transformers import AutoTokenizer, LlamaForCausalLM, LlamaConfig
```

The script automatically selects the device (CUDA if available) and runs in BF16.

---

## Using the Fine‑Tuned Assistant

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
model = AutoModelForCausalLM.from_pretrained("./ASNA(Instruction_Model)", torch_dtype=torch.bfloat16)
tokenizer = AutoTokenizer.from_pretrained("./ASNA(Instruction_Model)")

# Example conversion
sign_seq = "I HUNGRY"
prompt = f"<|im_start|>system\nYou are a sign language grammar assistant. Convert sign language word sequences into grammatically correct English sentences.\n<|im_end|>\n<|im_start|>user\nConvert this sign language sequence to a proper sentence: {sign_seq}<|im_end|>\n<|im_start|>assistant\n"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
output_ids = model.generate(**inputs, max_new_tokens=50, do_sample=False)
print(tokenizer.decode(output_ids[0], skip_special_tokens=True))
```

The `SignLanguageProcessor` class in `sft.ipynb` wraps this workflow and maintains a simple chat‑history JSON file.

---

## Requirements

```text
python >=3.10
torch (CUDA >=12.0) – BF16 support recommended
transformers==5.3.0
datasets
trl==0.29.1
accelerate==1.10.1
safetensors
```

Install with the notebook cell:

```bash
pip install transformers==5.3.0 trl==0.29.1 accelerate==1.10.1 datasets torch -q
```

---

## License & Citation

ASNA is released under the **MIT License** (see LICENSE file in the original repository).  When using the model in research, please cite:

```
@misc{asna2026,
  title={Adaptive Scalable Neural Approximation (ASNA) - LLaMA‑style},
  author={Abhay Mallik},
  year={2026},
  url={https://github.com/ABHAYMALLIK5566/Language_Model-ASNA}
}
```

---

## Quick‑Start Checklist

1. **Install dependencies** (see Requirements).
2. **Load the base model** with `base_inference.py` to verify the checkpoint.
3. **Run `sft.ipynb`** – it will fine‑tune and output `./ASNA(Instruction_Model)/`.
4. **Use the fine‑tuned model** via the example script or `SignLanguageProcessor` class.
5. **Enjoy** – the model supports up to 8 192 token context, BF16 inference, and can be further fine‑tuned on any instruction dataset.

---

*Happy experimenting!*
