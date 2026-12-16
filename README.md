# Qwen3-0.6B-it-by-LOKA69

[![Base Model](https://img.shields.io/badge/Base%20Model-Qwen3--0.6B-blue)](https://huggingface.co/Qwen)
[![Framework](https://img.shields.io/badge/Library-Hugging%20Face%20TRL%20%7C%20PEFT-yellow)](https://huggingface.co/docs/trl)
[![Pipeline](https://img.shields.io/badge/Post--Training-SFT%20%E2%86%92%20DPO%20%E2%86%92%20GRPO-green)](#post-training-pipeline)

An end-to-end LLM post-training project transforming a raw, base **Qwen3-0.6B** model into an instruction-following, preference-aligned, and reasoning-capable chat model using the Hugging Face ecosystem. This repository also includes a demo showcasing the trained model.

---

## Overview

Modern LLM alignment relies on multi-stage post-training. This project demonstrates the full post-training lifecycle—starting from a pretrained base model with no instruction tuning and progressively aligning it through **Supervised Fine-Tuning (SFT)**, **Direct Preference Optimization (DPO)**, and **Group Relative Policy Optimization (GRPO)**.

---

## Post-Training Pipeline

```text
Base Model (Qwen3-0.6B)
   │
   ▼
1. SFT (LoRA)  ──► HuggingFaceH4/no_robots (train)          [Chat & Instruction Alignment]
   │
   ▼
2. DPO         ──► argilla/distilabel-intel-orca-dpo-pairs  [Preference & Response Alignment]
   │
   ▼
3. GRPO        ──► openai/gsm8k                             [Reasoning Alignment]
   │
   ▼
Qwen3-0.6B-it-by-LOKA69 (Demo)
```

| Stage | Method | Dataset | Objective |
| :--- | :--- | :--- | :--- |
| **Stage 1** | **SFT (LoRA)** | [`HuggingFaceH4/no_robots`](https://huggingface.co/datasets/HuggingFaceH4/no_robots) (`train` split) | Teach the raw base model conversational structure and instruction-following behavior. |
| **Stage 2** | **DPO** | [`argilla/distilabel-intel-orca-dpo-pairs`](https://huggingface.co/datasets/argilla/distilabel-intel-orca-dpo-pairs) | Align response style, helpfulness, and quality using chosen/rejected preference pairs. |
| **Stage 3** | **GRPO** | [`openai/gsm8k`](https://huggingface.co/datasets/openai/gsm8k) | Strengthen step-by-step mathematical and logical reasoning via reinforcement learning. |

---

## Tech Stack

- **Model:** `Qwen3-0.6B` (raw pretrained base)
- **Libraries:** Hugging Face `transformers`, `trl`, `peft`, `datasets`, `accelerate`
- **Techniques:** Parameter-Efficient Fine-Tuning (LoRA), Supervised Fine-Tuning (SFT), Direct Preference Optimization (DPO), Group Relative Policy Optimization (GRPO)

---

## Getting Started

### 1. Clone the Repository

```
git clone https://github.com/romashkoirala123-prog/Qwen3-0.6B-it-by-LOKA69.git
cd Qwen3-0.6B-it-by-LOKA69
```

### 2. Install Dependencies

```
pip install -r requirements.txt
```

### 3. Run the Demo

```
python app.py
```

---

## Key Skills Demonstrated

- **End-to-End Alignment:** Taking a raw pretrained checkpoint through SFT, DPO, and RL-based reasoning (GRPO).
- **Parameter-Efficient Training:** Applying LoRA for compute-efficient fine-tuning on consumer hardware.
- **Dataset Curation & Formatting:** Working with chat templates, preference pairs, and verifiable reasoning datasets.
- **Model Deployment:** Packaging the post-trained model into an interactive demo.

---

## Author

**Romash Koirala (LOKA69)**  
- GitHub: [@romashkoirala123-prog](https://github.com/romashkoirala123-prog)