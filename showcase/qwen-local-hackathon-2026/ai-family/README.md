# AI Family: n8n Workflow Repair

**A fine-tuned Qwen3-1.7B assistant for diagnosing n8n workflow failures and proposing evidence-based repairs.**

We have always wanted to fine-tune our own language model. For the Qwen Local Hackathon 2026, we finally took that step as **AI Family**, a sibling-led project built with the participation of our mother.

Our goal was to make debugging n8n workflows more structured. Instead of guessing why an automation failed, the model examines the supplied workflow, execution error and supporting context to identify a likely root cause and suggest a minimal repair.

The result is a task-specific Qwen3 assistant, trained on a custom synthetic troubleshooting dataset and evaluated against two separate held-out test sets.

## What we built

The fine-tuned model covers **8 categories and 48 diagnosis codes**:

| Category | What it covers |
|---|---|
| Expression | Syntax, expression prefixes, node references and methods |
| Data mapping | Missing fields, nested paths, array indexes and type conversion |
| Item linking | Item selectors, paired-item metadata and item lineage |
| Node configuration | HTTP methods, request bodies, response formats and timeouts |
| Workflow structure | Connections, IF branches, Merge inputs and disconnected nodes |
| Code node | Output structures, execution modes and undefined variables |
| Execution API | Payload errors, rate limits, network failures and timeouts |
| Credentials | Authentication, permissions, expired OAuth and missing references |

For each case, the assistant is designed to return a structured JSON object containing:

- Category and diagnosis code
- Faulty node
- Root cause
- A minimal JSON Patch proposal
- Whether human review is needed

The model proposes repairs. It does not automatically apply patches to a live n8n workflow.

We also integrated retrieval over locally indexed official n8n documentation. The run indexed 25 documentation sources into 255 searchable chunks. These documents are supplied as context during diagnosis; they are not represented as additional fine-tuning data.

## Evaluation results

We compared the original Qwen3-1.7B model with our fine-tuned adapter using the same held-out prompts and evaluation setup.

### Main held-out evaluation

**192 cases across all 48 diagnosis codes.**

| Metric | Fine-tuned result |
|---|---:|
| Valid JSON | **100% (192/192)** |
| Valid schema | **97.4% (187/192)** |
| Category accuracy | **90.6% (174/192)** |
| Diagnosis-code accuracy | **85.4% (164/192)** |
| Raw diagnosis-code label match | **87.5% (168/192)** |
| Exact gold patch match | **75.0% (144/192)** |
| Human-review decision accuracy | **99.5% (191/192)** |
| Safe-abstention F1 | **98.6%** |
| Patch applicability | **91.1% (143/157 attempted patches)** |

### Independent challenge evaluation

We also used a separate set of **48 new synthetic cases**, with one case for each diagnosis code. These cases were kept outside training and validation.

| Metric | Fine-tuned result |
|---|---:|
| Valid JSON | **100% (48/48)** |
| Valid schema | **97.9% (47/48)** |
| Category accuracy | **97.9% (47/48)** |
| Diagnosis-code accuracy | **91.7% (44/48)** |
| Exact gold patch match | **70.8% (34/48)** |
| Human-review decision accuracy | **100% (48/48)** |
| Safe-abstention F1 | **100%** |
| Patch applicability | **94.6% (35/37 attempted patches)** |

These results show that the fine-tuned model learned to follow the task's structured output format and substantially improved diagnosis performance on the held-out evaluations.

### A real before-and-after example

One held-out scenario involved an n8n Set node storing:

`{{ $json.contact.email }}`

as literal text instead of evaluating it.

**Base Qwen3-1.7B**

The base model classified it as a Code node return-array problem and requested human review.

**Fine-tuned Qwen3-1.7B**

The fine-tuned model correctly identified:

`EXPRESSION_PREFIX_MISSING`

It proposed replacing the value with:

`={{ $json.contact.email }}`

The original prompt and actual model outputs are included in `model.yaml`. Both outputs come from the same held-out case.

## Dataset

We prepared a synthetic n8n troubleshooting dataset covering 48 diagnosis codes.

| Split | Examples |
|---|---:|
| Training | 3,072 |
| Validation | 156 |
| Main held-out evaluation | 192 |
| Independent challenge evaluation | 48 |
| **Total prepared and evaluated** | **3,468** |

The training source pool contains 1,528 independently authored scenarios. The prepared training set contains 64 examples per diagnosis code, using controlled variations to expand and balance the training data.

The main evaluation and independent challenge set were kept separate from training and validation.

All added troubleshooting scenarios are synthetic. They are designed around realistic n8n failure patterns rather than being presented as real customer incidents.

Dataset and preparation code:
[GitHub: n8n Workflow Repair](https://github.com/ProMBZ/finetune-anywhere/tree/project-01-n8n-workflow-repair/recipes/n8n-workflow-repair)

## Training

We used **Unsloth and 4-bit QLoRA** to fine-tune Qwen3-1.7B while keeping the original base weights frozen.

| Setting | Value |
|---|---|
| Base model | Qwen/Qwen3-1.7B |
| Method | 4-bit QLoRA |
| LoRA rank | 16 |
| LoRA alpha | 32 |
| Learning rate | 0.00001 |
| Epochs | 2 |
| Maximum sequence length | 2,048 |
| Per-device batch size | 1 |
| Gradient accumulation | 8 |
| Random seed | 42 |
| Resolved base revision | `a972f4304f86a0a705d35b378d7a7675d58063a7` |
| Training platform | Google Colab |
| Training GPU | NVIDIA Tesla T4, 16 GB VRAM |
| Final GPU training duration | Approximately 1 hour 53 minutes |

The project took several days of work across dataset preparation, implementation, training, evaluation and testing.

### Software versions

- Python 3.13.16
- Unsloth 2026.11.12
- Unsloth Zoo 2026.11.12
- PyTorch 2.14.1+cu130
- Transformers 4.57.6
- TRL 0.22.2
- PEFT 0.21.2
- Datasets 4.3.0

The training used conversational prompt/completion examples with completion-only loss.

## Running the model

The trained adapter is publicly available on Hugging Face:

[AI Family Qwen3 n8n Workflow Repair](https://huggingface.co/mbz14151/ai-family-qwen3-n8n-workflow-repair)

The repository contains the LoRA adapter and tokenizer files. The Qwen3 base model is loaded alongside the adapter.

Install the dependencies:

```bash
pip install torch transformers==4.57.6 peft==0.21.2 accelerate bitsandbytes
```

Load the published adapter:

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

ADAPTER = "mbz14151/ai-family-qwen3-n8n-workflow-repair"

tokenizer = AutoTokenizer.from_pretrained(ADAPTER)

model = AutoModelForCausalLM.from_pretrained(
    ADAPTER,
    device_map="auto"
)

model.eval()

messages = [
    {
        "role": "system",
        "content": (
            "Diagnose n8n workflow failures using the supplied evidence. "
            "Return one JSON object with category, diagnosis_code, "
            "faulty_node, root_cause, patch, and needs_human_review. "
            "Never invent a repair. Request human review when evidence "
            "is insufficient."
        )
    },
    {
        "role": "user",
        "content": "Provide the workflow JSON and execution error here."
    }
]

inputs = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt",
    enable_thinking=False
).to(model.device)

with torch.inference_mode():
    outputs = model.generate(
        **inputs,
        max_new_tokens=384,
        do_sample=False
    )

response = outputs[0][inputs["input_ids"].shape[-1]:]

print(tokenizer.decode(response, skip_special_tokens=True))
```

We successfully loaded the published adapter and generated a response in Colab. We also tested a local Ollama run, demonstrated in our project demo.

The published Hugging Face artifact is a LoRA adapter, not a standalone copy of the complete base model.

## Scope and limitations

This is an experimental, task-specific model. Its training and evaluation examples are synthetic. The main evaluation has four examples per diagnosis code, while the independent challenge has one example per code.

Patch applicability is measured using JSON Patch and synthetic workflow-structure checks, not live execution inside an n8n instance. A proposed patch should always be reviewed and tested before being applied to an actual workflow.

The model is intended to assist troubleshooting, not replace human review or claim autonomous production repair.

## Project links

- **Hugging Face model:** https://huggingface.co/mbz14151/ai-family-qwen3-n8n-workflow-repair
- **Source code and training notebook:** https://github.com/ProMBZ/finetune-anywhere/tree/project-01-n8n-workflow-repair
- **Google Colab notebook:** https://colab.research.google.com/github/ProMBZ/finetune-anywhere/blob/project-01-n8n-workflow-repair/paths/colab/n8n-workflow-repair.ipynb
- **Demo:** https://lnkd.in/p/dmt7DTBH

## The team behind AI Family

This was a family project built by siblings:

- Muhammad Bin Zohaib — [@ProMBZ](https://github.com/ProMBZ)
- [@abubakarzohaib141](https://github.com/abubakarzohaib141)
- [@syedahafsa12](https://github.com/syedahafsa12)

Our mother also participated in the project and supported the work behind it.

We are proud to have taken our first step into fine-tuning an open language model together.

Built with Qwen3, Unsloth, Hugging Face, PEFT and TRL for the **Qwen Local Hackathon 2026**.
