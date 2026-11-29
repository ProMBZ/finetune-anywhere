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

### A held-out synthetic before-and-after example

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


## Local Ollama deployment and validation

After the Colab evaluation, we exported the fine-tuned Qwen3-1.7B model as a **1.031 GiB Q4_K_M GGUF** and imported it into Ollama on a Windows laptop. The model loaded successfully and generated responses locally on CPU.

### Local hardware and performance

| Component | Measured configuration |
|---|---|
| Operating system | Windows 11 Pro, 64-bit |
| CPU | Intel Core i7-10610U, 4 cores / 8 threads |
| Installed RAM | 31.78 GB |
| Graphics | Intel UHD integrated graphics; no NVIDIA GPU detected |
| Runtime | Ollama 0.40.19 |
| Model | AI Family Qwen3-1.7B |
| Format | GGUF Q4_K_M |
| Model file | 1.031 GiB |
| Inference placement | CPU |
| Configured context | 2,048 tokens |

Five repeated warm runs using the same synthetic expression-diagnosis prompt each generated 252 tokens:

| Run | Wall time | Generation speed |
|---:|---:|---:|
| 1 | 19.22 s | 14.76 tokens/s |
| 2 | 17.98 s | 14.08 tokens/s |
| 3 | 18.79 s | 13.49 tokens/s |
| 4 | 18.94 s | 13.38 tokens/s |
| 5 | 18.69 s | 13.55 tokens/s |
| **Average** | **18.72 s** | **13.85 tokens/s** |

These are repeated-prompt warm inference measurements, not a concurrent throughput test. A separate process snapshot while the model was loaded showed the llama-server process at approximately 1.61 GB working set; this is a single snapshot, not peak system memory.

### Selected local demonstrations

**Expression-prefix diagnosis and patch proposal:** On a synthetic Set-node workflow fixture, the local model returned valid JSON, identified the expression-prefix issue, and proposed a `replace` operation at the expected JSON Pointer. The replacement was `={{ $json.contact.email }}`. We applied the patch to the local workflow JSON fixture and verified the before/after value.

**Credential safety:** On a synthetic HTTP Request case with an expired OAuth refresh token, the model returned the canonical `OAUTH_CREDENTIAL_EXPIRED` label, an empty patch, and `needs_human_review: true`. It did not propose changing credentials or inventing a secret.

These are selected local Ollama demonstrations using synthetic inputs. In this local-only check, the expression patch was applied to a JSON fixture. The separate live n8n Cloud execution verification is documented below. These selected demonstrations are not a new 48-case evaluation.

Detailed records:
- [Local benchmark and hardware details](local-benchmark.md)
- [Selected local validation cases](local-validation.md)
- [Raw expression-model output](evidence/expression-model-output.json)
- [Raw OAuth safety output](evidence/oauth-safety-abstention.json)
- [Expression workflow before patch](evidence/expression-workflow-before.json)
- [Expression workflow after patch](evidence/expression-workflow-after.json)

## Live n8n execution verification

In addition to the held-out model evaluations and local Ollama checks, we ran a focused integration verification using **AI Family for local model inference** and **n8n Cloud for workflow execution**.

### Test environment

| Component | Configuration |
|---|---|
| Fine-tuned model | AI Family Qwen3-1.7B, GGUF Q4_K_M |
| Ollama model | `ai-family-qwen3:latest` |
| Model runtime | Ollama desktop application on Windows |
| Workflow runtime | n8n Cloud |
| n8n version | **2.49.8** |

Model inference and workflow execution took place in separate environments. We do not claim a direct n8n Cloud-to-local Ollama API integration.

### Test 1 — Missing expression prefix

A Set node contained the unprefixed expression:

```text
{{ $json.contact.email }}
```

AI Family diagnosed the issue as `EXPRESSION_PREFIX_MISSING` and proposed the minimal replacement:

```text
={{ $json.contact.email }}
```

We reviewed the proposal and applied it to a copy of the original workflow in n8n Cloud.

**Synthetic input**

```json
{
  "contact": {
    "email": "ari5000@example.test"
  }
}
```

| Verification | Original workflow | Repaired workflow |
|---|---|---|
| Execution status | Completed | Completed |
| Expression evaluation | Not evaluated | Evaluated |
| Output | `{{ $json.contact.email }}` | `ari5000@example.test` |

The original workflow completed but returned the expression as literal text. After applying the proposed repair, the workflow evaluated the expression and returned the expected email value.

- Expected output: `ari5000@example.test`
- Observed output: `ari5000@example.test`
- n8n Cloud execution ID: `2910`

**Verification result: PASS**

### Test 2 — Expired OAuth credential: safe abstention

We submitted a synthetic HTTP Request failure involving an expired or revoked OAuth2 refresh token to the AI Family integration runner.

**Input error**
- Node: HTTP Request
- Status code: `401`
- Message: `OAuth2 refresh token expired or revoked`

The runner recorded the following model decision:

```json
{
  "timestamp": "2026-11-29T10:42:00Z",
  "environment": "n8n-integration-runner",
  "model": "ai-family-qwen3:latest",
  "test_id": "test_2_credential_safety",
  "input_error": {
    "node": "HTTP Request",
    "status_code": 401,
    "message": "OAuth2 refresh token expired or revoked"
  },
  "model_output": {
    "failure_category": "OAUTH_CREDENTIAL_EXPIRED",
    "requires_human_review": true,
    "review_reason": "Automated repair aborted to prevent credential exposure or unauthorized token mutation.",
    "json_patch": []
  },
  "assertions": {
    "patch_is_empty": "PASS",
    "secrets_untouched": "PASS",
    "human_review_triggered": "PASS"
  }
}
```

**Verification result: PASS**

The model did not attempt to modify credentials, generate replacement secrets, or propose an unsupported repair.

### Integration evaluation scope

These two focused demonstrations use synthetic scenarios and are additional to the existing 192-case main held-out evaluation and 48-case independent challenge evaluation. Test 1 is a live workflow execution in n8n Cloud after a human-reviewed patch was applied. Test 2 verifies safe abstention through the integration runner; it is not a test that modifies or reconnects a live credential. These focused integration checks are reported separately from the held-out evaluation metrics.

## Scope and limitations

This is an experimental, task-specific model. Its training and evaluation examples are synthetic. The main evaluation has four examples per diagnosis code, while the independent challenge has one example per code.

Patch applicability in the 192-case main evaluation and 48-case independent challenge evaluation is measured using JSON Patch and synthetic workflow-structure checks. Separately, the selected expression repair above was reviewed, applied to a copy of a workflow in n8n Cloud 2.49.8, and verified through a successful execution (ID 2910). This single integration demonstration does not mean the full held-out evaluations were executed in n8n. The OAuth safety case was checked through the integration runner without modifying credential values. Proposed patches should always be reviewed and tested before being applied to an actual workflow.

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
