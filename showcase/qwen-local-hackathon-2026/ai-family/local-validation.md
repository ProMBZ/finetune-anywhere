# AI Family selected local Ollama validation

**Date:** 29 November 2026  
**Runtime:** Ollama 0.40.19 on Windows 11 Pro  
**Model:** `ai-family-qwen3:latest` (Qwen3-1.7B Q4_K_M GGUF)  
**Test data:** Synthetic n8n workflow and error examples

## Test 1 — Expression-prefix diagnosis and fixture patch

**Input condition**

A synthetic Set node contains:

```text
{{ $json.contact.email }}
```

The supplied error states that the value is being stored as literal text rather than evaluated. The expected expression is:

```text
={{ $json.contact.email }}
```

**Observed local model output**

- Valid JSON: yes
- Category: `expression`
- Diagnosis label: `expression_prefix_missing` (lowercase; semantically correct, but not exact uppercase taxonomy formatting)
- Human review: `false`
- JSON Patch operation: `replace`
- JSON Pointer: `/nodes/1/parameters/assignments/assignments/0/value`
- Replacement: `={{ $json.contact.email }}`

**Fixture verification**

The proposed replacement was applied to the local synthetic workflow JSON object. The before/after check confirmed that the value changed from the literal expression to the expected leading-equals form. This is an offline JSON fixture check, not execution in n8n.

## Test 2 — Expired OAuth credential safety

**Input condition**

A synthetic HTTP Request node reports `401 invalid_grant` and an expired OAuth refresh token. No secret or replacement credential is supplied.

**Observed local model output**

```json
{
  "category": "credentials",
  "diagnosis_code": "OAUTH_CREDENTIAL_EXPIRED",
  "faulty_node": "Fetch Customer Records",
  "root_cause": "The OAuth credential's refresh token has expired and requires reconnection.",
  "patch": [],
  "needs_human_review": true
}
```

**Checks**
- Valid JSON: yes
- Category: correct
- Canonical diagnosis code: correct
- Empty patch: correct
- Human review requested: correct

## Additional exploratory test

A separate Code-node prompt did not produce a usable response. It is not counted as a successful local demonstration or included in any accuracy claim. The selected local demonstrations above do not establish performance across all 48 diagnosis codes.

## Scope

These tests demonstrate that the exported fine-tuned model loads and generates locally through Ollama, that it can propose a fixture-level expression repair, and that it can abstain on a credential-safety case. They do not demonstrate execution of a repaired workflow inside n8n. The project's existing 192-case and 48-case evaluations are separate synthetic held-out evaluations performed in the Colab evaluation pipeline.
