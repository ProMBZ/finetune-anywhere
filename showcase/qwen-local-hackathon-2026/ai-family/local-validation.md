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

## Scope

These two tests document local-only Ollama checks: model loading and generation, a fixture-level expression repair, and credential-safety abstention. Neither test, as documented in this file, is an execution inside n8n. A separate live workflow execution using the expression repair is documented in the project README: the reviewed patch was applied to a workflow copy in n8n Cloud 2.49.8 and verified in execution 2910. The separate OAuth integration-runner check is also summarized in the README. The project's 192-case and 48-case evaluations remain separate synthetic held-out evaluations performed in the Colab evaluation pipeline.
