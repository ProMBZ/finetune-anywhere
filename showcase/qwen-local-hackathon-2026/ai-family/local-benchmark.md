# AI Family local Ollama benchmark

**Date:** 29 November 2026  
**Model:** AI Family Qwen3-1.7B, GGUF Q4_K_M  
**Runtime:** Ollama 0.40.19  
**Test type:** Repeated local generation using one fixed synthetic expression-diagnosis prompt

## Hardware

| Component | Observed value |
|---|---|
| OS | Windows 11 Pro, 64-bit, build 26200 |
| CPU | Intel Core i7-10610U @ 1.80 GHz |
| Cores / threads | 4 / 8 |
| Installed RAM | 31.78 GB |
| Graphics | Intel UHD integrated; no NVIDIA GPU detected |
| Ollama application | `D:\\Ollama` |
| Model storage | `D:\\OllamaModels` |

## Model artifact

- Base architecture: Qwen3-1.7B
- Export: GGUF, Q4_K_M
- File size: 1.031 GiB
- Local Ollama model name: `ai-family-qwen3:latest`
- Configured context: 2,048 tokens
- Model reported by Ollama as running on CPU (100% CPU)

The GGUF artifact SHA256 recorded after copying from Colab to Drive:

`1234159fb83fd17c6b5d48d5fb690602943080d2b8153cc7291821eeb8e9bfcd`

## Five repeated warm runs

All five runs used the same prompt and Ollama generation settings. Each returned 252 generated tokens.

| Run | Wall time (s) | Tokens/s |
|---:|---:|---:|
| 1 | 19.22 | 14.76 |
| 2 | 17.98 | 14.08 |
| 3 | 18.79 | 13.49 |
| 4 | 18.94 | 13.38 |
| 5 | 18.69 | 13.55 |
| **Average** | **18.72** | **13.85** |

The first local request before this five-run warm benchmark took approximately 34.01 seconds and generated 256 tokens at 12.71 tokens/s. It is kept separate from the five-run average.

## Memory observation

One process snapshot while the model was loaded showed:
- `llama-server` working set: 1,608.30 MB
- `llama-server` private memory: 1,660.79 MB
- `ollama` working set: 34.72 MB
- `ollama app` working set: 87.04 MB

This is a single snapshot, not peak system memory or a controlled memory benchmark.

## Reproduction

The model was imported locally with the Ollama CLI using the exported GGUF and the generated Modelfile:

```powershell
D:\\Ollama\\ollama.exe create ai-family-qwen3 -f D:\\AI-Family\\base\\Modelfile
D:\\Ollama\\ollama.exe run ai-family-qwen3
```

The model import completed successfully and `ollama list` reported `ai-family-qwen3:latest` at approximately 1.1 GB.

## Measurement notes

- Generation speed is calculated from Ollama's `eval_count / eval_duration`.
- Wall time is measured around the complete local API request.
- The five-run average is a repeated-prompt warm inference measurement, not a throughput test under concurrent load.
- No GPU acceleration is claimed for the Windows laptop.
