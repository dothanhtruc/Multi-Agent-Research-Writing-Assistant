# M5 — smoke test local (2026-12-23 20:27)

Gọi qua wrapper M0 (`core.llm.OllamaLLM`), system tiếng Việt, temperature 0, seed 42. Latency gồm cả xử lý prompt;
token/s = token output / latency. Không chấm chất lượng (M6).

| Model | Nạp + lời gọi đầu (s) | Latency TB (s) | Token output TB | Token/s TB | JSON parse được | VRAM Ollama (GB) | nvidia-smi (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `qwen2.5:3b-instruct-q4_K_M` | 8.9 | 3.63 | 78 | 18.8 | 3/3 | 2.01 | 2173 |
| `qwen2.5-3b-llamacpp:q4_K_M` | 9.3 | 3.65 | 75 | 18.0 | 3/3 | 2.01 | 2173 |
| `qwen2.5-3b-vialpaca:q4_K_M` | 8.8 | 3.20 | 49 | 14.7 | 3/3 | 2.01 | 2173 |
