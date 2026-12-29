# Vietnamese Research Assistant: Multi-Agent RAG on a 4 GB Laptop GPU

**English** · [Tiếng Việt](README.vi.md)

A question-answering system over a Vietnamese document collection, running entirely on a personal laptop with one quantized 3B model
(Qwen2.5-3B-Instruct, Q4_K_M). Answers cite the passages they rely on, and the system can refuse when the documents do not contain
enough information. This is my graduation project, covering the whole path: data, retrieval, agents, fine-tuning, evaluation and a demo.

**Tech stack:** Python · PyTorch · Hugging Face (Transformers, Datasets, Sentence-Transformers) · LoRA · llama.cpp/GGUF · Ollama ·
Pydantic · Streamlit · pytest

![Demo in full mode: the Critic flags errors in the draft and the system switches to a refusal](docs/images/full-critic-blocks.png)

*A real run; the interface is in Vietnamese. The question is "How do people who eat overly sweet food usually feel?", which the documents
do not answer. The Writer answers anyway, the Critic marks two sentences as not supported by the documents, and the Editor replaces the
draft with a refusal.*

## Highlights

- **Retrieval:** 23,341 chunks. I compared 3 embedding models, 4 chunk sizes and 3 search methods (dense, BM25, hybrid) before choosing.
  On the test split, the correct passage is in the top 5 for 90.8% of viQuAD questions (Wikipedia-style reading comprehension) and 98.2% of
  BKAI questions (news). Legal text is far lower, see Limitations.
- **Agents:** the Planner and Critic return schema-constrained JSON, with a fallback when the model gets it wrong. The pipeline has
  retries, a time limit, a cap on revision rounds, and logs of every step's input and output.
- **Fine-tuning:** 3 LoRA runs on a free Colab T4, each merged, quantized to GGUF and brought back to run on the laptop.
- **Evaluation:** 13 configurations and 1,755 answers, graded blind, with paired comparisons and bootstrap confidence intervals. The
  development set is separate from the test set, and selection criteria were fixed before the runs.
- **Engineering:** every module can be tested on its own, nearly 700 tests, fixed seeds, pinned data and model versions.

## Results: do multiple agents beat single-step RAG?

**With a 3B model, I saw no improvement.** The two approaches scored on par, and single-step RAG was 3.3–4.4× faster. The test set has 100
Vietnamese questions, scored from 0 to 100 by Claude Opus 5.6, a stronger external model.

| | Real retrieval (84 questions): full | single-step | Documents provided (100 questions): full | single-step |
|---|---:|---:|---:|---:|
| **Overall** | **45.1** | **45.6** | **60.2** | **60.7** |
| Robustness to noisy documents | 73.5 | 75.0 | 77.9 | 86.8 |
| Refusing when information is missing | 17.6 | 20.6 | 66.7 | 57.6 |
| Combining several documents | 29.9 | 28.2 | 35.5 | 37.0 |
| Seconds per question | 19.6 | 4.5 | 13.6 | 4.1 |

"Full" is the five-agent pipeline; when documents are provided, the Planner and Retriever are not needed. "Single-step" is the Writer alone
on the same source of documents.

- The overall difference (single-step minus full) is +0.5 points in both settings, with 95% confidence intervals of [−1.3, +2.7] and [−4.5, +5.3]. Read this as "no
  difference detected", not as "proven equal".
- Retrieval clearly helps: it scores 39.5 points higher than letting the model answer from memory [+28.1, +50.6], on 67 questions.
- I tried 9 improvements (7 prompt or configuration changes, 2 LoRA fine-tunes) on the separate development set: **0 of 9 met the criteria
  set in advance**. The simplest version stayed the default.
- The test set had already been used to find the weaknesses that led to those experiments, so it is not fully independent.

### What I learned

The figures in this section come from the development set and automatic metrics.

- **A checking agent must be more reliable than the agent it checks.** Sharing one 3B model, the Critic makes the same kinds of mistakes
  as the Writer: it accepted 9 of 10 wrong answers to trap questions (the documents look relevant but do not contain the answer), and
  sometimes rejected correct sentences.
- **Teaching a model to refuse is easy; teaching it when to refuse is hard.** The second fine-tune on RAG data raised the trap-question
  score from 23.5 to 82.4, but wrongly refused about 10% of answerable questions, so I did not use it.
- **Automatic scores can mislead.** The first fine-tune on RAG data gained 17.3 points, mostly from the group that combines several
  documents, where the model was copying them word for word. A "copy everything" baseline with no LLM also reached up to 100 points in that
  group.

Sources: [m6_summary.md](docs/results/m6_summary.md) and [m6d_summary.md](docs/results/m6d_summary.md) (main results),
[m6c_dev_results.md](docs/results/m6c_dev_results.md) and [m6c_v2_dev_results.md](docs/results/m6c_v2_dev_results.md) (fine-tuning),
[m2_retriever_test.csv](docs/results/m2_retriever_test.csv) (retrieval). The reports in `docs/` are written in Vietnamese.

## How AI was used

Claude Code wrote the code, tests and documentation in this repository, including this README: about 22,600 lines of Python in two weeks.
Every commit on `main` lists it as co-author. [CLAUDE.md](CLAUDE.md) (project rules) and [docs/session-prompts/](docs/session-prompts/)
(task briefs from M6a on) are kept here so you can see how it was directed.

- **What Claude did:** proposed designs and experiments, wrote the code, made the first pass over the evaluation labels, and drafted the
  analysis. Claude Opus 5.6 also graded the answers, in separate conversations and without seeing which configuration produced them.
- **What I decided:** the make-up of the refusal questions, which two improvement directions to try, whether to train a second time, and the
  demo's framework and two modes. I approved the selection criteria before each round of experiments, confirmed the labels of the test and
  development sets, ran the training on Colab and the grading sessions, and approved each merge.
- **What has not been checked by a person:** the grades, and the 245 trap questions Claude excluded from the fine-tuning data.

## Architecture

```mermaid
flowchart TB
    Q([Question]) --> P[Planner<br/>splits into sub-queries]
    P --> R[Retriever<br/>finds 5 passages]
    R --> W[Writer<br/>writes a draft]
    W --> C{Critic<br/>checks it}
    C -- errors found, max 2 rounds --> E[Editor<br/>revises]
    E --> C
    C -- no errors found --> A([Answer + citations])
```

The demo has two modes: **fast** (Retriever → Writer, the default) and **full** (all five agents, each step shown as it finishes).

| Decision | Reason |
|---|---|
| One shared model, one prompt per agent | a 4 GB GPU only fits one model (~2 GB of VRAM) |
| Encode questions on the CPU | leaves the GPU to the LLM; about 0.16 seconds per question |
| Exact search with NumPy, no vector database | 23 thousand chunks need only ~91 MB, and there are fewer parts to operate |
| Generating answers is separate from grading them | answers can be graded again without rerunning the model |
| Fast mode is the default | on-par scores, 3–4 times cheaper to run |

Full reasoning and measurements for each decision: [design-decisions.md](docs/design-decisions.md) (in Vietnamese).

## Requirements

- Windows, Python 3.10, [Ollama](https://ollama.com/download).
- An NVIDIA GPU with CUDA. Tested on an RTX 3050 Laptop 4 GB with 16 GB of RAM; not tested on other machines.
- About 12 GB of disk space, and a Hugging Face account.

## Installation

1. **Request access to the embedding model.** Open
   [GreenNode-Embedding-Large-VN-Mixed-V1](https://huggingface.co/GreenNode/GreenNode-Embedding-Large-VN-Mixed-V1), sign in and send a
   request. The authors approve requests manually, so do this first; steps 2–5 do not have to wait for it.

2. **Get the code and create a Python environment.**

   ```
   git clone https://github.com/dothanhtruc/Multi-Agent-Research-Writing-Assistant.git
   cd Multi-Agent-Research-Writing-Assistant
   python -m venv .venv
   .venv\Scripts\activate
   ```

3. **Install the CUDA build of PyTorch** (a download of several GB). Do this before step 4, otherwise `pip` picks the CPU-only build.

   ```
   pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
   ```

4. **Install the project and the demo interface.**

   ```
   pip install -e ".[retriever,demo]"
   ```

5. **Download and process the documents** (Vietnamese_RAG).

   ```
   python scripts/prepare_data.py --only vietnamese_rag
   ```

6. **Log in to Hugging Face**, once the request from step 1 is approved.

   ```
   hf auth login
   ```

7. **Build the document index**: about 6 minutes on the GPU, plus the time to download the embedding model (2.3 GB) on the first run. Do this
   before step 8 so the GPU has enough free memory. Building on a CPU is not supported.

   ```
   python scripts/build_index.py
   ```

8. **Download the language model** (1.9 GB).

   ```
   ollama pull qwen2.5:3b-instruct-q4_K_M
   ```

## Running the demo

```
python scripts/run_demo.py
```

The browser opens <http://127.0.0.1:8501>. The first load takes about half a minute. The interface and the documents are in Vietnamese, so
ask in Vietnamese: click an example question or type your own, choose a mode (*Nhanh* = fast, *Đầy đủ* = full), then click **Hỏi** (Ask).
Click a `[k]` citation to open the passage it refers to. Stop with Ctrl+C.

**Fast mode**, about 5 seconds: the Retriever finds the passages and the Writer answers with a citation.

![Fast mode giving a correct answer, with the cited passage open next to it](docs/images/fast-correct.png)

*The question is "What was South Korea's annual income per person in 1961?". The answer, less than 80 USD, matches the cited passage, which
opens next to it.*

**Full mode**, while it is running: finished steps appear one by one, and the current step is highlighted.

![Full mode in progress: Planner, Retriever and Writer are done, the Critic is running](docs/images/full-running.png)

*The Planner, Retriever and Writer have finished and the Critic is checking the draft. This is the same run as the screenshot at the top of
the page.*

From the command line: `python scripts/run_pipeline.py --config configs/m6b.yaml --question "..."` (leave out `--config` for the full
pipeline).

<details>
<summary><b>Troubleshooting</b></summary>

| Problem | Fix |
|---|---|
| Ollama is not running | Open the Ollama app, or run `ollama serve` in another window |
| The language model is missing | `ollama pull qwen2.5:3b-instruct-q4_K_M` |
| The index is missing | Do steps 5 and 7 |
| Error 401/403 when downloading the embedding model | The request from step 1 is not approved yet, or you have not run `hf auth login` |
| Out of VRAM while building the index | Run `ollama stop qwen2.5:3b-instruct-q4_K_M`, then build again |
| CUDA is reported as unavailable | Reinstall torch as in step 3; machines without an NVIDIA GPU are not supported |

</details>

## Limitations

- It only answers from its own document collection, and it **can be wrong**. "The Critic found no errors" does not mean the answer is
  correct:

  ![Full mode giving a wrong answer: the document is about Puerto Rico, the question is about Spain](docs/images/full-critic-misses.png)

  *The question asks for the name of an 1868 uprising in Spain; the retrieved document describes one in Puerto Rico. The Writer gives the
  Puerto Rican uprising as the answer and the Critic finds no error.*
- It often answers trap questions that the documents cannot answer, and misses points when it has to combine several documents.
- Retrieval on legal text could not be measured reliably (the correct passage is in the top 5 for 10.9% of questions), because many of the
  dataset's original labels are wrong.
- Scores come from Claude, the same model family that wrote the code, with no human grading to check them against.
- It handles one question at a time. The installation steps above have not been retested from a clean clone.

## Repository layout

| Folder | Contents |
|---|---|
| `src/core`, `src/data`, `src/retriever` | configuration, LLM calls, data, retrieval |
| `src/agents`, `src/pipeline` | the four LLM agents and the orchestration |
| `src/training`, `src/eval` | LoRA fine-tuning (Colab), evaluation |
| `src/app` | the demo interface (Streamlit) |
| `docs/` | [design decisions](docs/design-decisions.md), result tables, screenshots |

Running the tests: `pip install -e ".[dev]"`, then `pytest -m "not ollama"`.

## Sources and licenses

The [MIT license](LICENSE) covers **only the code** in this repository. It does not cover the models, the datasets, or the content in
`docs/results/` and `docs/images/` that comes from the datasets or was generated by a model. This repository does not distribute any model,
adapter or dataset.

| Component | License |
|---|---|
| [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) | [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE): non-commercial use only (research or evaluation) |
| [GreenNode-Embedding-Large-VN-Mixed-V1](https://huggingface.co/GreenNode/GreenNode-Embedding-Large-VN-Mixed-V1) | MIT, access must be requested |
| [sailor2/Vietnamese_RAG](https://huggingface.co/datasets/sailor2/Vietnamese_RAG): documents and evaluation questions | Apache-2.0; original data from ExpertQA, UIT-ViQuAD 2.0, ZALO Legal QA and BKNewsCorpus |
| [AITeamVN/EvalRAGData](https://huggingface.co/datasets/AITeamVN/EvalRAGData): model for the evaluation design | Apache-2.0 |
| [bkai-foundation-models/vi-alpaca](https://huggingface.co/datasets/bkai-foundation-models/vi-alpaca): one fine-tuning experiment | no license stated on the dataset page |

[`m6c_v2_expert_answers.jsonl`](docs/results/m6c_v2_expert_answers.jsonl) contains 182 answers **generated by Qwen2.5-3B-Instruct** from
Vietnamese_RAG questions and documents, used as data for the second fine-tune on RAG data. Some other tables in `docs/results/` also contain
answers from this model.
