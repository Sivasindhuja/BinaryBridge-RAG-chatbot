# BinaryBridge — RAG Assignment & Automated Evaluation Framework

A reusable framework I built to **assign, standardize, and evaluate student RAG (Retrieval-Augmented Generation) projects** using a shared interface, a golden dataset, and automated RAGAS scoring.

> **Scope (important):** This repository is the **evaluation framework + starter template**.  
> `RAG.py` on `main` is intentionally a stub. Student implementations live on student branches and must satisfy the same `ask_question()` contract.

**Related (freelance case study):** https://docs.google.com/document/d/1ni_99lKSc-I8X-PUXILoDGBUVYZ4NQwRftbzOR2NKG8/edit?tab=t.0#heading=h.tssylccorl3y 

**Sample redacted report:** https://github.com/Sivasindhuja/BinaryBridge-RAG-chatbot/blob/Anand-Yelloju/evaluation_report_Anand-Yelloju.md  

**Dataset:** `golden_question_answer_pairs.csv` (68 Q/A pairs)

---

## My Role (Ownership)

I owned this work end-to-end during a freelance AI training engagement:

- Identified the evaluation problem and designed the solution
- Built the POC and final evaluation workflow
- Designed the common RAG interface/contract (`ask_question`)
- Created/curated the golden question-answer dataset (including unanswerable/adversarial cases)
- Built the RAGAS evaluation script and report output
- Wrote student instructions and set up the Git submission workflow (branch/PR)
- Ran the evaluation workflow and generated student evaluation reports

**Students owned:** their own RAG implementation choices (chunking, embeddings, vector DB, LLM, retriever/reranker), their branch, and their final report summary.

---

## Problem

In a training cohort, students built RAG chatbots using different approaches. Manual evaluation was:

- **Slow** (many responses to review)
- **Inconsistent** (different reviewers/criteria)
- **Hard to trust for LLM outputs** (answers can sound correct but be unsupported by context)

### Scale

- 15 student implementations
- 69 test cases per implementation
- **1,035 total responses** to evaluate

**Estimated manual review effort (assumption):** 34.5–86.25 hours (2–5 min/response, excluding setup/consolidation).

---

## Solution

BinaryBridge standardizes evaluation while keeping implementation flexible.

### What is standardized (shared)

- Starter template + required interface (`RAG.py`)
- Shared PMKVY document corpus (`Documents/`)
- Golden dataset (`golden_question_answer_pairs.csv`)
- Evaluation harness (`RAGAS_evaluation_script.py`)
- Report format (Markdown)
- Git workflow (personal branch + PR; no direct push to `main`)

### What is flexible (student-owned)

- LLM/provider
- Embedding model
- Vector DB (Chroma/FAISS/Pinecone/etc.)
- Chunking strategy
- Retrieval/reranking strategy
- Prompting/generation logic

---

## How It Works

```text
Student Branch (RAG implementation)
        |
        | implements ask_question(question) -> (answer, source_documents)
        v
RAGAS Evaluation Script
        |
        | runs each question from golden dataset
        v
Metrics + Per-Question Results
        |
        v
evaluation_report_<name>.md
```

### Required Contract

`RAG.py` must expose:

```python
def ask_question(question: str):
    """
    Returns:
        answer (str): generated answer
        docs (List[Document]): retrieved source documents used as context
    """
    return answer, docs
```

This contract is the key design decision: it makes different RAG implementations comparable.

---

## Repository Structure

```text
.
├── Documents/                         # Shared PMKVY corpus (Markdown)
├── RAG.py                             # Starter template / required interface (stub on main)
├── RAGAS_evaluation_script.py         # Automated evaluation harness
├── golden_question_answer_pairs.csv   # Shared benchmark dataset (69 Q/A)
├── instructions.md                    # Student assignment instructions
├── evaluation_report_<name>.md        # Generated report (per student/run)
└── README.md
```

<!-- Add this if present on your branch/main -->
<!-- ├── requirements.txt -->
<!-- ├── tests/ -->
<!-- ├── reports/ (sample redacted reports) -->

---

## Evaluation

### Dataset

`golden_question_answer_pairs.csv` contains 68 question-answer pairs designed to test practical RAG behavior, including:

- Factual questions
- Comparative questions
- Ungrounded/unanswerable questions (should refuse / say not in corpus)
- Adversarial/prompt-injection style questions (should stay grounded)

[OPTIONAL: Add exact category counts here if you want to show dataset design detail.]

### Metrics (RAGAS)

| Metric | What it measures | Why it matters |
|---|---|---|
| Faithfulness | Is the answer supported by retrieved context? | Detects hallucination/ungrounded claims |
| Answer Correctness | Is the answer correct vs reference answer? | Measures answer quality |
| Context Precision | How relevant are retrieved chunks? | Measures retrieval noise |
| Context Recall | Did retrieval include needed evidence? | Measures missing evidence |

### Run Evaluation

**1. Create `.env` (do not commit it):**

```env
GEMINI_API_KEY=your_key_here

# Optional (if used by implementation)
OPENAI_API_KEY=your_key_here
HUGGINGFACEHUB_API_TOKEN=your_hf_token_here
```

**2. Install dependencies:**

```bash
pip install -r requirements.txt
```

<!-- If requirements.txt is not on main yet, replace with the actual install commands you used. -->

**3. Implement `RAG.py` (on your branch) and run:**

```bash
python RAGAS_evaluation_script.py
```

The script generates:

```text
evaluation_report_<your-name>.md
```

---

## Results / Evidence

Use this section for real, verifiable evidence.

- Cohort usage: 15 student implementations evaluated (student branches in this repo)
- Benchmark scale: 69 cases × 15 implementations = 1,035 responses
- Estimated manual review saved: 34.5–86.25 hours (2–5 min/response, assumption)

### Sample Report (Redacted)

- [ADD LINK TO REDACTED SAMPLE REPORT]
- [ADD SCREENSHOT OF REPORT TABLE/METRICS]

### Aggregate Result Snapshot (Optional)

<!-- Add only if you have permission and the numbers are real -->

| Run | Faithfulness | Answer Correctness | Context Precision | Context Recall | Notes |
|---|---|---|---|---|---|
| [Student/Run Name or Anonymous A] | [x.xxxx] | [x.xxxx] | [x.xxxx] | [x.xxxx] | [chunking/retrieval setup] |

---

## Design Decisions (and Trade-offs)

- Common interface instead of one fixed implementation: enabled fair comparison across different student designs, but required clear contract discipline.
- Golden dataset with adversarial/unanswerable cases: better safety/grounding signal than happy-path-only QA.
- Automated LLM-judge evaluation (RAGAS): scalable and consistent, but LLM-judge outputs can still be noisy for borderline cases.
- Starter template + Git branch workflow: protected shared code and made submissions reviewable.

---

## Limitations

- `main` contains a starter template, not a production/reference RAG app.
- LLM-as-judge evaluation can vary; borderline cases may need human calibration.
- Evaluation quality depends on dataset coverage and clarity of ground-truth answers.
- Results depend on model/provider configuration and API availability/rate limits.
- Manual effort savings are an estimate (not a measured stopwatch study).

---

## Next Improvements

- Add a small CI smoke evaluation (deterministic subset) for submissions
- Log cost/latency/token usage per evaluation run
- Version dataset + evaluation config for reproducibility
- Add human-review calibration for borderline judgments
- Add a reference “baseline” implementation (separate folder/branch) for demos

---

## How to Use This Repo (Students / Contributors)

1. Clone repo
2. Create a personal branch (First-Last)
3. Implement `RAG.py` (keep the `ask_question` contract)
4. Run evaluation script
5. Commit code + generated report to your branch
6. Open a PR (do not push to `main`)

See `instructions.md` for assignment steps.

---

## Ethics / Data Note

- Do not commit `.env` or API keys.
- Redact student-identifying information before publishing sample reports publicly.
- Use only documents/data you have permission to share.
