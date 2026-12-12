# Local RAG Document Assistant

**Internship Category:** Part C — Retrieval-Augmented Generation (Week 3)  
**Domain:** Enterprise Knowledge Management & Document QA  
**Author:** Tikikrishna Mahanta (`tikikrishnam@gmail.com`)  
**Repository:** `https://github.com/tikikrishna-mahanta/week-3-bleep-rag-document-assistant`

---

## 1. Problem Statement & Objectives
Large Language Models frequently hallucinate when asked about private, domain-specific documents not present in their pretraining weights. This project implements a fully local Retrieval-Augmented Generation (RAG) system that grounds answers strictly in uploaded PDF, TXT, and Markdown documents with page-level citations.

**Objectives:**
* Ingest multi-format documents (`PDF`, `TXT`, `MD`) and split text into overlapping segments with source and page metadata.
* Generate dense semantic embeddings locally using `sentence-transformers` (`all-MiniLM-L6-v2`) and index normalized vectors for fast cosine similarity search.
* Enforce a cosine similarity threshold (`0.32`) prior to generation so out-of-scope queries are safely rejected without hallucination.
* Synthesize grounded answers using `google/flan-t5-base` and display expandable source citations inside a Streamlit web interface.

---

## 2. System Architecture & Stack
* **Document Parsing:** `pypdf`
* **Dense Embeddings:** `sentence-transformers` (`all-MiniLM-L6-v2`, 384-dimensional normalized vectors)
* **Vector Index:** Persistent NumPy L2-normalized embedding matrix (`vectorstore/embeddings.npy`) + metadata store (`vectorstore/chunks.pkl`)
* **Generator Model:** Hugging Face `transformers` (`google/flan-t5-base`)
* **Frontend & Evaluation:** `streamlit`, `pandas`, `matplotlib`

---

## 3. Repository Structure
```text
week3-rag-document-assistant/
├── data/
│   └── college_ai_policy_and_handbook.txt
├── reports/
│   └── project_report.pdf
├── results/
│   ├── rag_evaluation.csv
│   ├── rag_in_scope.png
│   ├── rag_out_of_scope.png
│   └── retrieval_scores.png
├── src/
│   ├── app.py
│   └── rag_pipeline.py
├── tests/
├── vectorstore/
│   ├── chunks.pkl
│   └── embeddings.npy
├── .gitignore
├── README.md
└── requirements.txt