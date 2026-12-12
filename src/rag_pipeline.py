import os
import time
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

os.makedirs("data", exist_ok=True)
os.makedirs("vectorstore", exist_ok=True)
os.makedirs("results", exist_ok=True)

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
LLM_MODEL_NAME = "google/flan-t5-base"


class LocalRAGPipeline:
    def __init__(self):
        print("Loading embedding model...")
        self.embedder = SentenceTransformer(EMBED_MODEL_NAME)
        print("Loading local generator model (flan-t5-base)...")
        self.tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_NAME)
        self.llm = AutoModelForSeq2SeqLM.from_pretrained(LLM_MODEL_NAME)
        self.embeddings = None
        self.chunks = []

    def chunk_text(self, text, source_name, page_num, chunk_size=450, overlap=80):
        words = text.split()
        step = max(1, chunk_size - overlap)
        items = []
        for i in range(0, len(words), step):
            segment = " ".join(words[i : i + chunk_size]).strip()
            if len(segment) > 40:
                items.append({
                    "text": segment,
                    "source": source_name,
                    "page": page_num
                })
        return items

    def ingest_documents(self, folder_path="data"):
        all_chunks = []
        for fname in os.listdir(folder_path):
            fpath = os.path.join(folder_path, fname)
            if fname.lower().endswith(".pdf"):
                reader = PdfReader(fpath)
                for idx, page in enumerate(reader.pages):
                    txt = page.extract_text() or ""
                    all_chunks.extend(self.chunk_text(txt, fname, idx + 1))
            elif fname.lower().endswith(".txt") or fname.lower().endswith(".md"):
                with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                    all_chunks.extend(self.chunk_text(f.read(), fname, 1))

        if not all_chunks:
            raise ValueError("No readable PDF/TXT/MD files found in data/ folder.")

        self.chunks = all_chunks
        embs = self.embedder.encode([c["text"] for c in self.chunks], convert_to_numpy=True)
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        self.embeddings = embs / np.maximum(norms, 1e-10)

        np.save("vectorstore/embeddings.npy", self.embeddings)
        with open("vectorstore/chunks.pkl", "wb") as f:
            pickle.dump(self.chunks, f)
        print(f"Indexed {len(self.chunks)} chunks from {folder_path}/")

    def load_index(self):
        self.embeddings = np.load("vectorstore/embeddings.npy")
        with open("vectorstore/chunks.pkl", "rb") as f:
            self.chunks = pickle.load(f)

    def query(self, question, top_k=3, min_score=0.32):
        start_t = time.time()
        q_emb = self.embedder.encode([question], convert_to_numpy=True)
        q_emb = q_emb / np.maximum(np.linalg.norm(q_emb, axis=1, keepdims=True), 1e-10)

        scores = np.dot(self.embeddings, q_emb[0])
        top_indices = np.argsort(scores)[::-1][:top_k]

        retrieved = []
        for idx in top_indices:
            score = float(scores[idx])
            if score >= min_score:
                item = dict(self.chunks[idx])
                item["score"] = score
                retrieved.append(item)

        top_score = round(float(scores[top_indices[0]]), 4) if len(top_indices) else 0.0

        if not retrieved:
            return {
                "answer": "I could not find relevant information in the uploaded documents to answer this question.",
                "sources": [],
                "latency_sec": round(time.time() - start_t, 3),
                "top_score": top_score
            }

        context = "\n\n".join(
            [f"[{r['source']} - Page {r['page']}]: {r['text']}" for r in retrieved]
        )
        prompt = (
            "Answer the question strictly using only the provided context. "
            "If the answer is not in the context, say 'Not found in documents.'\n\n"
            f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
        )

        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
        outputs = self.llm.generate(**inputs, max_new_tokens=150, num_beams=2)
        answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        return {
            "answer": answer,
            "sources": retrieved,
            "latency_sec": round(time.time() - start_t, 3),
            "top_score": top_score
        }


if __name__ == "__main__":
    sample_path = "data/college_ai_policy_and_handbook.txt"
    if not os.listdir("data"):
        with open(sample_path, "w", encoding="utf-8") as f:
            f.write(
                "BLEEP Education AI Internship Handbook 2026\n"
                "1. Program Structure: The 4-week internship covers Machine Learning in Week 1, "
                "Deep Learning in Week 2, Retrieval-Augmented Generation (RAG) in Week 3, and "
                "Agentic AI Workflows in Week 4.\n"
                "2. Submission Guidelines: Interns must maintain an individual public GitHub repository "
                "for each project containing clean source code, a README.md file, requirements.txt, "
                "evaluation metrics, and an 8 to 12 page PDF project report inside the reports/ folder.\n"
                "3. Hardware Recommendations: CPU-only laptops with 8GB to 16GB RAM should use "
                "lightweight embeddings such as all-MiniLM-L6-v2, cosine vector indexing, and compact "
                "models like flan-t5-base for fast local inference.\n"
                "4. Evaluation Metrics: RAG pipelines are evaluated on retrieval similarity score, "
                "answer faithfulness to source context, out-of-scope refusal accuracy, and end-to-end latency."
            )

    rag = LocalRAGPipeline()
    rag.ingest_documents("data")

    test_questions = [
        ("What topics are covered across the 4 weeks of the internship?", "In-Scope"),
        ("Where should the PDF project report be stored in the GitHub repository?", "In-Scope"),
        ("Which embedding model and generator are recommended for CPU laptops?", "In-Scope"),
        ("What is the current stock price of NVIDIA today?", "Out-of-Scope")
    ]

    records = []
    for q, q_type in test_questions:
        res = rag.query(q)
        records.append({
            "Question": q,
            "Type": q_type,
            "Top_Similarity": res["top_score"],
            "Latency_Sec": res["latency_sec"],
            "Answer": res["answer"]
        })
        print(f"\nQ ({q_type}): {q}\nA: {res['answer']} (Score: {res['top_score']}, {res['latency_sec']}s)")

    df = pd.DataFrame(records)
    df.to_csv("results/rag_evaluation.csv", index=False)

    plt.figure(figsize=(8, 4))
    plt.bar([f"Q{i+1} ({t})" for i, t in enumerate(df["Type"])], df["Top_Similarity"], color=["#2e7d32", "#2e7d32", "#2e7d32", "#c62828"])
    plt.axhline(0.32, color="black", linestyle="--", label="Retrieval Threshold (0.32)")
    plt.title("RAG Retrieval Similarity Scores (In-Scope vs Out-of-Scope)")
    plt.ylabel("Cosine Similarity")
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/retrieval_scores.png")
    plt.close()
    print("\nSaved results/rag_evaluation.csv and results/retrieval_scores.png!")