import os
import streamlit as st
from rag_pipeline import LocalRAGPipeline

st.set_page_config(page_title="Local RAG Document Assistant", page_icon="📚", layout="centered")

@st.cache_resource
def get_rag():
    rag = LocalRAGPipeline()
    if os.path.exists("vectorstore/embeddings.npy"):
        rag.load_index()
    return rag

rag = get_rag()

st.title("📚 Local RAG Document Assistant")
st.write("Upload PDF or TXT documents, index them locally with semantic embeddings, and ask grounded questions with source citations.")

with st.sidebar:
    st.header("1. Upload Knowledge Base")
    uploaded_files = st.file_uploader("Upload PDF or TXT files", type=["pdf", "txt", "md"], accept_multiple_files=True)
    if uploaded_files and st.button("Build / Update Vector Index", type="primary"):
        os.makedirs("data", exist_ok=True)
        for uf in uploaded_files:
            with open(os.path.join("data", uf.name), "wb") as f:
                f.write(uf.getbuffer())
        with st.spinner("Chunking and embedding documents..."):
            rag.ingest_documents("data")
        st.success(f"Indexed {len(rag.chunks)} text chunks!")

st.header("2. Ask a Question")
question = st.text_input("Enter your question about the indexed documents:", placeholder="e.g., What are the submission guidelines for the internship?")

if st.button("Ask Assistant", type="primary") and question.strip():
    if rag.embeddings is None:
        st.warning("Please upload documents or run `python src/rag_pipeline.py` first to build the index.")
    else:
        with st.spinner("Retrieving context and generating answer..."):
            result = rag.query(question)

        st.subheader("Answer")
        st.success(result["answer"])
        st.caption(f"Top Similarity Score: {result['top_score']} | Response Time: {result['latency_sec']}s")

        if result["sources"]:
            st.subheader("Retrieved Source Citations")
            for idx, src in enumerate(result["sources"], 1):
                with st.expander(f"Source {idx}: {src['source']} (Page {src['page']}) — Similarity: {src['score']:.4f}"):
                    st.write(src["text"])