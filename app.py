import os
import streamlit as st
from rag_engine import index_pdfs, answer_question

st.set_page_config(page_title="PDF RAG Assistant", page_icon="📄")
st.title("📄 PDF RAG Assistant")
st.caption("Ask grounded questions across uploaded PDFs using ChromaDB + Streamlit.")

with st.sidebar:
    st.header("Setup")
    api_key = st.text_input("Gemini API Key", type="password", value=os.getenv("GEMINI_API_KEY", ""))
    uploaded_files = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True)

    if st.button("Index PDFs", disabled=not uploaded_files):
        with st.spinner("Chunking and indexing PDFs..."):
            count = index_pdfs(uploaded_files)
        st.success(f"Indexed {count} chunks.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prompt = st.chat_input("Ask a question about your PDFs...")
if prompt:
    if not api_key:
        st.error("Add a Gemini API key in the sidebar or environment first.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching chunks..."):
            answer, sources = answer_question(prompt, api_key=api_key)
        st.markdown(answer)
        if sources:
            formatted = sorted({f"{s.get('source')} (p.{s.get('page')})" for s in sources})
            st.caption("Sources: " + ", ".join(formatted))

    st.session_state.messages.append({"role": "assistant", "content": answer})