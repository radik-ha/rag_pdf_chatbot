import streamlit as st
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
import google.generativeai as genai
import os
from dotenv import load_dotenv

# ---------------- Setup ----------------
load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
llm = genai.GenerativeModel("gemini-2.5-flash")

model = SentenceTransformer("all-MiniLM-L6-v2")

# ---------------- Session State ----------------
if "index" not in st.session_state:
    st.session_state.index = None
    st.session_state.chunks = []

# ---------------- Functions ----------------

# Extract text from PDF
def extract_pdf(file):
    reader = PdfReader(file)
    text = ""

    for page in reader.pages:
        try:
            content = page.extract_text()
            if content:
                text += content + "\n"
        except:
            pass

    return text.strip()

# Chunk text safely
def chunk_text(text, size=200):
    words = text.split()
    chunks = [" ".join(words[i:i+size]) for i in range(0, len(words), size)]
    return [c for c in chunks if c.strip()]

# Build FAISS index safely
def build_index(text):
    chunks = chunk_text(text)

    if not chunks:
        return None, []

    embeddings = [model.encode(c) for c in chunks if c.strip()]

    if len(embeddings) == 0:
        return None, []

    embeddings = np.array(embeddings).astype("float32")

    index = faiss.IndexFlatL2(embeddings.shape[-1])
    index.add(embeddings)

    return index, chunks

# Retrieve relevant chunk
def retrieve(query):
    index = st.session_state.index
    chunks = st.session_state.chunks

    if index is None or len(chunks) == 0:
        return ""

    q_emb = model.encode(query).astype("float32")
    D, I = index.search(np.array([q_emb]), 1)

    return chunks[I[0][0]]

# Generate answer
def get_answer(query):
    context = retrieve(query)

    if not context:
        return "⚠️ Upload a valid PDF first."

    prompt = f"""
Answer ONLY using the context below.
If the answer is not present, say "Not found".

Context:
{context}

Question: {query}
"""

    try:
        response = llm.generate_content(prompt)

        if hasattr(response, "text") and response.text:
            return response.text.strip()
        else:
            return "No answer generated."

    except Exception as e:
        return f"Error: {str(e)}"

# ---------------- UI ----------------

st.set_page_config(page_title="RAG PDF Chatbot", layout="centered")

st.markdown("""
<h1 style='text-align:center;color:#4CAF50;'>📄 RAG PDF Chatbot</h1>
<p style='text-align:center;'>Ask questions from your uploaded PDF</p>
""", unsafe_allow_html=True)

uploaded_file = st.file_uploader("📤 Upload a PDF", type=["pdf"])

if uploaded_file:
    with st.spinner("Processing PDF..."):
        text = extract_pdf(uploaded_file)

        if not text:
            st.error("❌ No readable text found in PDF (maybe scanned)")
        else:
            index, chunks = build_index(text)

            if index is None:
                st.error("❌ Failed to process document")
            else:
                st.session_state.index = index
                st.session_state.chunks = chunks
                st.success("✅ PDF processed successfully!")

# Chat UI
if "messages" not in st.session_state:
    st.session_state.messages = []

st.subheader("💬 Chat")

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input
query = st.chat_input("Ask something from your PDF...")

if query:
    # User message
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    # Bot response
    answer = get_answer(query)

    st.session_state.messages.append({"role": "assistant", "content": answer})
    with st.chat_message("assistant"):
        st.markdown(answer)