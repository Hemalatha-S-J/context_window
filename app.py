
import streamlit as st
import re
import math
from collections import Counter

from groq import Groq
from pypdf import PdfReader

# ==================================
# 1. PAGE CONFIGURATION
# ==================================

st.set_page_config(
    page_title="Context Window RAG",
    page_icon="🤖"
)

st.title("Context Window + RAG Chatbot")
st.write("Upload PDF and ask questions.")

# ==================================
# 2. CONFIGURATION
# ==================================

MODEL = "openai/gpt-oss-120b"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

MAX_CONTEXT_CHARS = 12000
MAX_HISTORY_MESSAGES = 6

# ==================================
# 3. API KEY
# ==================================

api_key = st.sidebar.text_input(
    "Enter Groq API Key",
    type="password"
)

# ==================================
# 4. TEXT EXTRACTION
# ==================================

def extract_text(file):

    reader = PdfReader(file)

    text = ""

    for page in reader.pages:

        content = page.extract_text()

        if content:
            text += content + "\n"

    return text

# ==================================
# 5. TEXT CHUNKING
# ==================================

def split_text(text):

    chunks = []

    start = 0

    while start < len(text):

        end = start + CHUNK_SIZE

        chunk = text[start:end]

        if chunk.strip():
            chunks.append(chunk)

        start += CHUNK_SIZE - CHUNK_OVERLAP

    return chunks

# ==================================
# 6. TOKENIZATION
# ==================================

def tokenize(text):

    return re.findall(
        r"\b[a-zA-Z0-9]+\b",
        text.lower()
    )

# ==================================
# 7. CREATE VECTOR STORE
# ==================================

def create_vector_store(chunks):

    vectors = []

    for chunk in chunks:

        words = Counter(tokenize(chunk))

        vectors.append(words)

    return vectors

# ==================================
# 8. RETRIEVE RELEVANT CONTEXT
# ==================================

def retrieve_context(query):

    query_words = set(tokenize(query))

    vectors = st.session_state.index
    chunks = st.session_state.chunks

    scores = []

    for vector in vectors:

        overlap = query_words.intersection(
            vector.keys()
        )

        score = sum(
            1 + math.log(count)
            for word, count in vector.items()
            if word in overlap
        )

        scores.append(score)

    top_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )[:4]

    context = ""

    for idx in top_indices:

        if scores[idx] == 0:
            continue

        chunk = chunks[idx]

        if len(context) + len(chunk) <= MAX_CONTEXT_CHARS:
            context += chunk + "\n\n"

    return context

# ==================================
# 9. SESSION STATE
# ==================================

if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "index" not in st.session_state:
    st.session_state.index = None

if "history" not in st.session_state:
    st.session_state.history = []

# ==================================
# 10. PDF UPLOAD
# ==================================

uploaded_file = st.file_uploader(
    "Upload PDF",
    type=["pdf"]
)

if uploaded_file:

    if st.button("Process PDF"):

        with st.spinner("Processing PDF..."):

            try:

                text = extract_text(uploaded_file)

                if not text.strip():

                    st.error(
                        "No readable text found in PDF."
                    )

                else:

                    chunks = split_text(text)

                    vectors = create_vector_store(chunks)

                    st.session_state.chunks = chunks
                    st.session_state.index = vectors
                    st.session_state.history = []

                    st.success(
                        "PDF processed successfully!"
                    )

                    st.write(
                        "Total Chunks:",
                        len(chunks)
                    )

            except Exception as e:

                st.error(f"PDF Error: {e}")

# ==================================
# 11. CHATBOT
# ==================================

if st.session_state.index is not None:

    user_query = st.chat_input(
        "Ask anything about your PDF..."
    )

    if user_query:

        st.chat_message("user").write(
            user_query
        )

        if not api_key:

            st.error(
                "Please enter Groq API Key."
            )

        else:

            try:

                client = Groq(api_key=api_key)

                context = retrieve_context(
                    user_query
                )

                messages = [
                    {
                        "role": "system",
                        "content": (
                            "You are a helpful RAG assistant. "
                            "Answer using the provided document context. "
                            "If the answer is unavailable in the document, "
                            "say that clearly. Do not invent information."
                        )
                    }
                ]

                messages.extend(
                    st.session_state.history[
                        -MAX_HISTORY_MESSAGES:
                    ]
                )

                messages.append({
                    "role": "user",
                    "content": (
                        "Document Context:\n"
                        + context
                        + "\nQuestion:\n"
                        + user_query
                    )
                })

                with st.spinner("Generating answer..."):

                    response = client.chat.completions.create(
                        model=MODEL,
                        messages=messages,
                        max_completion_tokens=1024
                    )

                    answer = (
                        response.choices[0]
                        .message.content
                    )

                st.chat_message(
                    "assistant"
                ).write(answer)

                st.session_state.history.extend([
                    {
                        "role": "user",
                        "content": user_query
                    },
                    {
                        "role": "assistant",
                        "content": answer
                    }
                ])

                st.session_state.history = (
                    st.session_state.history[
                        -MAX_HISTORY_MESSAGES:
                    ]
                )

            except Exception as e:

                st.error(f"Groq API Error: {e}")

else:

    st.info(
        "Upload and process a PDF to start chatting."
    )
