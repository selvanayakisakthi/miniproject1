import os
import streamlit as st
from dotenv import load_dotenv
from transformers import pipeline
import fitz  # PyMuPDF
import re

# Load env
load_dotenv()
hf_token = os.getenv("HF_TOKEN")

st.set_page_config(page_title="Granite Chatbot + PDF", page_icon="🤖", layout="centered")
st.title("Clear your Doubts")

# Load model
@st.cache_resource
def load_model():
    return pipeline(
        "text-generation",
        model="ibm-granite/granite-3.0-2b-instruct",
        token=hf_token
    )

generator = load_model()

# Session state
if "history" not in st.session_state:
    st.session_state.history = []
if "pages" not in st.session_state:
    st.session_state.pages = []  # list of page texts

# Sidebar: PDF Upload
st.sidebar.header("Upload PDF")
uploaded_file = st.sidebar.file_uploader("Choose a PDF file", type=["pdf"])

if uploaded_file:
    pdf_bytes = uploaded_file.read()
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        pages = []
        for i, page in enumerate(doc):
            text = page.get_text()
            if text:
                pages.append((i + 1, text.strip()))  # (page_no, text)
        st.session_state.pages = pages
        st.sidebar.success(f"✅ Extracted {len(pages)} pages.")
    except Exception as e:
        st.sidebar.error("Failed to extract PDF text: " + str(e))

# --- Helper Functions ---
def find_relevant_page(query, pages):
    """Return the page most relevant to query (basic keyword search)."""
    query_words = query.lower().split()
    best_score, best_page, snippet = 0, None, ""
    for page_no, text in pages:
        score = sum(text.lower().count(word) for word in query_words)
        if score > best_score:
            best_score = score
            best_page = page_no
            snippet = text[:500]  # preview first 500 chars
    return best_page, snippet

def highlight_keywords(text, query):
    """Highlight query keywords in response."""
    for word in set(query.split()):
        if len(word) > 3:  # ignore short words
            text = re.sub(rf"\b({re.escape(word)})\b", r"**\1**", text, flags=re.IGNORECASE)
    return text

# --- Chat Input ---
user_input = st.chat_input("Ask a question about the document...")

if user_input:
    st.session_state.history.append(("user", user_input))

    context_text = ""
    ref_page, ref_snippet = None, ""
    if st.session_state.pages:
        ref_page, ref_snippet = find_relevant_page(user_input, st.session_state.pages)
        if ref_page:
            context_text = f"Document (Page {ref_page}): {ref_snippet}\n\n"

    # Prompt construction
    prompt = (
        f"{context_text}"
        f"User: {user_input}\n"
        f"Assistant: Please answer based on the document if possible. "
        f"Provide clear explanation."
    )

    with st.spinner("Thinking..."):
        outputs = generator(
            prompt,
            max_new_tokens=250,
            temperature=0.3,
            do_sample=False
        )
        generated_text = outputs[0]["generated_text"]

    if "Assistant:" in generated_text:
        response = generated_text.split("Assistant:")[-1].strip()
    else:
        response = generated_text[len(prompt):].strip() if generated_text.startswith(prompt) else generated_text

    # Highlight keywords
    response = highlight_keywords(response, user_input)

    # Add citation info
    if ref_page:
        response += f"\n\n📖 Reference: Page {ref_page}"

    st.session_state.history.append(("assistant", response))
    


# --- Display Chat ---
for role, text in st.session_state.history:
    if role == "user":
        st.chat_message("user").markdown(text)
    else:
        st.chat_message("assistant").markdown(text)
       


# Optional: full doc
with st.expander("📄 Show full extracted PDF text (page-wise)"):
    if st.session_state.pages:
        for page_no, text in st.session_state.pages:
            st.markdown(f"**Page {page_no}**\n{text[:2000]}{'...' if len(text) > 2000 else ''}")
if st.session_state.history:
    chat_text = "\n\n".join([f"{role.upper()}: {text}" for role, text in st.session_state.history])
    st.download_button("📥 Download Chat", chat_text, file_name="chat_history.txt")
def highlight_in_snippet(snippet, query):
    for word in set(query.split()):
        if len(word) > 3:
            snippet = re.sub(rf"\b({re.escape(word)})\b", r"**\1**", snippet, flags=re.IGNORECASE)
    return snippet
# --- Summarization Mode ---
if st.session_state.pages:
    if st.button("✂️ Summarize Document"):
        with st.spinner("Summarizing the document..."):
            # Collect limited text (avoid too long input)
            full_text = " ".join([text for _, text in st.session_state.pages])
            full_text = full_text[:3000]  # limit to 3000 chars for efficiency

            prompt = (
                f"Summarize the following document in simple, clear points:\n\n{full_text}\n\nSummary:"
            )

            outputs = generator(
                prompt,
                max_new_tokens=300,
                temperature=0.5,
                do_sample=False
            )
            summary = outputs[0]["generated_text"]

            if "Summary:" in summary:
                summary = summary.split("Summary:")[-1].strip()

            st.subheader("📑 Document Summary")
            st.write(summary)