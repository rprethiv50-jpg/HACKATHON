import streamlit as st
import fitz  # PyMuPDF
import os
from huggingface_hub import InferenceClient

# ---- Hugging Face + IBM Granite ----
# HY = os.getenv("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")  # set your token in env
client = InferenceClient("ibm-granite/granite-3.3-2b-instruct", token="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")


# ---- PDF/Text Processing ----
def extract_text_from_pdf(file) -> str:
    doc = fitz.open(stream=file.read(), filetype="pdf")
    text = ""
    for page in doc:    
        text += page.get_text("text") + "\n"
    return text.strip()

def chunk_text(text, chunk_size=500):
    words = text.split()
    return [" ".join(words[i:i+chunk_size]) for i in range(0, len(words), chunk_size)]

# ---- Granite Query ----
def granite_query(prompt: str, max_new_tokens=200):
    response = client.text_generation(prompt, max_new_tokens=max_new_tokens)
    return response

# ---- Streamlit UI ----
st.title("📘 AI StudyMate (Hackathon Edition)")

uploaded_file = st.file_uploader("Upload a PDF or TXT file", type=["pdf", "txt"])

if uploaded_file:
    if uploaded_file.type == "application/pdf":
        text = extract_text_from_pdf(uploaded_file)
    else:
        text = uploaded_file.read().decode("utf-8")

    st.success("File uploaded and text extracted!")
    st.write("### Preview:", text[:1000], "...")

    chunks = chunk_text(text)

    query = st.text_input("Ask a question about the document:")
    if query:
        # Use first 2 chunks for context (simple demo)
        context = " ".join(chunks[:2])
        prompt = f"Answer based on the text:\n\n{context}\n\nQ: {query}\nA:"
        answer = granite_query(prompt)
        st.write("### Answer:", answer)

    if st.button("Summarize Document"):
        prompt = f"Summarize the following text in simple study notes:\n\n{text[:3000]}"
        summary = granite_query(prompt, max_new_tokens=300)
        st.write("### Summary:", summary)

    if st.button("Generate Flashcards"):
        prompt = f"Create 5 flashcards (question-answer pairs) from this study material:\n\n{text[:3000]}"
        flashcards = granite_query(prompt, max_new_tokens=400)
        st.write("### Flashcards:\n", flashcards)
