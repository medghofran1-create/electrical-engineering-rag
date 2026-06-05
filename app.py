import streamlit as st

from assistant_embeddings import (
    PDF_PATH,
    load_pdf,
    split_documents,
    build_retriever,
    retrieve_context,
    generate_answer,
)


@st.cache_resource
def setup_rag():
    documents = load_pdf(PDF_PATH)
    chunks = split_documents(documents)
    retriever, text_embedder = build_retriever(chunks)
    return retriever, text_embedder


st.title("ganara ai")
st.write("ganari will help u")

retriever, text_embedder = setup_rag()

question = st.text_input("Ask a question:")

if question:
    with st.spinner("Thinking..."):
        context = retrieve_context(
            retriever,
            text_embedder,
            question
        )

        answer = generate_answer(
            question,
            context
        )

    st.subheader("Answer")
    st.write(answer)