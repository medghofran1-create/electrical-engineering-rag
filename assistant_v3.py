from pathlib import Path

from ollama import chat

from haystack.components.converters import PyPDFToDocument
from haystack.components.preprocessors import DocumentSplitter
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.components.retrievers.in_memory import InMemoryBM25Retriever


PDF_PATH = Path("pdfs/GET_Koch_Patzke_Gleichstromtechnik_V40.pdf")
MODEL_NAME = "llama3.2:3b"


def load_pdf(pdf_path):
    converter = PyPDFToDocument()
    result = converter.run(sources=[pdf_path])
    return result["documents"]


def split_documents(documents):
    splitter = DocumentSplitter(
        split_by="word",
        split_length=200,
        split_overlap=30
    )
    result = splitter.run(documents=documents)
    return result["documents"]


def build_retriever(chunks):
    document_store = InMemoryDocumentStore()
    document_store.write_documents(chunks)

    retriever = InMemoryBM25Retriever(document_store=document_store)
    return retriever


def retrieve_context(retriever, question):
    search_result = retriever.run(query=question, top_k=3)

    context = "\n\n".join(
        doc.content for doc in search_result["documents"]
    )

    return context


def generate_answer(question, context):
    prompt = f"""
You are a helpful electrical engineering tutor.
Answer the question using the context below.
If the question has spelling mistakes, infer the intended meaning.
If the context is relevant, answer clearly and simply.

Context:
{context}

Question:
{question}

Answer:
"""

    response = chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response["message"]["content"]


def main():
    print("Loading PDF...")
    documents = load_pdf(PDF_PATH)

    print("Splitting documents...")
    chunks = split_documents(documents)

    print("Building retriever...")
    retriever = build_retriever(chunks)

    print("RAG Assistant Ready!")
    print("Type exit to stop.\n")

    while True:
        question = input("Question: ")

        if question.lower() == "exit":
            break

        context = retrieve_context(retriever, question)
        answer = generate_answer(question, context)

        print("\nAnswer:")
        print(answer)
        print("\n" + "=" * 70 + "\n")


if __name__ == "__main__":
    main()