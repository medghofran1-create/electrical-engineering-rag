from pathlib import Path

from ollama import chat

from haystack.components.converters import PyPDFToDocument
from haystack.components.preprocessors import DocumentSplitter
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.components.retrievers.in_memory import InMemoryBM25Retriever


PDF_PATH = Path("pdfs/GET_Koch_Patzke_Gleichstromtechnik_V40.pdf")

# Load PDF
converter = PyPDFToDocument()
result = converter.run(sources=[PDF_PATH])
documents = result["documents"]

# Split PDF
splitter = DocumentSplitter(
    split_by="word",
    split_length=200,
    split_overlap=30
)

split_result = splitter.run(documents=documents)
chunks = split_result["documents"]

# Store chunks
document_store = InMemoryDocumentStore()
document_store.write_documents(chunks)

# Retriever
retriever = InMemoryBM25Retriever(document_store=document_store)

print("RAG Assistant Ready!")
print("Type exit to stop.\n")

while True:

    question = input("Question: ")

    if question.lower() == "exit":
        break

    search_result = retriever.run(
        query=question,
        top_k=3
    )

    context = "\n\n".join(
        doc.content for doc in search_result["documents"]
    )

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
        model="llama3.2:3b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    print("\nAnswer:")
    print(response["message"]["content"])
    print("\n" + "=" * 70 + "\n")
    
#Retriever
# ?
#context

#User
# ?
#question

#context + question
# ?
#prompt

#prompt
 #?
#Llama