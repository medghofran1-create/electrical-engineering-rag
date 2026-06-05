from pathlib import Path

from haystack.components.converters import PyPDFToDocument
from haystack.components.preprocessors import DocumentSplitter
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.components.retrievers.in_memory import InMemoryBM25Retriever


PDF_PATH = Path("pdfs/GET_Koch_Patzke_Gleichstromtechnik_V40.pdf")


# 1. Convert PDF
converter = PyPDFToDocument()
result = converter.run(sources=[PDF_PATH])
documents = result["documents"]

# 2. Split into chunks
splitter = DocumentSplitter(
    split_by="word",
    split_length=200,
    split_overlap=30
)

split_result = splitter.run(documents=documents)
chunks = split_result["documents"]

# 3. Store chunks
document_store = InMemoryDocumentStore()
document_store.write_documents(chunks)

# 4. Create retriever
retriever = InMemoryBM25Retriever(document_store=document_store)

print("Electrical Engineering PDF Assistant is ready.")
print("Type 'exit' to stop.\n")

while True:
    question = input("Ask a question: ")

    if question.lower() == "exit":
        break

    search_result = retriever.run(query=question, top_k=3)

    print("\nTop answers from your PDF:")

    for i, doc in enumerate(search_result["documents"], start=1):
        print(f"\n--- Result {i} ---")
        print(doc.content[:700])

    print("\n" + "=" * 60 + "\n")