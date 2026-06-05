from pathlib import Path

from haystack.components.converters import PyPDFToDocument
from haystack.components.preprocessors import DocumentSplitter
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.components.retrievers.in_memory import InMemoryBM25Retriever

# 1. Convert PDF to Document
converter = PyPDFToDocument()

result = converter.run(
    sources=[Path("pdfs/GET_Koch_Patzke_Gleichstromtechnik_V40.pdf")]
)

documents = result["documents"]

# 2. Split Document into chunks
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

# 4. Search chunks
retriever = InMemoryBM25Retriever(document_store=document_store)

#question = "Ohmsches Gesetz"
question = input("Ask a question about the PDF: ")
search_result = retriever.run(query=question, top_k=3)

# 5. Print results
print("Question:", question)
print("Found documents:", len(search_result["documents"]))

for i, doc in enumerate(search_result["documents"], start=1):
    print(f"\n--- Result {i} ---")
    print(doc.content[:700])