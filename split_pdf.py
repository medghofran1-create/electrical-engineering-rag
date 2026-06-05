from pathlib import Path

from haystack.components.converters import PyPDFToDocument
from haystack.components.preprocessors import DocumentSplitter

# Convert PDF to Document
converter = PyPDFToDocument()

result = converter.run(
    sources=[
        Path("pdfs/GET_Koch_Patzke_Gleichstromtechnik_V40.pdf")
    ]
)

documents = result["documents"]

# Split Document into chunks
splitter = DocumentSplitter(
    split_by="word",
    split_length=200,
    split_overlap=30
)

split_result = splitter.run(documents=documents)

chunks = split_result["documents"]

print("Original documents:", len(documents))
print("Chunks:", len(chunks))

print("\nFirst chunk:\n")
print(chunks[0].content)