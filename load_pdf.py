from pathlib import Path
from haystack.components.converters import PyPDFToDocument

converter = PyPDFToDocument()

result = converter.run(
    sources=[Path("pdfs/GET_Koch_Patzke_Gleichstromtechnik_V40.pdf")]
)

documents = result["documents"]

print("Number of documents:", len(documents))
print("First 1000 characters:")
print(documents[0].content[:1000])