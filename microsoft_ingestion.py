
from pypdf import PdfReader
from pathlib import Path
from sentence_transformers import SentenceTransformer
import json

# Load document
file_path = Path("data/microsoft_2026.pdf")
reader = PdfReader(file_path)

print("Document:", file_path.name)
print("Total pages:", len(reader.pages))

# Load embedding tokenizer
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)

tokenizer = model.tokenizer
max_tokens = model.max_seq_length

print("Maximum tokens:", max_tokens)

# Chunking configuration
chunk_size = 120
chunk_overlap = 25

chunks = []
readable_pages = 0
empty_pages = 0

# Extract text and create token-aware chunks
for page_number, page in enumerate(reader.pages, start=1):

    text = (page.extract_text() or "").strip()

    if not text:
        empty_pages += 1
        continue

    readable_pages += 1
    words = text.split()
    start = 0

    while start < len(words):

        end = min(start + chunk_size, len(words))

        while True:

            chunk_text = " ".join(words[start:end])

            token_count = len(
                tokenizer(
                    chunk_text,
                    truncation=False,
                    verbose=False
                )["input_ids"]
            )

            if token_count <= max_tokens:
                break

            if end - start <= 1:
                raise ValueError("Unable to fit chunk.")

            end = max(start + 1, end - 10)

        chunk = {
            "chunk_id": len(chunks) + 1,
            "company": "Microsoft",
            "document_year": 2026,
            "source": file_path.name,
            "pdf_page": page_number,
            "word_count": end - start,
            "token_count": token_count,
            "text": chunk_text
        }

        chunks.append(chunk)

        if end >= len(words):
            break

        start = max(start + 1, end - chunk_overlap)

# Validate chunks
if not chunks:
    raise ValueError("No chunks generated.")

oversized_chunks = sum(
    chunk["token_count"] > max_tokens
    for chunk in chunks
)

if oversized_chunks:
    raise ValueError("Token limit validation failed.")

# Display summary
print("\n--- Document Ingestion Summary ---")
print("Total pages:", len(reader.pages))
print("Readable pages:", readable_pages)
print("Empty pages:", empty_pages)
print("Total chunks:", len(chunks))

print(
    "Longest chunk in tokens:",
    max(chunk["token_count"] for chunk in chunks)
)

print("Oversized chunks:", oversized_chunks)
print("Token validation successful.")

# Save updated chunks
with open(
    "microsoft_chunks.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(chunks, file, indent=4, ensure_ascii=False)

print("Microsoft document chunks saved successfully.")
