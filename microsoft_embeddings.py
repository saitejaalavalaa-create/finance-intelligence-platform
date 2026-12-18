
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer


# Step 1: Load document chunks

with open(
    "microsoft_chunks.json",
    "r",
    encoding="utf-8"
) as file:

    chunks = json.load(file)

print("Total chunks loaded:", len(chunks))

if not chunks:
    raise ValueError("No document chunks found.")


# Step 2: Extract text from chunks

texts = [chunk["text"] for chunk in chunks]

print("Total texts:", len(texts))


# Step 3: Load embedding model

print("\nLoading embedding model...")

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)

print("Embedding model loaded.")
print("Maximum token length:", model.max_seq_length)


# Step 4: Check token lengths

token_lengths = [
    len(model.tokenizer(
        text,
        truncation=False
    )["input_ids"])
    for text in texts
]

oversized_chunks = sum(
    length > model.max_seq_length
    for length in token_lengths
)

print("Longest chunk in tokens:", max(token_lengths))
print("Chunks exceeding token limit:", oversized_chunks)

if oversized_chunks:
    raise ValueError(
        "Token limit exceeded. Run microsoft_ingestion.py again."
    )


# Step 5: Generate embeddings

print("\nGenerating embeddings...")

embeddings = model.encode(
    texts,
    batch_size=32,
    normalize_embeddings=True,
    show_progress_bar=True
)

print("Embedding shape:", embeddings.shape)


# Step 6: Prepare vectors for FAISS

vectors = np.ascontiguousarray(
    embeddings,
    dtype=np.float32
)

if vectors.shape[0] != len(chunks):
    raise ValueError("Embedding count mismatch.")

if not np.isfinite(vectors).all():
    raise ValueError("Invalid embedding values.")


# Step 7: Create FAISS index

dimension = vectors.shape[1]

index = faiss.IndexFlatIP(dimension)

index.add(vectors)

print("\n--- FAISS Index Summary ---")

print("Vector dimension:", index.d)
print("Total indexed vectors:", index.ntotal)


# Step 8: Validate index

if index.ntotal != len(chunks):
    raise ValueError("Index and chunk count mismatch.")

print("Index validation successful.")


# Step 9: Save FAISS index

faiss.write_index(
    index,
    "microsoft_index.faiss"
)

print("Microsoft FAISS index saved successfully.")
