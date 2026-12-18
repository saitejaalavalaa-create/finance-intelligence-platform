
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer


# Step 1: Load FAISS index

index = faiss.read_index("microsoft_index.faiss")

print("FAISS index loaded.")
print("Total indexed vectors:", index.ntotal)


# Step 2: Load document chunks

with open(
    "microsoft_chunks.json",
    "r",
    encoding="utf-8"
) as file:

    chunks = json.load(file)

print("Total document chunks:", len(chunks))


# Step 3: Validate index and metadata

if index.ntotal != len(chunks):
    raise ValueError("Index and chunk count mismatch.")

if index.ntotal == 0:
    raise ValueError("Vector index is empty.")


# Step 4: Load embedding model

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)

print("Embedding model loaded.")


# Step 5: Reusable retrieval function

def retrieve(question, top_k=3):

    question_embedding = model.encode(
        [question],
        normalize_embeddings=True
    )

    query_vector = np.ascontiguousarray(
        question_embedding,
        dtype=np.float32
    )

    if query_vector.shape[1] != index.d:
        raise ValueError("Embedding dimension mismatch.")

    k = min(top_k, index.ntotal)

    scores, indices = index.search(
        query_vector,
        k
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx < 0:
            continue

        chunk = chunks[int(idx)]

        result = {
            "score": float(score),
            "chunk_id": chunk["chunk_id"],
            "company": chunk["company"],
            "source": chunk["source"],
            "pdf_page": chunk["pdf_page"],
            "text": chunk["text"]
        }

        results.append(result)

    return results


# Step 6: Interactive search

if __name__ == "__main__":

    print("\n--- Microsoft Document Search ---")
    print("Type 'exit' to close.")

    while True:

        question = input(
            "\nAsk a question: "
        ).strip()

        if question.lower() == "exit":
            break

        if not question:
            print("Please enter a question.")
            continue

        results = retrieve(question)

        print("\n--- Retrieved Evidence ---")

        for rank, result in enumerate(
            results, start=1
        ):

            print(f"\nRank: {rank}")

            print(
                f"Similarity: {result['score']:.4f}"
            )

            print("Chunk ID:", result["chunk_id"])
            print("Source:", result["source"])
            print("PDF page:", result["pdf_page"])

            print("Retrieved text:")
            print(result["text"])

            print("-" * 60)
