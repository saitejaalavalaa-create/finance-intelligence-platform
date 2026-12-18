from pypdf import PdfReader
import re
import faiss
import json
from sentence_transformers import SentenceTransformer
import numpy as np
source = "financial_report.pdf"

reader = PdfReader(source)

print("Total pages:", len(reader.pages))

pages_data = []

for page_number, page in enumerate(reader.pages, start=1):

    text = page.extract_text()

    page_data = {
        "source": source,
        "page_number": page_number,
        "text": text
    }

    pages_data.append(page_data)

    print("Page number:", page_number)
    print(text)

# Keep first-page text for our existing financial parser
text = pages_data[0]["text"]


# Cleaning and structured data extraction

financial_data = {}

required_fields = ["revenue", "expenses", "profit"]

for line in text.splitlines():

    line = line.strip()

    parts = line.split(maxsplit=1)

    if len(parts) != 2:
        continue

    key = parts[0].lower()

    if key in required_fields:

        value = parts[1]

        value = value.replace("$", "").replace(",", "")

        financial_data[key] = int(value)

print("Structured financial data:", financial_data)

# Metadata extraction

metadata = {
    "source": "financial_report.pdf",
    "page_number": 1,
    "company": None,
    "reporting_year": None
}

for line in text.splitlines():

    line = line.strip()

    if line.lower().startswith("company:"):
        metadata["company"] = line.split(":", 1)[1].strip()

    elif line.lower().startswith("reporting year:"):
        metadata["reporting_year"] = line.split(":", 1)[1].strip()

print("Metadata:", metadata)
print("Total page records:", len(pages_data))

print("Second page record:", pages_data[1])

# Document chunking

chunk_size = 40
chunk_overlap = 10

chunks = []

for page_data in pages_data:

    words = page_data["text"].split()

    start = 0

    while start < len(words):

        end = start + chunk_size

        chunk_text = " ".join(words[start:end])

        chunk = {
            "chunk_id": len(chunks) + 1,
            "source": page_data["source"],
            "page_number": page_data["page_number"],
            "company": metadata["company"],
            "reporting_year": metadata["reporting_year"],
            "text": chunk_text
        }

        chunks.append(chunk)

        if end >= len(words):
            break

        start = end - chunk_overlap

print("Total chunks:", len(chunks))

for chunk in chunks:
    print(chunk)

# Keyword-based document retrieval

question = input("Ask a financial question: ")

stop_words = {
    "what", "is", "the", "how", "are",
    "a", "an", "of", "in", "to", "does"
}

question_words = set(re.findall(r"\b\w+\b", question.lower()))

question_words = question_words - stop_words

results = []

for chunk in chunks:

    chunk_words = set(
        re.findall(r"\b\w+\b", chunk["text"].lower())
    )

    matching_words = question_words & chunk_words

    score = len(matching_words)

    if score > 0:

        results.append({
            "score": score,
            "matching_words": sorted(matching_words),
            "chunk": chunk
        })

results.sort(key=lambda result: result["score"], reverse=True)

if results:

    for result in results[:2]:

        chunk = result["chunk"]

        print("\nRelevance score:", result["score"])
        print("Matching words:", result["matching_words"])
        print("Retrieved text:", chunk["text"])
        print("Source:", chunk["source"])
        print("Page:", chunk["page_number"])

else:
    print("No matching information found.")

# Semantic document retrieval

print("\n--- Semantic Search ---")

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)

chunk_texts = []

for chunk in chunks:
    chunk_texts.append(chunk["text"])

# Generate document embeddings

chunk_embeddings = model.encode(
    chunk_texts,
    normalize_embeddings=True
)

print("Chunk embeddings shape:", chunk_embeddings.shape)

# Generate question embedding

question_embedding = model.encode(
    question,
    normalize_embeddings=True
)

print("Question embedding shape:", question_embedding.shape)

# Calculate similarity scores

semantic_results = []

for chunk, embedding in zip(chunks, chunk_embeddings):

    score = np.dot(question_embedding, embedding)

    semantic_results.append({
        "score": float(score),
        "chunk": chunk
    })

# Rank the results

semantic_results.sort(
    key=lambda result: result["score"],
    reverse=True
)

# Retrieve Top-K chunks


# Display all similarity scores for testing

print("\n--- All Similarity Scores ---")

for result in semantic_results:

    print(
        "Chunk:", result["chunk"]["chunk_id"],
        "Score:", round(result["score"], 4)
    )

# Relevance filtering

threshold = 0.35

filtered_results = []

for result in semantic_results:

    if result["score"] >= threshold:

        filtered_results.append(result)

# Retrieve Top-K relevant chunks

print("\n--- Filtered Semantic Results ---")

if filtered_results:

    for result in filtered_results[:2]:

        chunk = result["chunk"]

        print("\nSimilarity score:", round(result["score"], 4))
        print("Chunk ID:", chunk["chunk_id"])
        print("Retrieved text:", chunk["text"])
        print("Source:", chunk["source"])
        print("Page:", chunk["page_number"])

else:

    print("No sufficiently relevant information found.")

# Semantic retrieval evaluation

test_questions = [
    "What are the earnings?",
    "What is the revenue?",
    "What is the investment strategy?",
    "What is the weather?"
]

print("\n--- Retrieval Evaluation ---")

for test_question in test_questions:

    test_embedding = model.encode(
        test_question,
        normalize_embeddings=True
    )

    scores = np.dot(chunk_embeddings, test_embedding)

    best_index = np.argmax(scores)

    best_score = float(scores[best_index])

    best_chunk = chunks[best_index]

    print("\nQuestion:", test_question)
    print("Best score:", round(best_score, 4))

    if best_score >= threshold:

        print("Retrieved chunk:", best_chunk["chunk_id"])
        print("Page:", best_chunk["page_number"])

    else:

        print("No sufficiently relevant information found.")

# FAISS vector search

print("\n--- FAISS Vector Search ---")

# Prepare document vectors

vectors = np.ascontiguousarray(
    chunk_embeddings,
    dtype=np.float32
)

# Identify embedding dimensions

dimension = vectors.shape[1]

# Create FAISS index

index = faiss.IndexFlatIP(dimension)

# Store document embeddings

index.add(vectors)

print("Index dimensions:", index.d)
print("Total indexed vectors:", index.ntotal)

# Prepare question embedding

query_vector = np.ascontiguousarray(
    question_embedding.reshape(1, -1),
    dtype=np.float32
)

print("Query shape:", query_vector.shape)

# Search for top matching vectors

k = min(2, index.ntotal)

scores, indices = index.search(query_vector, k)

print("FAISS scores:", scores)
print("FAISS indices:", indices)

# Retrieve original document chunks

print("\n--- FAISS Retrieved Results ---")

found = False

for score, idx in zip(scores[0], indices[0]):

    if idx < 0 or score < threshold:
        continue

    chunk = chunks[idx]

    found = True

    print("\nSimilarity score:", round(float(score), 4))
    print("Chunk ID:", chunk["chunk_id"])
    print("Retrieved text:", chunk["text"])
    print("Source:", chunk["source"])
    print("Page:", chunk["page_number"])

if not found:
    print("No sufficiently relevant information found.")

# Persistent vector storage

print("\n--- Saving Vector Index ---")

# Save FAISS index to disk

faiss.write_index(
    index,
    "financial_index.faiss"
)

# Save document chunks and metadata

with open(
    "financial_chunks.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        chunks,
        file,
        indent=4,
        ensure_ascii=False
    )

print("FAISS index saved successfully.")

print("Document chunks saved successfully.")

print("Total saved vectors:", index.ntotal)

print("Total saved chunks:", len(chunks))
