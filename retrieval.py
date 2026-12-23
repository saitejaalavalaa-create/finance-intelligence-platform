
import faiss
import json
import re
import requests
import numpy as np

from sentence_transformers import SentenceTransformer


# Step 1: Load saved FAISS index

index = faiss.read_index("financial_index.faiss")


# Step 2: Load saved document chunks

with open(
    "financial_chunks.json",
    "r",
    encoding="utf-8"
) as file:

    chunks = json.load(file)


print("FAISS index loaded successfully.")
print("Total indexed vectors:", index.ntotal)
print("Total document chunks:", len(chunks))


# Step 3: Validate saved data

if index.ntotal != len(chunks):
    raise ValueError("Index and chunk count mismatch.")

if index.ntotal == 0:
    raise ValueError("The vector index is empty.")


# Step 4: Load embedding model

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)

threshold = 0.30


def generate_answer(question, context):

    prompt = f"""
You are a financial document assistant.

Answer the question using only the provided context.

Do not invent financial information or numbers.

If the context does not contain the answer, say:
"I could not find this information in the document."

Context:
{context}

Question:
{question}

Answer:
"""

    payload = {
        "model": "qwen2.5:1.5b",
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0
        }
    }

    response = requests.post(
        "http://localhost:11434/api/generate",
        json=payload,
        timeout=120
    )

    response.raise_for_status()

    result = response.json()

    return result["response"].strip()

# Step 5: Accept multiple user questions

while True:

    question = input("\nAsk a financial question: ").strip()

    if question.lower() == "exit":
        print("Closing financial assistant.")
        break

    if not question:
        print("Please enter a question.")
        continue
        # Extract reporting year from the question

    years = re.findall(r"\b(?:19|20)\d{2}\b", question)

    unique_years = set(years)

    if len(unique_years) > 1:
        print("Please ask about one reporting year at a time.")
        continue

    requested_year = years[0] if years else None

    print("Requested reporting year:", requested_year)

    # Check whether the requested year exists

    if requested_year:
        year_exists = any(
            chunk["reporting_year"] == requested_year
            for chunk in chunks
        )

        if not year_exists:
            print(f"No financial documents available for {requested_year}.")
            continue


    # Step 6: Generate question embedding

    question_embedding = model.encode(
        question,
        normalize_embeddings=True
    )

    query_vector = np.ascontiguousarray(
        question_embedding.reshape(1, -1),
        dtype=np.float32
    )

    if query_vector.shape[1] != index.d:
        raise ValueError("Embedding dimension mismatch.")


    # Step 7: Search saved FAISS index

    k = min(2, index.ntotal)

    scores, indices = index.search(query_vector, k)
    # Debug retrieval scores

    print("\n--- Retrieval Debug ---")

    for score, idx in zip(scores[0], indices[0]):

        if idx < 0:
            continue

        print("Chunk ID:", chunks[idx]["chunk_id"])
        print("Page:", chunks[idx]["page_number"])
        print("Similarity score:", round(float(score), 4))

        if score >= threshold:
            print("Status: Accepted")
        else:
            print("Status: Rejected")

    # Step 8: Collect relevant document chunks

    relevant_chunks = []

    for score, idx in zip(scores[0], indices[0]):

        if idx < 0 or score < threshold:
            continue

        chunk = chunks[idx]

        relevant_chunks.append(chunk)

    if not relevant_chunks:
        print("No sufficiently relevant information found.")
        continue

    # Step 9: Construct context

    context_parts = []

    for chunk in relevant_chunks:

        context_parts.append(
            f"Source: {chunk['source']}\n"
            f"Page: {chunk['page_number']}\n"
            f"Text: {chunk['text']}"
        )

    context = "\n\n".join(context_parts)

    # Step 10: Generate answer using LLM

    try:

        answer = generate_answer(question, context)

        print("\n--- AI Generated Answer ---")
        print(answer)

        print("\n--- Retrieved Sources ---")

        for chunk in relevant_chunks:

            print(
                f"{chunk['source']} - "
                f"Page {chunk['page_number']}"
            )

    except requests.exceptions.RequestException as error:

        print("LLM API error:", error)
