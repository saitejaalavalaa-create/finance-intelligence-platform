
import re
import math
from collections import Counter

from microsoft_retrieval import retrieve, chunks


# Step 1: Tokenization

STOP_WORDS = {
    "what", "is", "the", "a", "an",
    "of", "in", "to", "and", "for",
    "how", "did", "was", "were"
}


def tokenize(text):

    words = re.findall(
        r"\b\w+\b",
        text.lower()
    )

    return [
        word for word in words
        if word not in STOP_WORDS
    ]


# Step 2: Prepare keyword search index

tokenized_chunks = [
    tokenize(chunk["text"])
    for chunk in chunks
]

term_counts = [
    Counter(tokens)
    for tokens in tokenized_chunks
]

document_lengths = [
    len(tokens)
    for tokens in tokenized_chunks
]

total_documents = len(chunks)

average_length = (
    sum(document_lengths) / total_documents
)

document_frequency = Counter()

for tokens in tokenized_chunks:

    document_frequency.update(set(tokens))


# Step 3: BM25 keyword search

def keyword_search(question, top_k=10):

    query_tokens = set(tokenize(question))

    k1 = 1.5
    b = 0.75

    results = []

    for index, chunk in enumerate(chunks):

        score = 0.0

        for token in query_tokens:

            frequency = term_counts[index][token]

            if frequency == 0:
                continue

            df = document_frequency[token]

            idf = math.log(
                1 + (
                    (total_documents - df + 0.5)
                    / (df + 0.5)
                )
            )

            denominator = frequency + k1 * (
                1 - b + b * (
                    document_lengths[index]
                    / average_length
                )
            )

            score += idf * (
                frequency * (k1 + 1)
                / denominator
            )

        if score > 0:

            result = chunk.copy()
            result["score"] = score

            results.append(result)

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results[:top_k]


# Step 4: Hybrid search using RRF

def hybrid_search(question, top_k=5):

    semantic_results = retrieve(
        question, top_k=10
    )

    keyword_results = keyword_search(
        question, top_k=10
    )

    combined = {}

    rrf_k = 60

    search_results = [
        ("semantic", semantic_results),
        ("keyword", keyword_results)
    ]

    for search_type, results in search_results:

        for rank, result in enumerate(
            results, start=1
        ):

            chunk_id = result["chunk_id"]

            if chunk_id not in combined:

                combined[chunk_id] = {
                    **result,
                    "rrf_score": 0.0,
                    "semantic_rank": None,
                    "keyword_rank": None
                }

            combined[chunk_id]["rrf_score"] += (
                1 / (rrf_k + rank)
            )

            combined[chunk_id][
                f"{search_type}_rank"
            ] = rank

    ranked_results = sorted(
        combined.values(),
        key=lambda item: item["rrf_score"],
        reverse=True
    )

    return ranked_results[:top_k]


# Step 5: Test application

if __name__ == "__main__":

    print("\n--- Microsoft Hybrid Search ---")
    print("Indexed chunks:", total_documents)
    print("Type 'exit' to close.")

    while True:

        question = input(
            "\nAsk a question: "
        ).strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        results = hybrid_search(question)

        print("\n--- Hybrid Search Results ---")

        for rank, result in enumerate(
            results, start=1
        ):

            print(f"\nRank: {rank}")

            print("Chunk ID:", result["chunk_id"])

            print("PDF page:", result["pdf_page"])

            print(
                "Semantic rank:",
                result["semantic_rank"]
            )

            print(
                "Keyword rank:",
                result["keyword_rank"]
            )

            print(
                f"RRF score: "
                f"{result['rrf_score']:.6f}"
            )

            print("Text:", result["text"])

            print("-" * 60)
