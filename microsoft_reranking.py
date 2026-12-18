
from sentence_transformers import CrossEncoder

from microsoft_hybrid_search import hybrid_search


# Step 1: Load the reranking model

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L6-v2",
    device="cpu"
)

print("Cross-Encoder model loaded.")


# Step 2: Rerank hybrid search results

def rerank_results(question, top_k=3):

    candidates = hybrid_search(
        question,
        top_k=10
    )

    if not candidates:
        return []

    # Step 3: Create question-document pairs

    pairs = [
        (question, candidate["text"])
        for candidate in candidates
    ]

    # Step 4: Calculate relevance scores

    scores = reranker.predict(pairs)

    # Step 5: Attach reranking scores

    for rank, (candidate, score) in enumerate(
        zip(candidates, scores),
        start=1
    ):

        candidate["hybrid_rank"] = rank

        candidate["rerank_score"] = float(score)

    # Step 6: Sort by relevance

    candidates.sort(
        key=lambda item: item["rerank_score"],
        reverse=True
    )

    return candidates[:top_k]


# Step 7: Interactive testing

if __name__ == "__main__":

    print("\n--- Microsoft Advanced Reranking ---")
    print("Type 'exit' to close.")

    while True:

        question = input(
            "\nAsk a question: "
        ).strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        results = rerank_results(question)

        print("\n--- Reranked Results ---")

        for rank, result in enumerate(
            results,
            start=1
        ):

            print(f"\nFinal rank: {rank}")

            print("Chunk ID:", result["chunk_id"])

            print("PDF page:", result["pdf_page"])

            print(
                "Previous hybrid rank:",
                result["hybrid_rank"]
            )

            print(
                f"RRF score: "
                f"{result['rrf_score']:.6f}"
            )

            print(
                f"Reranking score: "
                f"{result['rerank_score']:.4f}"
            )

            print("Text:", result["text"])

            print("-" * 60)
