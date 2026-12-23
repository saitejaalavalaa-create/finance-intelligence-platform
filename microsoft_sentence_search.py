
import re

from microsoft_retrieval import model
from microsoft_reranking import rerank_results


# Step 1: Relevance configuration

MIN_RERANK_SCORE = 0.0
MIN_SENTENCE_SCORE = 0.30


# Step 2: Retrieve and rank sentences

def rank_sentences(question):

    results = rerank_results(
        question,
        top_k=3
    )

    candidates = []

    # Step 3: Filter irrelevant chunks

    for result in results:

        if result["rerank_score"] < MIN_RERANK_SCORE:
            continue

        # Step 4: Split chunks into sentences

        sentences = re.split(
            r"(?<=[.!?])\s+",
            result["text"]
        )

        for sentence in sentences:

            sentence = sentence.strip()

            if not sentence:
                continue

            if not sentence[0].isupper():
                continue

            if not sentence.endswith((".", "!", "?")):
                continue

            if len(sentence.split()) < 5:
                continue

            candidates.append({
                "text": sentence,
                "source": result["source"],
                "pdf_page": result["pdf_page"],
                "chunk_id": result["chunk_id"],
                "rerank_score": result["rerank_score"]
            })

    if not candidates:
        return []

    # Step 5: Generate sentence embeddings

    texts = [
        candidate["text"]
        for candidate in candidates
    ]

    embeddings = model.encode(
        [question] + texts,
        normalize_embeddings=True
    )

    question_vector = embeddings[0]

    sentence_vectors = embeddings[1:]

    # Step 6: Calculate sentence similarity

    scores = sentence_vectors @ question_vector

    for candidate, score in zip(
        candidates,
        scores
    ):

        candidate["score"] = float(score)

    # Step 7: Filter weak sentence matches

    candidates = [
        candidate
        for candidate in candidates
        if candidate["score"] >= MIN_SENTENCE_SCORE
    ]

    # Step 8: Sort and remove duplicate sentences

    candidates.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    unique_candidates = []

    seen_sentences = set()

    for candidate in candidates:

        normalized_text = " ".join(
            candidate["text"].lower().split()
        )

        if normalized_text in seen_sentences:
            continue

        seen_sentences.add(normalized_text)

        unique_candidates.append(candidate)

    return unique_candidates[:5]


# Step 9: Standalone testing

if __name__ == "__main__":

    print("\n--- Advanced Sentence Search ---")
    print("Type 'exit' to close.")

    while True:

        question = input(
            "\nAsk a question: "
        ).strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        results = rank_sentences(question)

        if not results:

            print("No relevant evidence found.")
            continue

        print("\n--- Ranked Sentences ---")

        for rank, result in enumerate(
            results,
            start=1
        ):

            print(f"\nRank: {rank}")

            print(
                f"Sentence score: "
                f"{result['score']:.4f}"
            )

            print(
                f"Chunk rerank score: "
                f"{result['rerank_score']:.4f}"
            )

            print("Chunk ID:", result["chunk_id"])

            print("PDF page:", result["pdf_page"])

            print("Text:", result["text"])
