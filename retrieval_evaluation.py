
from microsoft_retrieval import retrieve
from microsoft_hybrid_search import hybrid_search
from microsoft_reranking import rerank_results


# Step 1: Define evaluation dataset

evaluation_dataset = [
    {
        "question": (
            "What factors contributed to "
            "Microsoft's revenue growth?"
        ),
        "relevant_chunks": [127, 132, 133]
    }
]


# Step 2: Calculate Recall@K

def recall_at_k(retrieved_ids, relevant_ids, k):

    retrieved = set(retrieved_ids[:k])

    relevant = set(relevant_ids)

    if not relevant:
        return 0.0

    matches = retrieved.intersection(relevant)

    return len(matches) / len(relevant)


# Step 3: Calculate Precision@K

def precision_at_k(retrieved_ids, relevant_ids, k):

    if k <= 0:
        raise ValueError("K must be positive.")

    retrieved = set(retrieved_ids[:k])

    relevant = set(relevant_ids)

    matches = retrieved.intersection(relevant)

    return len(matches) / k


# Step 4: Calculate Reciprocal Rank

def reciprocal_rank(retrieved_ids, relevant_ids):

    for rank, chunk_id in enumerate(
        retrieved_ids,
        start=1
    ):

        if chunk_id in relevant_ids:

            return 1 / rank

    return 0.0


# Step 5: Evaluate a retrieval method

def evaluate(method_name, search_function, k=3):

    recall_scores = []
    precision_scores = []
    reciprocal_scores = []

    print(f"\n--- {method_name} ---")

    for item in evaluation_dataset:

        question = item["question"]

        relevant_ids = item["relevant_chunks"]

        results = search_function(
            question,
            top_k=k
        )

        retrieved_ids = [
            result["chunk_id"]
            for result in results
        ]

        recall = recall_at_k(
            retrieved_ids,
            relevant_ids,
            k
        )

        precision = precision_at_k(
            retrieved_ids,
            relevant_ids,
            k
        )

        rr = reciprocal_rank(
            retrieved_ids,
            relevant_ids
        )

        recall_scores.append(recall)
        precision_scores.append(precision)
        reciprocal_scores.append(rr)

        print("Question:", question)
        print("Expected chunks:", relevant_ids)
        print("Retrieved chunks:", retrieved_ids)

    average_recall = (
        sum(recall_scores) / len(recall_scores)
    )

    average_precision = (
        sum(precision_scores) / len(precision_scores)
    )

    mrr = (
        sum(reciprocal_scores)
        / len(reciprocal_scores)
    )

    print(f"Recall@{k}: {average_recall:.2%}")
    print(f"Precision@{k}: {average_precision:.2%}")
    print(f"MRR@{k}: {mrr:.4f}")


# Step 6: Compare retrieval methods

if __name__ == "__main__":

    print("\n--- Retrieval Evaluation ---")

    print(
        "Evaluation questions:",
        len(evaluation_dataset)
    )

    evaluate(
        "Semantic Search",
        retrieve
    )

    evaluate(
        "Hybrid Search",
        hybrid_search
    )

    evaluate(
        "Cross-Encoder Reranking",
        rerank_results
    )
