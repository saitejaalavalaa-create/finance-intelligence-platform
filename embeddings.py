
from sentence_transformers import SentenceTransformer
import numpy as np

# Load the model once

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)

document = "The company earned a profit of $2,000."

questions = [
    "What is the profit?",
    "What are the earnings?",
    "What is the weather?"
]

# Generate embeddings

document_embedding = model.encode(document)

question_embeddings = model.encode(questions)

print("Original text:", document)

print("Embedding dimensions:", document_embedding.shape)

print("First 10 values:", document_embedding[:10])

# Calculate cosine similarity

def cosine_similarity(vector_a, vector_b):

    dot_product = np.dot(vector_a, vector_b)

    magnitude_a = np.linalg.norm(vector_a)

    magnitude_b = np.linalg.norm(vector_b)

    similarity = dot_product / (magnitude_a * magnitude_b)

    return similarity

# Display results

print("Document shape:", document_embedding.shape)

print("Questions shape:", question_embeddings.shape)

for question, embedding in zip(questions, question_embeddings):

    score = cosine_similarity(document_embedding, embedding)

    print("\nQuestion:", question)

    print("Similarity score:", round(float(score), 4))
