
from langchain_ollama import ChatOllama


# Step 1: Configure the local language model

llm = ChatOllama(
    model="qwen2.5:1.5b",
    temperature=0,
    base_url="http://localhost:11434"
)


# Step 2: Prepare the question

question = (
    "Explain the difference between "
    "revenue and net income in simple terms."
)


# Step 3: Invoke the language model

response = llm.invoke(question)


# Step 4: Display the response

print("\n--- LangChain Response ---")

print(response.content)
