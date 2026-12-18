
import re

from langchain_ollama import ChatOllama

from langchain_core.prompts import ChatPromptTemplate

from langchain_core.output_parsers import JsonOutputParser

from financial_analysis import (
    calculate_financial_answer,
    COMMAND_PATTERN
)


# Step 1: Configure the local LLM

llm = ChatOllama(
    model="qwen2.5:1.5b",
    temperature=0,
    base_url="http://localhost:11434",
    format="json"
)


# Step 2: Create a reusable prompt template

prompt = ChatPromptTemplate.from_messages([

    (
        "system",
        """
You are a financial query router for Microsoft.

Convert the user's question into one of
these supported commands:

revenue YEAR
revenue growth START_YEAR END_YEAR
net profit margin YEAR
operating margin YEAR

Rules:

- Do not calculate financial values.
- Do not invent years.
- Use only years explicitly mentioned.
- Reject questions about other companies.
- Reject unsupported questions.
- Return only a JSON object.

Example:

Question: What was Microsoft's revenue in 2026?

Output:
{{"command": "revenue 2026"}}

Question: What is the weather?

Output:
{{"command": null}}
"""
    ),

    ("human", "{question}")

])


# Step 3: Configure JSON output parser

parser = JsonOutputParser()


# Step 4: Build the LangChain pipeline

chain = prompt | llm | parser


# Step 5: Route and validate financial questions

def route_with_langchain(question):

    result = chain.invoke({
        "question": question
    })

    if not isinstance(result, dict):
        return None

    command = result.get("command")

    if not isinstance(command, str):
        return None

    command = command.strip().lower()

    if not re.fullmatch(
        COMMAND_PATTERN,
        command
    ):
        return None

    question_years = re.findall(
        r"\b\d{4}\b",
        question
    )

    command_years = re.findall(
        r"\b\d{4}\b",
        command
    )

    if sorted(question_years) != sorted(command_years):
        return None

    return command


# Step 6: Interactive application

if __name__ == "__main__":

    print("\n--- LangChain Financial Router ---")
    print("Company: Microsoft")
    print("Type 'exit' to close.")

    while True:

        question = input(
            "\nAsk a financial question: "
        ).strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        try:

            command = route_with_langchain(question)

            print("Generated command:", command)

            if command is None:

                print("Unsupported financial question.")
                continue

            answer = calculate_financial_answer(
                command
            )

            print("\n--- Financial Answer ---")

            print(answer)

        except Exception as error:

            print("Application error:", error)
