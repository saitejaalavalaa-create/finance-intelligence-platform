
import re

from query_router import route_question, supports_numerical_question

from financial_analysis import (
    calculate_financial_answer,
    COMMAND_PATTERN
)

from microsoft_rag import answer_question


# Step 1: Identify the appropriate workflow

def choose_workflow(question):

    question = question.strip().lower()

    if re.search(
        r"\b(weather|sports?|recipes?|jokes?|ebitda|forecast|predict|"
        r"apple|amazon|google|alphabet|aapl|amzn|googl?)\b", question
    ):
        return "unsupported"

    # Direct financial commands

    if re.fullmatch(COMMAND_PATTERN, question):
        return "numerical"

    # Descriptive and explanatory questions

    narrative_pattern = (
        r"\b(why|factors?|drivers?|strategy|"
        r"explain|describe|contributed|causes?|risks?|challenges?|drove|affected)\b"
    )

    if re.search(narrative_pattern, question):
        return "document"

    # Supported numerical financial metrics

    numerical_pattern = (
        r"\b(revenue|net profit margin|"
        r"operating margin)\b"
    )

    if re.search(numerical_pattern, question):
        return "numerical" if supports_numerical_question(question) else "unsupported"

    return "document"


# Step 2: Execute the selected workflow

def process_question(question):

    workflow = choose_workflow(question)

    print("\nSelected workflow:", workflow)

    if workflow == "numerical":

        print("Using financial calculation engine...")

        if re.fullmatch(
            COMMAND_PATTERN,
            question.strip().lower()
        ):

            command = question.strip().lower()

        else:

            print("Understanding financial question...")

            command = route_question(question)

        if command is None:

            print(
                "Unsupported calculation or "
                "missing financial parameters."
            )

            return

        print("Generated command:", command)

        answer = calculate_financial_answer(command)

        print("\n--- Financial Answer ---")
        print(answer)

    elif workflow == "document":

        print("Using document RAG engine...")

        answer_question(question)
    else:
        print("Unsupported question for Microsoft's financial report.")


# Step 3: Interactive application

def main():

    print("\n====================================")
    print("Financial Intelligence AI Assistant")
    print("====================================")

    print("Company: Microsoft")
    print("Financial years: 2024, 2025, 2026")
    print("Type 'exit' to close.")

    while True:

        question = input(
            "\nAsk a financial question: "
        ).strip()

        if question.lower() == "exit":

            print("Closing financial assistant.")
            break

        if not question:
            continue

        try:

            process_question(question)

        except (
            OSError,
            ValueError,
            KeyError,
            ZeroDivisionError
        ) as error:

            print("Application error:", error)


# Step 4: Application entry point

if __name__ == "__main__":
    main()
