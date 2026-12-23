import requests
import re

from llm_response import call_ollama_json


# Model commands omit the company. Only accept unambiguous numerical
# requests in this single-company application's supported vocabulary.
_NUMERICAL_WORDS = frozenset("""
    microsoft microsofts msft corporation corp what which is was were are the a an
    how much many did does do has have had its it for of in on at from through to
    between and by over during as compared with compare versus vs against change
    show me give tell find get calculate compute please can could you provide
    report reported earn earned generate generated make made amount total annual
    fiscal year years fy yoy end ended last previous current per percentage percent
    increase increased grow grew growth rate revenue revenues operating net profit
    margin margins million millions billion billions usd dollars dollar value figure
    be s
""".split())


def supports_numerical_question(question):
    words = set(re.findall(r"[^\W\d_]+", question.casefold()))
    if words & {"its", "it"} and not words & {"microsoft", "microsofts", "msft"}:
        return False
    return (words <= _NUMERICAL_WORDS
            and bool(words & {"revenue", "revenues", "margin", "margins"}))


def route_question(question):
    if not supports_numerical_question(question):
        return None

    prompt = f"""
You are a financial query router for Microsoft.

Convert the user's question into one of these
supported commands:

revenue YEAR
revenue growth START_YEAR END_YEAR
net profit margin YEAR
operating margin YEAR

Rules:
- Do not calculate financial values.
- Do not invent years.
- Use only years explicitly mentioned.
- Reject unsupported questions.
- Return only a JSON object.

Examples:

Question: What was Microsoft's revenue in 2026?
Output: {{"command": "revenue 2026"}}

Question: How much did revenue grow from 2025 to 2026?
Output: {{"command": "revenue growth 2025 2026"}}

Question: What was the net profit margin in 2024?
Output: {{"command": "net profit margin 2024"}}

Question: What is the weather?
Output: {{"command": null}}

User question:
{question}
"""

    parsed_output = call_ollama_json(prompt, timeout=120)

    if not isinstance(parsed_output, dict):
        return None

    command = parsed_output.get("command")

    if not isinstance(command, str):
        return None

    # Validate the generated command

    pattern = (
        r"(revenue growth|net profit margin|"
        r"operating margin|revenue)"
        r"\s+(\d{4})(?:\s+(\d{4}))?"
    )

    if not re.fullmatch(pattern, command):
        return None

    # Prevent invented years

    question_years = re.findall(
        r"\b\d{4}\b", question
    )

    command_years = re.findall(
        r"\b\d{4}\b", command
    )

    if sorted(question_years) != sorted(command_years):
        return None

    return command


# Test the query router independently

if __name__ == "__main__":

    while True:

        question = input(
            "\nEnter your question: "
        ).strip()

        if question.lower() == "exit":
            break

        try:

            command = route_question(question)

            print("Generated command:", command)

        except (requests.exceptions.RequestException,
                ValueError, KeyError) as error:

            print("Routing error:", error)
