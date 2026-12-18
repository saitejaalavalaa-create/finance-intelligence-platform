import requests
import json
import re


def route_question(question):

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

    payload = {
        "model": "qwen2.5:1.5b",
        "prompt": prompt,
        "stream": False,
        "format": "json",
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

    parsed_output = json.loads(result["response"])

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
