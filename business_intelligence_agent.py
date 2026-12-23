
import json

from financial_extraction_agent import (
    extract_financial_data
)

from financial_analysis_agent import (
    analyze_financial_data
)

from microsoft_rag import get_rag_response


# Step 1: Define research questions

def build_research_questions(company, year):

    return {

        "revenue_drivers": (
            f"What factors contributed to "
            f"{company}'s revenue growth "
            f"in fiscal year {year}?"
        ),

        "profitability_drivers": (
            f"What factors affected "
            f"{company}'s operating income "
            f"in fiscal year {year}?"
        ),

        "business_risks": (
            f"What business risks and challenges "
            f"are described in {company}'s "
            f"{year} annual report?"
        ),

        "ai_strategy": (
            f"What is {company}'s artificial "
            f"intelligence strategy described "
            f"in its {year} annual report?"
        )
    }


# Step 2: Business intelligence component

def generate_business_insights(analysis_result):

    if analysis_result["status"] != "success":

        return {
            "status": "failed",
            "message": "Financial analysis is incomplete."
        }

    company = analysis_result["company"]

    year = analysis_result["fiscal_year"]

    if company != "Microsoft" or year != 2026:

        return {
            "status": "unsupported",
            "message": (
                "The current RAG index supports "
                "Microsoft's 2026 annual report."
            )
        }

    questions = build_research_questions(
        company,
        year
    )

    insights = {}

    successful_topics = 0

    # Step 3: Research each topic

    for topic, question in questions.items():

        print(f"\nResearching: {topic}")

        print("Question:", question)

        response = get_rag_response(question)

        if response.get("status") not in ("success", "insufficient_evidence"):
            return {
                "status": "failed",
                "message": "Business research failed.",
                "error_category": response.get("error_category") or response.get("status") or "invalid_response",
                "topic": topic
            }

        insights[topic] = {

            "question": question,

            "status": response["status"],

            "answer": response["answer"],

            "sources": response["sources"],

            "relevant_sentences": response[
                "relevant_sentences"
            ]
        }

        if response["status"] == "success":

            successful_topics += 1

        print("Status:", response["status"])

    # Step 4: Determine overall status

    if successful_topics == len(questions):

        status = "success"

    elif successful_topics > 0:

        status = "partial_success"

    else:

        status = "no_evidence"

    # Step 5: Return structured business insights

    return {

        "status": status,

        "company": company,

        "fiscal_year": year,

        "topics_requested": len(questions),

        "topics_successful": successful_topics,

        "insights": insights
    }


# Step 6: Test the combined components

if __name__ == "__main__":

    current_data = extract_financial_data(2026)

    previous_data = extract_financial_data(2025)

    analysis = analyze_financial_data(
        current_data,
        previous_data
    )

    result = generate_business_insights(
        analysis
    )

    print("\n--- Business Intelligence Report ---")

    print(json.dumps(result, indent=4))
