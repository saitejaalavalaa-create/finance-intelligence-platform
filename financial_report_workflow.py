
import json

from typing import TypedDict
from uuid import uuid4

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command

from financial_extraction_agent import (
    extract_financial_data
)

from financial_analysis_agent import (
    analyze_financial_data
)

from business_intelligence_agent import (
    generate_business_insights
)

from executive_summary_agent import (
    generate_executive_report
)


# Step 1: Shared workflow state

class FinancialReportState(TypedDict, total=False):

    fiscal_year: int
    current_data: dict
    previous_data: dict
    analysis: dict
    business_result: dict
    report: dict
    status: str
    error: str
    approval_status: str


# Step 2: Financial extraction node

def extraction_node(state: FinancialReportState):

    print("\n[LangGraph] Financial Extraction Node")

    fiscal_year = state["fiscal_year"]

    print("Current fiscal year:", fiscal_year)
    print("Previous fiscal year:", fiscal_year - 1)

    current_data = extract_financial_data(
        fiscal_year
    )

    previous_data = extract_financial_data(
        fiscal_year - 1
    )

    if (
        current_data["status"] != "success"
        or previous_data["status"] != "success"
    ):

        return {
            "current_data": current_data,
            "previous_data": previous_data,
            "status": "failed",
            "error": "Financial extraction failed."
        }

    print("Financial extraction completed.")

    return {
        "current_data": current_data,
        "previous_data": previous_data,
        "status": "extraction_completed"
    }


# Step 3: Financial analysis node

def analysis_node(state: FinancialReportState):

    print("\n[LangGraph] Financial Analysis Node")

    if state.get("status") != "extraction_completed":

        return {
            "status": "failed",
            "error": "Financial extraction is incomplete."
        }

    analysis = analyze_financial_data(
        state["current_data"],
        state["previous_data"]
    )

    if analysis["status"] != "success":

        return {
            "analysis": analysis,
            "status": "failed",
            "error": "Financial analysis failed."
        }

    print("Financial analysis completed.")

    return {
        "analysis": analysis,
        "status": "analysis_completed"
    }


# Step 4: Business intelligence node

def research_node(state: FinancialReportState):

    print("\n[LangGraph] Business Intelligence Node")

    if state.get("status") != "analysis_completed":

        return {
            "status": "failed",
            "error": "Financial analysis is incomplete."
        }

    business_result = generate_business_insights(
        state["analysis"]
    )

    if business_result["status"] not in (
        "success",
        "partial_success"
    ):

        return {
            "business_result": business_result,
            "status": "failed",
            "error": "Business intelligence research failed."
        }

    print("\nBusiness intelligence completed.")

    print(
        "Research status:",
        business_result["status"]
    )

    print(
        "Successful topics:",
        business_result["topics_successful"]
    )

    print(
        "Requested topics:",
        business_result["topics_requested"]
    )

    return {
        "business_result": business_result,
        "status": "research_completed"
    }


# Step 5: Executive summary node

def summary_node(state: FinancialReportState):

    print("\n[LangGraph] Executive Summary Node")

    if state.get("status") != "research_completed":

        return {
            "status": "failed",
            "error": "Business research is incomplete."
        }

    report = generate_executive_report(
        state["analysis"],
        state["business_result"]
    )

    if report["status"] != "draft":

        return {
            "report": report,
            "status": "failed",
            "error": report.get(
                "message",
                "Executive report generation failed."
            )
        }

    print("\nExecutive report generated.")

    return {
        "report": report,
        "status": "draft",
        "approval_status": "pending_review"
    }


# Step 6: Human approval node

def approval_node(state: FinancialReportState):

    if state.get("status") != "draft":

        return {
            "status": "failed",
            "error": "No draft report available."
        }

    # Pause the workflow and request human approval

    decision = interrupt({
        "message": "Please review the financial report.",
        "report": state["report"],
        "allowed_decisions": [
            "approve",
            "reject"
        ]
    })

    print("\n[LangGraph] Human Approval Node")

    # Create a copy of the existing report

    report = state["report"].copy()

    if decision == "approve":

        report["status"] = "approved"
        report["approval_status"] = "approved"

        print("Report approved by human reviewer.")

        return {
            "report": report,
            "status": "approved",
            "approval_status": "approved"
        }

    elif decision == "reject":

        report["status"] = "rejected"
        report["approval_status"] = "rejected"

        print("Report rejected by human reviewer.")

        return {
            "report": report,
            "status": "rejected",
            "approval_status": "rejected"
        }

    return {
        "status": "failed",
        "error": "Invalid approval decision."
    }


# Step 7: Conditional routing

def route_after_extraction(state):

    if state.get("status") == "extraction_completed":

        return "financial_analysis"

    return "stop"


def route_after_analysis(state):

    if state.get("status") == "analysis_completed":

        return "research"

    return "stop"


def route_after_research(state):

    if state.get("status") == "research_completed":

        return "summary"

    return "stop"


def route_after_summary(state):

    if state.get("status") == "draft":

        return "approval"

    return "stop"


# Step 8: Build LangGraph workflow

builder = StateGraph(FinancialReportState)

builder.add_node(
    "extraction",
    extraction_node
)

builder.add_node(
    "financial_analysis",
    analysis_node
)

builder.add_node(
    "research",
    research_node
)

builder.add_node(
    "summary",
    summary_node
)

builder.add_node(
    "approval",
    approval_node
)


# Define workflow edges

builder.add_edge(
    START,
    "extraction"
)

builder.add_conditional_edges(
    "extraction",
    route_after_extraction,
    {
        "financial_analysis": "financial_analysis",
        "stop": END
    }
)

builder.add_conditional_edges(
    "financial_analysis",
    route_after_analysis,
    {
        "research": "research",
        "stop": END
    }
)

builder.add_conditional_edges(
    "research",
    route_after_research,
    {
        "summary": "summary",
        "stop": END
    }
)

builder.add_conditional_edges(
    "summary",
    route_after_summary,
    {
        "approval": "approval",
        "stop": END
    }
)

builder.add_edge(
    "approval",
    END
)


# Step 9: Configure checkpointing

checkpointer = InMemorySaver()

graph = builder.compile(
    checkpointer=checkpointer
)


# Step 10: Execute workflow

if __name__ == "__main__":

    initial_state: FinancialReportState = {
        "fiscal_year": 2026,
        "status": "started"
    }

    config = {
        "configurable": {
            "thread_id": str(uuid4())
        }
    }

    print("\n--- Workflow Configuration ---")

    print(json.dumps(config, indent=4))

    print("\n--- Starting LangGraph Workflow ---")

    result = graph.invoke(
        initial_state,
        config=config
    )

    # Check whether workflow is paused

    if result.get("__interrupt__"):

        print("\n--- WORKFLOW PAUSED ---")

        print("Waiting for human approval.")

        approval_request = (
            result["__interrupt__"][0].value
        )

        print("\n--- Draft Report for Review ---")

        print(
            json.dumps(
                approval_request["report"],
                indent=4
            )
        )

        # Collect and validate human input

        while True:

            decision = input(
                "\nEnter approve or reject: "
            ).strip().lower()

            if decision in ("approve", "reject"):

                break

            print(
                "Invalid input. Enter approve or reject."
            )

        print("\n--- Resuming LangGraph Workflow ---")

        result = graph.invoke(
            Command(resume=decision),
            config=config
        )

    # Display final result

    print("\n--- Final Workflow Status ---")

    print(result["status"])

    if result["status"] == "approved":

        print("\n--- Approved Executive Report ---")

        print(
            json.dumps(
                result["report"],
                indent=4
            )
        )

    elif result["status"] == "rejected":

        print(
            "Report rejected. Finalization cancelled."
        )

    else:

        print(
            "Workflow error:",
            result.get("error")
        )
