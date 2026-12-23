
import json
import logging
from threading import Lock
from llm_response import LLMResponseError
from functools import wraps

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
    error_category: str
    approval_status: str


def handle_agent_errors(node):
    """Return a terminal state for agent failures. Approval interrupts stay outside."""
    @wraps(node)
    def run(state):
        try:
            return node(state)
        except (OSError, ValueError, ArithmeticError) as error:
            if isinstance(error, LLMResponseError):
                category = error.category
            elif isinstance(error, OSError):
                category = "file_error"
            else:
                category = "invalid_data"
            logging.getLogger(__name__).warning(
                "%s failed (%s)", node.__name__, type(error).__name__
            )
            return {
                "status": "failed",
                "error_category": category,
                "error": f"{node.__name__} failed ({type(error).__name__})."
            }

    return run


def has_status(result, *statuses):
    return isinstance(result, dict) and result.get("status") in statuses


# Step 2: Financial extraction node

@handle_agent_errors
def extraction_node(state: FinancialReportState):

    print("\n[LangGraph] Financial Extraction Node")

    fiscal_year = state.get("fiscal_year")
    if type(fiscal_year) is not int or not 2 <= fiscal_year <= 9999:
        return {"status": "failed", "error": "Invalid fiscal year.", "error_category": "invalid_year"}

    print("Current fiscal year:", fiscal_year)
    print("Previous fiscal year:", fiscal_year - 1)

    current_data = extract_financial_data(
        fiscal_year
    )

    if not has_status(current_data, "success"):
        return {"status": "failed", "error": "Current year extraction failed.",
                "error_category": "incomplete_data", "current_data": current_data}

    previous_data = extract_financial_data(
        fiscal_year - 1
    )

    if not has_status(previous_data, "success"):

        return {
            "current_data": current_data,
            "previous_data": previous_data,
            "status": "failed",
            "error_category": "incomplete_data",
            "error": "Financial extraction failed."
        }

    print("Financial extraction completed.")

    return {
        "current_data": current_data,
        "previous_data": previous_data,
        "status": "extraction_completed"
    }


# Step 3: Financial analysis node

@handle_agent_errors
def analysis_node(state: FinancialReportState):

    print("\n[LangGraph] Financial Analysis Node")

    if (state.get("status") != "extraction_completed"
            or not has_status(state.get("current_data"), "success")
            or not has_status(state.get("previous_data"), "success")):

        return {
            "status": "failed",
            "error": "Financial extraction is incomplete."
        }

    analysis = analyze_financial_data(
        state["current_data"],
        state["previous_data"]
    )

    if not has_status(analysis, "success"):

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

@handle_agent_errors
def research_node(state: FinancialReportState):

    print("\n[LangGraph] Business Intelligence Node")

    if (state.get("status") != "analysis_completed"
            or not has_status(state.get("analysis"), "success")):

        return {
            "status": "failed",
            "error": "Financial analysis is incomplete."
        }

    business_result = generate_business_insights(
        state["analysis"]
    )

    if not isinstance(business_result, dict):
        raise ValueError("Invalid research result.")
    if not has_status(business_result, "success", "partial_success"):

        return {
            "business_result": business_result,
            "status": "failed",
            "error_category": (business_result.get("error_category")
                               or business_result.get("status") or "invalid_response"),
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

@handle_agent_errors
def summary_node(state: FinancialReportState):

    print("\n[LangGraph] Executive Summary Node")

    if (state.get("status") != "research_completed"
            or not has_status(state.get("analysis"), "success")
            or not has_status(state.get("business_result"), "success", "partial_success")):

        return {
            "status": "failed",
            "error": "Business research is incomplete."
        }

    report = generate_executive_report(
        state["analysis"],
        state["business_result"]
    )

    if not isinstance(report, dict):
        raise ValueError("Invalid report.")
    if not has_status(report, "draft"):

        return {
            "report": report,
            "status": "failed",
            "error_category": (report.get("error_category")
                               or report.get("status") or "invalid_response"),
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

    if (not isinstance(state, dict) or state.get("status") != "draft"
            or not has_status(state.get("report"), "draft")):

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
        "approval_status": "invalid",
        "report": dict(report, status="failed", approval_status="invalid"),
        "error_category": "invalid_decision",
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


class ReportWorkflow:
    """Serialize starts and resumes on each local checkpoint thread."""

    def __init__(self):
        self._graph = builder.compile(checkpointer=checkpointer)
        # Bound the lock count even when clients generate a UUID per request.
        self._locks = [Lock() for _ in range(64)]

    def get_state(self, config):
        return self._graph.get_state(config)

    def invoke(self, input, config):
        settings = config["configurable"]
        thread = settings["thread_id"]
        if settings.get("checkpoint_id") or settings.get("checkpoint_ns"):
            raise ValueError("Use the current report thread, not a historical checkpoint.")
        with self._locks[hash(str(thread)) % len(self._locks)]:
            pending = self.get_state(config).interrupts
            if isinstance(input, Command):
                if not pending or input.resume is None or input.update or input.goto:
                    raise ValueError("A pending approval and a resume decision are required.")
                return self._graph.invoke(input, config)
            if pending:
                raise ValueError("Approval pending. Resume the existing report first.")
            if not isinstance(input, dict):
                raise ValueError("Expected a report request.")

            # LangGraph merges updates. Overwrite every channel for a new run,
            # including a missing year, without deleting checkpoint history.
            initial = dict.fromkeys(FinancialReportState.__annotations__)
            initial.update(fiscal_year=input.get("fiscal_year"), status="started")
            return self._graph.invoke(initial, config)


graph = ReportWorkflow()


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
