
import re
import logging
from query_router import supports_numerical_question

from typing import TypedDict

from langgraph.graph import (
    StateGraph,
    START,
    END
)

from financial_assistant import choose_workflow

from financial_analysis import (
    calculate_financial_answer,
    COMMAND_PATTERN
)

from llm_response import LLMResponseError
from langchain_router import route_with_langchain

from microsoft_rag import get_rag_response


# Step 1: Define shared workflow state

class FinancialState(TypedDict, total=False):

    question: str
    workflow: str
    command: str
    status: str
    error_category: str
    company: str
    answer: str
    sources: list[dict]
    relevant_sentences: int

# Step 2: Router node

def router_node(state: FinancialState):

    question = state.get("question")
    if not isinstance(question, str) or not question.strip():
        return {"workflow": "stop", "status": "failed", "answer": "A question is required."}

    workflow = choose_workflow(question)
    if workflow == "unsupported":
        return {"workflow": workflow, "status": "unsupported",
                "answer": "Unsupported question for Microsoft's financial report."}

    print("\n[Router Node]")
    print("Selected workflow:", workflow)

    return {
        "workflow": workflow
    }


# Step 3: Numerical financial node

def financial_node(state: FinancialState):

    print("\n[Financial Node]")

    question = state.get("question")
    if not isinstance(question, str) or not question.strip():
        return {"status": "failed", "answer": "A question is required."}

    if not supports_numerical_question(question):
        return {"status": "unsupported", "answer": "Unsupported financial question."}

    if re.fullmatch(
        COMMAND_PATTERN,
        question.strip().lower()
    ):

        command = question.strip().lower()

    else:

        try:
            command = route_with_langchain(question)
        except LLMResponseError as error:
            logging.getLogger(__name__).warning("Numerical router failed (%s)", type(error).__name__)
            return {"status": "llm_service_error", "error_category": error.category,
                    "answer": "Financial routing service unavailable."}

    if command is None:

        return {
            "status": "unsupported",
            "answer": (
                "Unsupported calculation or "
                "missing financial parameters."
            )
        }

    print("Generated command:", command)

    try:
        answer = calculate_financial_answer(command)
    except (OSError, ValueError, ArithmeticError) as error:
        logging.getLogger(__name__).warning("Calculation failed (%s)", type(error).__name__)
        category = "file_error" if isinstance(error, OSError) else "invalid_data"
        return {"status": "failed", "error_category": category,
                "answer": "Unable to calculate from financial records."}

    return {
        "status": "success",
        "company": "Microsoft",
        "command": command,
        "answer": answer
    }


# Step 4: Document RAG node

def document_node(state: FinancialState):

    print("\n[Document RAG Node]")

    question = state.get("question")
    if not isinstance(question, str) or not question.strip():
        return {"status": "failed", "answer": "A question is required."}

    try:
        response = get_rag_response(question)
        if not isinstance(response, dict) or not {
            "status", "answer", "sources", "relevant_sentences"
        }.issubset(response):
            raise ValueError("Invalid document response.")
    except (OSError, ValueError) as error:
        logging.getLogger(__name__).warning("Document search failed (%s)", type(error).__name__)
        return {"status": "failed", "error_category": getattr(error, "category", "retrieval_error"),
                "answer": "Document search failed."}

    return {
        "status": response["status"],
        "error_category": response.get("error_category"),
        "answer": response["answer"],
        "sources": response["sources"],
        "relevant_sentences": response["relevant_sentences"]
    }

# Step 5: Conditional routing function

def select_next_node(state: FinancialState):

    return state["workflow"]


# Step 6: Create the graph

builder = StateGraph(FinancialState)


# Step 7: Register workflow nodes

builder.add_node(
    "router",
    router_node
)

builder.add_node(
    "financial",
    financial_node
)

builder.add_node(
    "document",
    document_node
)


# Step 8: Connect the starting point

builder.add_edge(
    START,
    "router"
)


# Step 9: Configure conditional routing

builder.add_conditional_edges(
    "router",
    select_next_node,
    {
        "numerical": "financial",
        "document": "document",
        "unsupported": END,
        "stop": END
    }
)


# Step 10: Connect ending points

builder.add_edge(
    "financial",
    END
)

builder.add_edge(
    "document",
    END
)


# Step 11: Compile the workflow

graph = builder.compile()


# Step 12: Interactive application

if __name__ == "__main__":

    print("\n--- LangGraph Financial Assistant ---")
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

            result = graph.invoke({
                "question": question
            })

            print("\n--- Final Graph Response ---")

            print(result["answer"])

        except (OSError, ValueError, ArithmeticError) as error:

            print("Workflow error:", error)
