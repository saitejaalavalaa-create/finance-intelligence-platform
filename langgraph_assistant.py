
import re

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

from langchain_router import route_with_langchain

from microsoft_rag import get_rag_response


# Step 1: Define shared workflow state

class FinancialState(TypedDict, total=False):

    question: str
    workflow: str
    command: str
    status: str
    answer: str
    sources: list[dict]
    relevant_sentences: int

# Step 2: Router node

def router_node(state: FinancialState):

    question = state["question"]

    workflow = choose_workflow(question)

    print("\n[Router Node]")
    print("Selected workflow:", workflow)

    return {
        "workflow": workflow
    }


# Step 3: Numerical financial node

def financial_node(state: FinancialState):

    print("\n[Financial Node]")

    question = state["question"]

    if re.fullmatch(
        COMMAND_PATTERN,
        question.strip().lower()
    ):

        command = question.strip().lower()

    else:

        command = route_with_langchain(question)

    if command is None:

        return {
            "answer": (
                "Unsupported calculation or "
                "missing financial parameters."
            )
        }

    print("Generated command:", command)

    answer = calculate_financial_answer(command)

    return {
        "command": command,
        "answer": answer
    }


# Step 4: Document RAG node

def document_node(state: FinancialState):

    print("\n[Document RAG Node]")

    question = state["question"]

    response = get_rag_response(question)

    return {
        "status": response["status"],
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
        "document": "document"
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

        except Exception as error:

            print("Workflow error:", error)
