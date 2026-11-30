import argparse
import os
from typing import Literal, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph


class JokeState(TypedDict):
    topic: str
    joke: str
    improved_joke: str
    final_joke: str


def build_workflow(llm: BaseChatModel):
    def generate_joke(state: JokeState):
        message = llm.invoke(f"Write a short joke about {state['topic']}")
        return {"joke": str(message.content)}

    def check_punchline(state: JokeState) -> Literal["Pass", "Fail"]:
        if "?" in state["joke"] or "!" in state["joke"]:
            return "Pass"
        return "Fail"

    def improve_joke(state: JokeState):
        message = llm.invoke(
            f"Make this joke funnier by adding wordplay: {state['joke']}"
        )
        return {"improved_joke": str(message.content)}

    def polish_joke(state: JokeState):
        message = llm.invoke(
            f"Add a surprising twist to this joke: {state['improved_joke']}"
        )
        return {"final_joke": str(message.content)}

    workflow = StateGraph(JokeState)
    workflow.add_node("generate_joke", generate_joke)
    workflow.add_node("improve_joke", improve_joke)
    workflow.add_node("polish_joke", polish_joke)
    workflow.add_edge(START, "generate_joke")
    workflow.add_conditional_edges(
        "generate_joke",
        check_punchline,
        {"Fail": "improve_joke", "Pass": END},
    )
    workflow.add_edge("improve_joke", "polish_joke")
    workflow.add_edge("polish_joke", END)
    return workflow.compile()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a joke with LangGraph.")
    parser.add_argument("topic", help="What the joke should be about")
    args = parser.parse_args()

    model = ChatOllama(model=os.getenv("OLLAMA_MODEL", "llama3.2"))
    state = build_workflow(model).invoke({"topic": args.topic})

    print("Initial joke:")
    print(state["joke"])
    if "improved_joke" in state:
        print("\nImproved joke:")
        print(state["improved_joke"])
        print("\nFinal joke:")
        print(state["final_joke"])
    else:
        print("\nFinal joke:")
        print(state["joke"])


if __name__ == "__main__":
    main()
