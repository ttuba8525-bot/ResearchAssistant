import os
from typing import TypedDict, Annotated, List, Dict

from langchain_groq import ChatGroq
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

print("Groq Key:", os.getenv("GROQ_API_KEY"))
print("Tavily Key:", os.getenv("TAVILY_API_KEY"))
# -----------------------------
# LLM
# -----------------------------

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.1,
)

search_tool = TavilySearchResults(max_results=3)

# -----------------------------
# State
# -----------------------------

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    domain: str
    basic_problem: str
    research_gaps: List[str]
    paper_draft: Dict[str, str]
    next_step: str

# -----------------------------
# Helper
# -----------------------------

def create_agent(system_prompt: str):
    # Escape any curly braces that may appear in the prompt
    system_prompt = system_prompt.replace("{", "{{").replace("}", "}}")

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            MessagesPlaceholder(variable_name="messages"),
        ]
    )

    return prompt | llm

# -----------------------------
# Explorer Agent
# -----------------------------

def explorer_node(state: AgentState):

    search_results = search_tool.invoke(state["basic_problem"])
    search_text = str(search_results)
    search_text = search_text.replace("{", "{{").replace("}", "}}")
    system_prompt = f"""
You are an expert Research Explorer.

Research Domain:
{state["domain"]}

Research Problem:
{state["basic_problem"]}

Below are recent search results.

{search_results}

Summarize the latest research in 6-8 points.
"""

    agent = create_agent(system_prompt)

    response = agent.invoke(
        {
            "messages": state["messages"]
        }
    )

    return {
        "messages": [response],
        "next_step": "reviewer"
    }

# -----------------------------
# Reviewer Agent
# -----------------------------

def reviewer_node(state: AgentState):

    system_prompt = """
You are a Literature Review Expert.

Analyze the previous research summary.

Identify exactly THREE research gaps.

Return only bullet points.
"""

    agent = create_agent(system_prompt)

    response = agent.invoke(
        {
            "messages": state["messages"]
        }
    )

    gaps = []

    for line in response.content.split("\n"):
        line = line.strip()

        if line != "":
            gaps.append(line)

    gaps = gaps[:3]

    return {
        "messages": [response],
        "research_gaps": gaps,
        "next_step": "writer"
    }

# -----------------------------
# Writer Agent
# -----------------------------

def writer_node(state: AgentState):

    system_prompt = f"""
You are an Academic Research Paper Writer.

Research Domain:
{state["domain"]}

Problem:
{state["basic_problem"]}

Research Gaps:
{state["research_gaps"]}

Write a paper with

1. Abstract

2. Introduction

3. Literature Review

4. Proposed Methodology

5. Proposed Architecture

6. Expected Results

7. Conclusion

Formal IEEE writing style.
"""

    agent = create_agent(system_prompt)

    response = agent.invoke(
        {
            "messages": state["messages"]
        }
    )

    return {
        "messages": [response],
        "paper_draft": {
            "full_report": response.content
        },
        "next_step": "end"
    }

# -----------------------------
# Router
# -----------------------------

def router(state: AgentState):
    return state["next_step"]

# -----------------------------
# Build Graph
# -----------------------------

builder = StateGraph(AgentState)

builder.add_node("explorer", explorer_node)
builder.add_node("reviewer", reviewer_node)
builder.add_node("writer", writer_node)

builder.add_edge(START, "explorer")

builder.add_conditional_edges(
    "explorer",
    router,
    {
        "reviewer": "reviewer",
        "end": END
    }
)

builder.add_conditional_edges(
    "reviewer",
    router,
    {
        "writer": "writer",
        "end": END
    }
)

builder.add_edge("writer", END)

# -----------------------------
# Compile
# -----------------------------

app = builder.compile()
