import os
from typing import List, Dict, Any
from typing_extensions import TypedDict
from pydantic import BaseModel, Field

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END

# ==========================================
# 1. INGESTION & ADVANCED CHUNKING
# ==========================================
# We use RecursiveCharacterTextSplitter to split by semantic boundaries (paragraphs, sentences).
print("--- Chunking and Ingesting Local Knowledge Base ---")
raw_docs = [
    Document(
        page_content="Error code ERR_FEDORA_404: Occurs when system indexes are corrupted. "
                     "Resolution: Run 'sudo dnf clean all && sudo dnf makecache' inside the target container.",
        metadata={"source": "sysadmin_manual.md"}
    )
]

# Strategic split: 200 characters with 30 character overlap to avoid severing context at chunk borders.
text_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=30)
chunks = text_splitter.split_documents(raw_docs)

# Vector Store initialization 
embeddings = OllamaEmbeddings(model="nomic-embed-text")
vectorstore = Chroma.from_documents(documents=chunks, embedding=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 1})


# ==========================================
# 2. TOOLS (Custom, External & MCP Mock)
# ==========================================
# Model Context Protocol (MCP) standardized how tools connect to LLMs
# We will ahve an internal system tool and an external diagnostic command executor.

def execute_container_diagnostic(error_code: str) -> str:
    """Queries the local simulated system runtime for live diagnostic logs."""
    if "404" in error_code:
        return "[SYSTEM LOG] Container runtime status: Degraded. Found unindexed system files."
    return "[SYSTEM LOG] Container runtime status: Operational. No immediate errors found."


# ==========================================
# 3. LANGGRAPH AGENT ORCHESTRATION
# ==========================================
class AgentState(TypedDict):
    query: str
    documents: List[Document]
    tool_output: str
    generation: str
    needs_tools: bool


# Initialize our local LLM with tool calling configurations
llm = ChatOllama(model="qwen3:4b", temperature=0)


# Node A: Retrieve Context from Vector Database
def retrieve_node(state: AgentState) -> Dict[str, Any]:
    print("-> Node: Retrieving from ChromaDB")
    docs = retriever.invoke(state["query"])
    return {"documents": docs}


# Node B: Evaluate Context Quality (Conditional Router)
class ContextGrade(BaseModel):
    is_relevant: bool = Field(description="Is the context directly useful to resolve the query?")


def evaluate_context_node(state: AgentState) -> Dict[str, Any]:
    print("-> Node: Evaluating Context Relevancy")
    # Using LLM-as-a-judge to dynamically route execution
    structured_llm = llm.with_structured_output(ContextGrade)
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an AI triage lead. Analyze if the provided context helps answer the query. Respond with true or false inside the schema."),
        ("human", "Query: {query} \n\n Context: {context}")
    ])
    
    context_str = "\n".join([d.page_content for d in state["documents"]])
    result = structured_llm.invoke(prompt.format(query=state["query"], context=context_str))
    
    # If context is irrelevant, set flag to route to live system tools
    return {"needs_tools": not result.is_relevant}


# Node C: Execute Tool Fallback
def tool_execution_node(state: AgentState) -> Dict[str, Any]:
    print("-> Node: Fallback Triggered! Executing System Tools")
    # Agent isolates the error code from the query and calls the appropriate system tool
    log_data = execute_container_diagnostic(state["query"])
    return {"tool_output": log_data}


# Node D: Generate Final Resolution Text
def generate_answer_node(state: AgentState) -> Dict[str, Any]:
    print("-> Node: Generating Final Resolution")
    prompt = f"Resolve this user query: {state['query']}.\n"
    if state.get("tool_output"):
        prompt += f"Use this live system diagnostic data: {state['tool_output']}"
    else:
        context_str = "\n".join([d.page_content for d in state["documents"]])
        prompt += f"Use this manual context: {context_str}"
        
    response = llm.invoke(prompt)
    return {"generation": response.content}


# Router logic based on state evaluation
def route_after_grading(state: AgentState) -> str:
    return "execute_tool" if state["needs_tools"] else "generate"


# Build the Graph Workflow
workflow = StateGraph(AgentState)

workflow.add_node("retrieve", retrieve_node)
workflow.add_node("evaluate", evaluate_context_node)
workflow.add_node("execute_tool", tool_execution_node)
workflow.add_node("generate", generate_answer_node)

workflow.set_entry_point("retrieve")
workflow.add_edge("retrieve", "evaluate")
workflow.add_conditional_edges(
    "evaluate",
    route_after_grading,
    {"execute_tool": "execute_tool", "generate": "generate"}
)
workflow.add_edge("execute_tool", "generate")
workflow.add_edge("generate", END)

agent_app = workflow.compile()