import pytest
from deepeval.metrics import FaithfulnessMetric, AnswerRelevanceMetric
from deepeval.test_case import LLMTestCase
from deepeval.models import OllamaModel
from agent import agent_app

@pytest.mark.parametrize("query,expected_keyword", [
    ("How do I fix error code ERR_FEDORA_404?", "dnf clean all"),
    ("Trigger a runtime check on system error 500.", "Degraded")
])
def test_agent_pipeline(query, expected_keyword):
    # 1. Run our graph pipeline
    result = agent_app.invoke({"query": query, "documents": [], "tool_output": "", "generation": "", "needs_tools": False})
    output_text = result["generation"]
    
    # Assert fundamental structural correctness
    assert len(output_text) > 0
    
    # 2. Programmatic LLM-As-A-Judge Evaluation via DeepEval
    # Initialize Qwen as the judge model
    local_judge = OllamaModel(model="qwen2.5:3b", base_url="http://localhost:11434")
    
    # Build a standardized evaluation payload
    test_case = LLMTestCase(
        input=query,
        actual_output=output_text,
        retrieval_context=[d.page_content for d in result["documents"]] if result["documents"] else ["Live tool data used."]
    )
    
    # Quantify relevance programmatically
    relevance_metric = AnswerRelevanceMetric(threshold=0.5, model=local_judge)
    relevance_metric.measure(test_case)
    
    print(f"\nQuery: {query}")
    print(f"Eval Score: {relevance_metric.score} | Reason: {relevance_metric.reason}")
    assert relevance_metric.score >= 0.5