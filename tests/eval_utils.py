import pytest
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from rag_architectures.base.setup import get_agent_llm

def evaluate_accuracy(question: str, generated_answer: str, expected_fact: str) -> bool:
    """
    Uses an LLM as a judge to evaluate if the generated answer contains 
    the necessary factual information.
    """
    llm = get_agent_llm(temperature=0)
    prompt = PromptTemplate.from_template(
        "You are an expert evaluator grading an AI's answer.\n"
        "Question asked: {question}\n"
        "AI Generated Answer: {generated_answer}\n"
        "Expected Fact that MUST be present: {expected_fact}\n\n"
        "Does the AI Generated Answer contain the Expected Fact and accurately answer the question? "
        "Just reply with 'PASS' or 'FAIL'."
    )
    chain = prompt | llm | StrOutputParser()
    result = chain.invoke({
        "question": question,
        "generated_answer": generated_answer,
        "expected_fact": expected_fact
    }).strip().upper()
    
    return "PASS" in result
