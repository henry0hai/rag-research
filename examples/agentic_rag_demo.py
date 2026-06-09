from langchain_core.messages import HumanMessage
from rag_architectures.complex.agentic_rag import build_agentic_rag_chain

def run_demo():
    print("Initializing Agentic RAG Chain with qwen2.5:7b...")
    agent = build_agentic_rag_chain()
    
    question = "Search the local DB for what LangGraph is, then multiply 25 by 14."
    print(f"\nQuestion: {question}")
    print("\nRunning agent steps...")
    
    messages = [HumanMessage(content=question)]
    
    # Stream the agent's execution steps
    for event in agent.stream({"messages": messages}, stream_mode="values"):
        last_message = event["messages"][-1]
        
        if last_message.type == "ai":
            print(f"Agent: {last_message.content}")
            if last_message.tool_calls:
                print(f"[Tool Call]: {last_message.tool_calls}")
        elif last_message.type == "tool":
            print(f"Tool Output: {last_message.content}")
            
    print("\nFinal Output:")
    print("-" * 40)
    print(event["messages"][-1].content)
    print("-" * 40)

if __name__ == "__main__":
    run_demo()
