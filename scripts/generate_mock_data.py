import os
import json
import csv
from pathlib import Path

DATA_DIR = Path("data")

def create_text_data():
    docs = [
        "LangChain is a framework for developing applications powered by language models.",
        "LangGraph is a library for building stateful, multi-actor applications with LLMs.",
        "RAG (Retrieval-Augmented Generation) is an AI framework for improving the quality of LLM-generated responses by grounding the model on external sources of knowledge.",
        "Chroma is a popular open-source vector database used in many AI applications."
    ]
    for i, doc in enumerate(docs):
        with open(DATA_DIR / f"doc_{i+1}.txt", "w") as f:
            f.write(doc)

def create_structured_data():
    # JSON data
    users = [
        {"id": 1, "name": "Alice", "role": "Engineer", "skills": ["Python", "Machine Learning"]},
        {"id": 2, "name": "Bob", "role": "Data Scientist", "skills": ["R", "Statistics"]}
    ]
    with open(DATA_DIR / "users.json", "w") as f:
        json.dump(users, f, indent=2)
        
    # CSV data
    with open(DATA_DIR / "metrics.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "accuracy", "latency_ms"])
        writer.writerow(["gpt-4", "0.95", "1200"])
        writer.writerow(["claude-3", "0.94", "1100"])

def create_dummy_image():
    # A valid 1x1 transparent PNG
    import base64
    png_data = base64.b64decode(
        b"iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
    )
    with open(DATA_DIR / "dummy_image.png", "wb") as f:
        f.write(png_data)

if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    create_text_data()
    create_structured_data()
    create_dummy_image()
    print("Mock data generated in data/")
