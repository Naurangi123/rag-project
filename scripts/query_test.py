"""
Run with: python -m scripts.query_test
Interactive REPL for manually testing retrieval + generation quality
before wiring up the API.
"""
from rag.pipeline import answer

if __name__ == "__main__":
    print("RAG query tester. Type a question, or 'quit' to exit.\n")
    while True:
        query = input("> ").strip()
        if query.lower() in ("quit", "exit"):
            break
        if not query:
            continue

        result = answer(query)
        print(f"\nAnswer: {result.answer}")
        print(f"Sources: {result.sources}\n")
