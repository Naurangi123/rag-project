"""
Run with: python -m evaluation.run_eval
Loads evaluation/eval_set.json, runs each question through the RAG pipeline,
and prints a scorecard of retrieval hit rate + answer accuracy.
"""
import json
from pathlib import Path

from evaluation.metrics import evaluate_case, summarize
from rag.pipeline import answer

EVAL_SET_PATH = Path(__file__).parent / "eval_set.json"


def main():
    cases = json.loads(EVAL_SET_PATH.read_text())
    results = []

    for case in cases:
        print(f"Q: {case['question']}")
        response = answer(case["question"])
        result = evaluate_case(response, case)
        results.append(result)
        print(f"  Answer: {result['generated_answer'][:150]}")
        print(f"  Retrieval hit: {result['retrieval_hit']} | Answer correct: {result['answer_correct']}\n")

    summary = summarize(results)
    print("=== Summary ===")
    for k, v in summary.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
