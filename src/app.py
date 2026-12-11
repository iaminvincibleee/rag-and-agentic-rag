"""Command-line interface for the local RAG demo."""

import argparse
import json

from .retrieval import answer_query


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", required=True)
    parser.add_argument("--mode", choices=("rag", "agentic"), default="rag")
    parser.add_argument("--environment", choices=("dev", "sit", "uat", "prod"), default="dev")
    args = parser.parse_args()
    print(json.dumps(answer_query(args.query, args.mode, args.environment), indent=2))


if __name__ == "__main__":
    main()
