from src.triage.mitre_retrieval import MitreRetriever


def main():
    retriever = MitreRetriever()

    query = "Repeated failed login attempts suggesting password guessing"

    results = retriever.retrieve(
        query=query,
        top_k=5,
        method="semantic",
    )

    print(f"Loaded techniques: {len(retriever.techniques)}")
    print(f"\nQuery: {query}\n")

    for result in results:
        print(
            f"{result['id']} | {result['name']} "
            f"| score={result['score']}"
        )

    print("\nATT&CK ID T1110 exists:",
          retriever.verify_technique_id("T1110"))


if __name__ == "__main__":
    main()