"""Basic ChatGMI usage and model discovery.

Set ``GMI_API_KEY`` before running. Calls are made only from ``main`` so this
file can be imported without contacting the API.
"""

from langchain_gmi import ChatGMI, list_gmi_models


def main() -> None:
    llm = ChatGMI(model="deepseek-v4.1-flash")
    response = llm.invoke("What makes GMI Cloud H100 clusters fast?")
    print(response.content)

    print("\nStreaming:")
    for chunk in llm.stream("Explain GPU inference in one sentence."):
        print(chunk.content, end="", flush=True)
    print()

    print("\nModels available to this API key:")
    for model in list_gmi_models():
        print(f"- {model['id']}: context_length={model['context_length']}")


if __name__ == "__main__":
    main()
