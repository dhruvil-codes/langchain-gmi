"""Extract a typed support-ticket record with ChatGMI.

Set ``GMI_API_KEY`` before running. The API call occurs only from ``main``.
"""

from pydantic import BaseModel, Field

from langchain_gmi import ChatGMI


class SupportTicket(BaseModel):
    """A compact record extracted from a support message."""

    category: str = Field(description="Short issue category")
    urgency: int = Field(ge=1, le=5, description="Urgency from 1 (low) to 5 (high)")
    summary: str = Field(description="One-sentence summary of the issue")


def main() -> None:
    extractor = ChatGMI(model="deepseek-v4.1-flash").with_structured_output(
        SupportTicket
    )
    ticket = extractor.invoke(
        "Our account is locked, and the whole team cannot access the system "
        "before a deadline."
    )
    print(ticket.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
