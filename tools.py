"""The four tools my support agent can use.

Same data as my other projects: 6 support tickets in tickets.csv and
4 knowledge base articles, with the search index built by
build_index.py. All four tools only read, nothing here changes data.
"""

import csv
import sys
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.tools import tool
from langchain_ollama import OllamaEmbeddings

BASE_DIR = Path(__file__).parent
DB_DIR = BASE_DIR / "chroma_db"
TICKETS_FILE = BASE_DIR / "tickets.csv"

_store = None


def get_store():
    # Loaded on first use, not at import, so importing this file
    # never fails just because the index is not built yet.
    global _store
    if _store is None:
        if not DB_DIR.exists():
            print("Run python build_index.py first")
            sys.exit(1)
        embeddings = OllamaEmbeddings(model="nomic-embed-text")
        _store = Chroma(
            persist_directory=str(DB_DIR),
            embedding_function=embeddings,
            collection_name="support",
        )
    return _store


def _load_tickets():
    # Read fresh from the CSV on every call, so edits show up live.
    if not TICKETS_FILE.exists():
        return []
    with TICKETS_FILE.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _format_ticket(ticket):
    return (
        f"{ticket['id']}: {ticket['title']} "
        f"[{ticket['status']} | {ticket['priority']} | requester: {ticket['requester']} | "
        f"opened: {ticket['created']}] - {ticket['summary']}"
    )


@tool
def search_support(query: str) -> str:
    """Search past support tickets and knowledge base articles."""
    store = get_store()
    results = store.similarity_search(query, k=4)
    if not results:
        return "No matching tickets or articles found."
    parts = []
    for doc in results:
        source = doc.metadata.get("source", "unknown")
        kind = doc.metadata.get("type", "document")
        parts.append(f"[{kind}: {source}]\n{doc.page_content}")
    return "\n\n".join(parts)


@tool
def get_ticket(ticket_id: str) -> str:
    """Look up one support ticket by its ID (e.g. INC-1042) and return its details."""
    ticket_id = ticket_id.strip().upper()
    for ticket in _load_tickets():
        if ticket["id"].strip().upper() == ticket_id:
            return _format_ticket(ticket)
    return f"No ticket found with ID {ticket_id}."


@tool
def list_tickets(status: str = "", priority: str = "") -> str:
    """List support tickets, optionally filtered by status (Open, In Progress,
    Resolved) and/or priority (Low, Medium, High, Urgent). Returns at most 10."""
    status = status.strip().lower()
    priority = priority.strip().lower()
    matches = [
        t
        for t in _load_tickets()
        if (not status or t["status"].strip().lower() == status)
        and (not priority or t["priority"].strip().lower() == priority)
    ]
    if not matches:
        return "No tickets match those filters."
    return "\n".join(_format_ticket(t) for t in matches[:10])


@tool
def get_ticket_stats() -> str:
    """Return counts of tickets by status and by priority."""
    tickets = _load_tickets()
    by_status = {}
    by_priority = {}
    for t in tickets:
        by_status[t["status"]] = by_status.get(t["status"], 0) + 1
        by_priority[t["priority"]] = by_priority.get(t["priority"], 0) + 1
    lines = [f"Total tickets: {len(tickets)}", "By status:"]
    lines += [f"  {k}: {v}" for k, v in sorted(by_status.items())]
    lines.append("By priority:")
    lines += [f"  {k}: {v}" for k, v in sorted(by_priority.items())]
    return "\n".join(lines)
