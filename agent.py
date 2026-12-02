"""A support agent with four tools and a memory.

The tools: search the tickets and knowledge base, look up one ticket
by ID, list tickets by status or priority, and count tickets. All
read-only, same 6 tickets and 4 articles as my other projects.

The memory: every chat is saved in memory.json, and loaded again next
time, so the agent remembers what we talked about before, even after
you close the terminal. Inside one run it also keeps the whole
conversation in its LangGraph thread, so follow-up questions work.

Usage:
    python build_index.py   (once, before the first run)
    python agent.py         (chat, type quit to stop)
    python agent.py "How many tickets are open?"
    python agent.py --new   (forget everything and start fresh)
"""

import json
import sys
from pathlib import Path

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import MemorySaver

from tools import get_ticket, get_ticket_stats, list_tickets, search_support

BASE_DIR = Path(__file__).parent
MEMORY_FILE = BASE_DIR / "memory.json"

# Temperature 0 keeps the answers steady, so the model calls the
# tools instead of guessing.
agent = create_agent(
    model=ChatOllama(model="llama3.1", temperature=0),
    tools=[search_support, get_ticket, list_tickets, get_ticket_stats],
    system_prompt=(
        "You are a support agent. You have four tools: search_support to "
        "search past tickets and knowledge base articles, get_ticket to "
        "look up one ticket by ID, list_tickets to list tickets by status "
        "or priority, and get_ticket_stats for counts. Use the tools "
        "before answering anything about tickets or fixes, and only use "
        "what they return. Say which ticket ID or article name the answer "
        "came from. If the tools return nothing useful, say so plainly "
        "and do not guess. You also remember this conversation: if the "
        "user refers to something from an earlier turn, answer from that, "
        "and if they ask what you talked about before, tell them from "
        "memory. If they tell you their name, remember it and use it."
    ),
    checkpointer=MemorySaver(),
)

# One ongoing conversation, so every run picks up where the last one ended.
CONFIG = {"configurable": {"thread_id": "main"}}


def load_memory():
    """Past turns from memory.json, as chat messages. Empty on first run."""
    if not MEMORY_FILE.exists():
        return []
    try:
        saved = json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    messages = []
    for item in saved:
        if item.get("role") == "user":
            messages.append(HumanMessage(content=item.get("content", "")))
        elif item.get("role") == "assistant":
            messages.append(AIMessage(content=item.get("content", "")))
    return messages


def save_memory():
    """Write the whole thread back to memory.json after each turn."""
    state = agent.get_state(CONFIG)
    saved = []
    for msg in state.values.get("messages", []):
        content = msg.content
        if isinstance(content, list):
            content = " ".join(str(part) for part in content)
        if not isinstance(content, str) or not content.strip():
            continue
        if isinstance(msg, HumanMessage):
            saved.append({"role": "user", "content": content})
        elif isinstance(msg, AIMessage):
            saved.append({"role": "assistant", "content": content})
    MEMORY_FILE.write_text(json.dumps(saved, indent=2), encoding="utf-8")


def ask(question, history):
    """One turn: past turns plus the new question, then save what happened."""
    messages = list(history) + [HumanMessage(content=question)]
    result = agent.invoke({"messages": messages}, CONFIG)
    save_memory()
    return result["messages"][-1].content


def main():
    args = [a for a in sys.argv[1:] if a != "--new"]
    if "--new" in sys.argv[1:]:
        MEMORY_FILE.unlink(missing_ok=True)
        print("Memory cleared. Starting fresh.")
    history = load_memory()
    if history:
        print(f"I remember our last chat ({len(history)} messages).")

    if args:
        # One question, then stop. Good for a quick test.
        print(ask(" ".join(args), history))
        return

    print("Chat with the support agent. Type quit to stop.")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break
        if question.lower() in ("quit", "exit"):
            print("Bye.")
            break
        if not question:
            continue
        print("Agent:", ask(question, history))
        # The thread now holds this turn, so later turns only send
        # the new question, not the whole history again.
        history = []


if __name__ == "__main__":
    main()
