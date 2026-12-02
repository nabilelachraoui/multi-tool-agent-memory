# Multi-tool support agent with memory

One agent, four tools, and it remembers you. Same 6 support tickets and 4 knowledge base articles as my other projects, but this time the agent can do more than search, and it keeps the conversation after you close the terminal.

## What it does

Four tools, all read-only:
- `search_support`: search past tickets and knowledge base articles
- `get_ticket`: look up one ticket by ID, like INC-1042
- `list_tickets`: list tickets, filtered by status or priority
- `get_ticket_stats`: counts by status and by priority

And a memory in two parts:
- Inside a run, the whole conversation stays in its LangGraph thread, so follow-up questions work ("and what ticket was that?").
- Between runs, every turn is saved in `memory.json` and loaded again next time. You can open that file and read exactly what the agent remembers. `python agent.py --new` wipes it and starts fresh.

The agent answers only from what the tools return, cites the ticket or article, and says plainly when it finds nothing. If you tell it your name, it remembers that too.

## How to run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python build_index.py
python agent.py
```

Ollama has to be running, same as my other projects. Type `quit` to stop.

One question at a time also works:

```bash
python agent.py "How many tickets are open?"
```

## Try the memory

First run:

```bash
python agent.py "Hi, I'm Nabil. How do I fix the VPN connection?"
```

Close it, open it again, and ask:

```bash
python agent.py "What was my name, and what ticket was that VPN fix from?"
```

It should answer both from memory, without searching again.

## Files

- `agent.py`: the agent, the memory, and the chat loop
- `tools.py`: the four tools
- `build_index.py`: builds the search index from the tickets and articles
- `tickets.csv` and `knowledge_base/`: the data
- `memory.json`: created on the first run, this is what the agent remembers
