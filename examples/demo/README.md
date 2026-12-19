# DeskPilot demo data

Everything here is **fictional**: "Alex Rivera" of "Brightline Studio" (a UX research studio with a
feedback-analytics product called SignalBoard) and fourteen invented leads at invented companies.
All email addresses use the reserved `.example` domain.

```bash
pip install -e ".[web]"
examples/demo/run_demo.sh             # seeded CRM, campaigns, history, tasks, knowledge base
examples/demo/run_demo.sh --with-llm  # also asks your local LLM for drafts and account reports
```

Then open http://127.0.0.1:8790. The demo uses its own database under `examples/demo/.demo/`
and never touches `data/deskpilot.db`. Dates are relative to today, so the brief always has
something due.

## About the author

The demo persona is invented, but DeskPilot itself was designed and built by
**Natarajan Ramasamy**, software engineer, systems architect and author of four hands-on
books on local-first AI: *Enterprise AI Workflow Automation*, *Building a Local AI Coding
Agent*, *Agentic AI — A Hands-On Guide* and *GraphRAG: Building an Intelligent Research
Assistant*.

[LinkedIn](https://www.linkedin.com/in/natarajan-ramasamy-7524a42/) ·
[Amazon author page](https://www.amazon.com/stores/author/B0H3T2MG83) ·
full bio, book links and contact: [docs/AUTHOR.md](../../docs/AUTHOR.md)
