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
