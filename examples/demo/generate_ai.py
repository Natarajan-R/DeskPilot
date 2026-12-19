"""Optional: let your local LLM write demo drafts and account reports (needs DESKPILOT_LLM_* in .env)."""
import sys, time
from deskpilot.drafting import generate_lead_draft, generate_post_draft
from deskpilot.research import generate_account_report, set_report_status
from deskpilot.tools.crm import list_leads
from deskpilot.tools.drafts import update_draft_status
DB=sys.argv[1]; M="demo-memory.md"
ids={l.name:l.id for l in list_leads(db_path=DB)}
def t(label, fn):
    s=time.time(); r=fn(); print(f"{label}: {time.time()-s:.0f}s used_llm={getattr(r,'used_llm',None)} warn={getattr(r,'warning',None) or getattr(r,'warnings',None)}"); return r
r1=t("priya follow_up", lambda: generate_lead_draft(ids["Priya Menon"], "follow_up", memory_path=M, db_path=DB))
r2=t("daniel call", lambda: generate_lead_draft(ids["Daniel Okafor"], "call_script", memory_path=M, db_path=DB))
r3=t("vikram follow", lambda: generate_lead_draft(ids["Vikram Shah"], "follow_up", memory_path=M, db_path=DB))
r4=t("mei email", lambda: generate_lead_draft(ids["Mei Lin"], "email", instructions="Share pricing tiers briefly and offer a 3-minute demo video.", memory_path=M, db_path=DB))
r5=t("post", lambda: generate_post_draft("Why onboarding drop-off is a research problem before it is a design problem", memory_path=M, db_path=DB))
r6=t("research daniel", lambda: generate_account_report(ids["Daniel Okafor"], memory_path=M, db_path=DB))
r7=t("research priya", lambda: generate_account_report(ids["Priya Menon"], memory_path=M, db_path=DB))
set_report_status(r7.report.id, "reviewed", db_path=DB)
update_draft_status(r3.draft.id, "Approved", db_path=DB)
for r in (r1,r2,r3,r4,r5): print("----", r.draft.draft_type, "\n", r.draft.body[:700])
for r in (r6,r7): print("==== report", r.report.summary[:300], len(r.report.facts), len(r.report.hypotheses))
