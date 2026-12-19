"""Seed a fictional DeskPilot demo database. All people, companies and products are invented.

Usage: python seed.py demo.db   (then backdate.py so stage history and trends look realistic)
"""

from __future__ import annotations

import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from deskpilot.db import init_db
from deskpilot.models import Campaign, Lead, Task
from deskpilot.tools import (
    add_lead,
    add_snippet,
    add_task,
    add_watched_folder,
    index_watched_folder,
    record_touch,
    update_lead,
    update_lead_stage,
)
from deskpilot.tools.campaigns import add_campaign

DB = sys.argv[1]
HERE = Path(__file__).parent
TODAY = date.today()


def d(days_ago: int) -> str:
    return (TODAY - timedelta(days=days_ago)).isoformat()


def at(days_ago: int, hour: int = 10) -> str:
    local = datetime.combine(TODAY - timedelta(days=days_ago), datetime.min.time()).replace(hour=hour, minute=30)
    return local.astimezone(timezone.utc).isoformat(timespec="seconds")


init_db(DB)
c_series = add_campaign(Campaign(name="LinkedIn: Onboarding teardown series", channel="LinkedIn posts", offer="Product",
                                 start_date=d(56), notes="Weekly posts tearing down SaaS onboarding flows"), db_path=DB)
c_ref = add_campaign(Campaign(name="Referral partners", channel="Referrals", offer="Consulting", start_date=d(60)), db_path=DB)
c_meet = add_campaign(Campaign(name="Product Leaders Meetup Dec", channel="Event", offer="Consulting",
                               start_date=d(21), end_date=d(21)), db_path=DB)

# (name, company, role, offer, value, campaign, source, fits(company, problem, authority, opportunity), pain)
LEADS = [
    ("Priya Menon", "Lumen Apps", "Head of Product", "Product", 18000, c_series, "LinkedIn post", (2, 2, 2, 2), "Trial users drop off before inviting a teammate"),
    ("Daniel Okafor", "Bluefin Health", "VP Product", "Consulting", 24000, c_ref, "Referral", (2, 2, 1, 2), "Patients abandon the booking flow on mobile"),
    ("Mei Lin", "Orbit Learning", "VP Engineering", "Product", 30000, c_series, "LinkedIn post", (2, 1, 1, 2), "Feedback scattered across five tools, nobody owns it"),
    ("Arjun Desai", "Meridian Retail", "CTO", "Consulting", 15000, c_meet, "Event", (2, 2, 2, 1), "Checkout abandonment at 72% on mobile"),
    ("Sofia Martins", "Tidewater Travel", "Head of CX", "Product", 12000, c_series, "LinkedIn post", (1, 2, 1, 1), "Reviews mention confusion but no one tags them"),
    ("Rahul Iyer", "Silverleaf Fitness", "COO", "Consulting", 9000, c_meet, "Event", (2, 1, 2, 1), "Members cancel in month two without saying why"),
    ("Hannah Becker", "Cobalt HR", "Director of Product", "Consulting", 20000, c_ref, "Referral", (1, 1, 2, 2), "New admin console has low adoption"),
    ("Karthik Raman", "Fernhill Studio", "Founder", "Product", 6000, c_series, "LinkedIn", (1, 1, 2, 0), "Too early for a research function"),
    ("Leila Haddad", "Peakline Logistics", "Head of Product", "Consulting", 22000, None, "Website", (1, 2, 1, 2), "Driver app onboarding takes a week"),
    ("Tom Whitaker", "Harbor Home", "CPO", "Product", 14000, c_ref, "Referral", (2, 2, 2, 1), "Churn spikes after the free trial ends"),
    ("Ananya Bose", "Kestrel Kids", "Product Manager", "Consulting", 7000, c_meet, "Event", (2, 2, 0, 1), "Parents skip the profile setup step"),
    ("Marco Rossi", "Quartz Games", "Product Lead", "Product", 10000, c_series, "LinkedIn post", (0, 1, 1, 1), "Interested in tooling, not in our segment"),
    ("Fatima Noor", "Crescent Media", "COO", "Consulting", 16000, c_ref, "Referral", (2, 1, 2, 2), "Subscriber churn with no clear reason"),
    ("Vikram Shah", "Northwind Software", "VP Product", "Product", 26000, c_series, "LinkedIn post", (2, 2, 2, 2), "Feature adoption stuck at 18%"),
]

ids = {}
for name, company, role, offer, value, camp, source, fits, pain in LEADS:
    first = name.split()[0].lower()
    slug = company.split()[0].lower()
    lead = add_lead(Lead(name=name, company=company, role=role, offer=offer, deal_value=value, source=source,
                         email=f"{first}@{slug}.example", linkedin_url=f"https://www.linkedin.com/in/{first}-{slug}-demo",
                         pain_point=pain, campaign_id=camp.id if camp else None), db_path=DB)
    update_lead(lead.id, fit_company=fits[0], fit_problem=fits[1], fit_authority=fits[2], fit_opportunity=fits[3], db_path=DB)
    ids[name] = lead.id


def touch(name, days_ago, direction, summary, channel="linkedin", context=None):
    record_touch(ids[name], direction=direction, channel=channel, summary=summary, occurred_at=at(days_ago),
                 context=context, db_path=DB)


# Eight weeks of activity, oldest first, so trends and history look real.
touch("Hannah Becker", 52, "outbound", "Intro via partner, shared the onboarding case study", "email")
touch("Fatima Noor", 50, "outbound", "Referral intro from a mutual partner", "email")
touch("Tom Whitaker", 47, "outbound", "Connected after partner intro, asked about post-trial churn")
touch("Karthik Raman", 45, "outbound", "Commented on his post about hiring a first designer, sent connection note")
touch("Marco Rossi", 44, "outbound", "Replied to his comment on the onboarding teardown post")
touch("Hannah Becker", 43, "inbound", "Interested, wants to understand the adoption research approach", "email")
touch("Fatima Noor", 41, "inbound", "Replied: unexplained churn is the biggest pain", "email")
touch("Tom Whitaker", 40, "inbound", "Asked for more info on how feedback themes are ranked")
touch("Marco Rossi", 38, "inbound", "Not interested, they build tooling in-house")
touch("Hannah Becker", 36, "outbound", "Discovery call held: scoped an adoption research sprint", "meeting", "meeting_held")
touch("Karthik Raman", 35, "inbound", "Not now, revisit after their Series A")
touch("Fatima Noor", 33, "outbound", "Discovery call held: walked through their churn survey", "meeting", "meeting_held")
touch("Tom Whitaker", 31, "outbound", "Sent the feedback-tagging one-pager", "email")
touch("Hannah Becker", 28, "outbound", "Proposal sent: 2-week adoption research sprint", "email", "proposal_sent")
touch("Fatima Noor", 26, "outbound", "Proposal sent: churn research retainer", "email", "proposal_sent")
touch("Arjun Desai", 21, "outbound", "Met at Product Leaders Meetup, sent follow-up note")
touch("Rahul Iyer", 21, "outbound", "Met at Product Leaders Meetup, connected on LinkedIn")
touch("Ananya Bose", 21, "outbound", "Met at Product Leaders Meetup, shared the setup-step checklist")
touch("Hannah Becker", 20, "inbound", "Signed the sprint proposal", "email")
touch("Tom Whitaker", 19, "inbound", "Will decide after their Q1 budget review", "email")
touch("Fatima Noor", 18, "inbound", "Chose an internal team for now, budget frozen", "email")
touch("Priya Menon", 17, "outbound", "Thanked her for liking the onboarding teardown, asked about trial drop-off")
touch("Vikram Shah", 16, "outbound", "Shared the feedback-tagging playbook after his comment")
touch("Mei Lin", 15, "outbound", "Connection note referencing her talk on product feedback")
touch("Sofia Martins", 14, "outbound", "Asked how they tag app-store reviews")
touch("Arjun Desai", 13, "inbound", "Interested, asked about checkout benchmarks", "email")
touch("Rahul Iyer", 12, "inbound", "Replied: cancellation survey answers are useless")
touch("Priya Menon", 11, "inbound", "Replied: 59% of trials never invite a teammate")
touch("Vikram Shah", 10, "inbound", "Asked for a demo of SignalBoard next week")
touch("Daniel Okafor", 9, "outbound", "Referral intro, shared the onboarding case study", "email")
touch("Leila Haddad", 9, "outbound", "Replied to website enquiry about driver onboarding", "email")
touch("Arjun Desai", 8, "outbound", "Discovery call held: mapped the mobile checkout steps", "meeting", "meeting_held")
touch("Vikram Shah", 7, "outbound", "Demo held: SignalBoard on their sample reviews", "meeting", "meeting_held")
touch("Daniel Okafor", 6, "inbound", "Keen to talk, booked a discovery call for Saturday", "email")
touch("Priya Menon", 6, "outbound", "Discovery call held: walked through the trial funnel", "meeting", "meeting_held")
touch("Mei Lin", 5, "inbound", "Interested, but wants to see pricing first")
touch("Vikram Shah", 4, "outbound", "Proposal sent: SignalBoard pilot for the core product", "email", "proposal_sent")
touch("Sofia Martins", 4, "outbound", "Follow-up: shared the review-tagging idea")
touch("Leila Haddad", 3, "inbound", "Asked for a proposal for a 6-week pilot", "email")
touch("Arjun Desai", 2, "outbound", "Sent the checkout benchmark summary", "email")
touch("Ananya Bose", 2, "outbound", "Follow-up on the setup-step checklist")

# Stage paths (audit history drives the funnel).
PATHS = {
    "Hannah Becker": ["Replied", "Discovery", "Proposal", "Closed"],
    "Fatima Noor": ["Replied", "Discovery", "Proposal", "Lost"],
    "Tom Whitaker": ["Replied"],
    "Marco Rossi": ["Replied", "Lost"],
    "Karthik Raman": ["Replied", "Lost"],
    "Vikram Shah": ["Replied", "Discovery", "Proposal"],
    "Priya Menon": ["Replied", "Discovery"],
    "Arjun Desai": ["Replied", "Discovery"],
    "Daniel Okafor": ["Replied", "Discovery"],
    "Leila Haddad": ["Replied"],
    "Rahul Iyer": ["Replied"],
    "Mei Lin": ["Replied"],
}
LOST = {"Fatima Noor": "Chose an internal team", "Marco Rossi": "Not our segment", "Karthik Raman": "Timing / too early"}
for name, path in PATHS.items():
    for stage in path:
        update_lead_stage(ids[name], stage, lost_reason=LOST.get(name) if stage == "Lost" else None, db_path=DB)

# Final next actions and next steps for a realistic "today".
NEXT = {
    "Priya Menon": (d(0), "Send SignalBoard trial plan with her funnel numbers"),
    "Daniel Okafor": (d(0), "Discovery call today 11:00"),
    "Vikram Shah": (d(2), "Follow up on the SignalBoard pilot proposal"),
    "Arjun Desai": (d(0), "Propose a 2-week checkout research sprint"),
    "Leila Haddad": (d(-1), "Send the 6-week pilot proposal"),
    "Mei Lin": (d(0), "Share pricing tiers and a short demo video"),
    "Sofia Martins": (d(1), None),
    "Rahul Iyer": (d(-2), "Ask for a sample of cancellation reasons"),
    "Ananya Bose": (d(-3), None),
    "Tom Whitaker": (d(-28), "Check in after Q1 budget review"),
}
for name, (nad, step) in NEXT.items():
    kwargs = {"next_action_date": nad}
    if step:
        kwargs["next_step"] = step
    update_lead(ids[name], **kwargs, db_path=DB)
update_lead(ids["Hannah Becker"], notes="Sprint delivered on time; ask for a referral in January.", db_path=DB)
update_lead(ids["Priya Menon"], notes="59% of trial accounts never invite a teammate. Feedback lives in Intercom, app reviews and a spreadsheet.", db_path=DB)

folder = add_watched_folder(HERE / "kb", label="Case studies & playbooks", db_path=DB)
index_watched_folder(folder.id, db_path=DB)

add_snippet("Discovery call link", "If it helps, here is a 20-minute slot to compare notes: https://example.com/book", db_path=DB)
add_snippet("Case study one-liner", "We raised a SaaS client's onboarding completion from 41% to 68% in six weeks.", db_path=DB)

add_task(Task(title="Publish post #4 in the onboarding teardown series", goal="Pipeline", due_date=d(0), priority="High"), db_path=DB)
add_task(Task(title="Prepare Bluefin discovery questions", goal="Discovery calls", due_date=d(0), priority="High"), db_path=DB)
add_task(Task(title="Ask Cobalt HR for a referral", goal="Referrals", due_date=d(1), priority="Medium"), db_path=DB)
add_task(Task(title="Update SignalBoard pricing one-pager", goal="Product", due_date=d(-3), priority="Medium"), db_path=DB)
# Today's calendar: a discovery call with an existing lead and an intro chat with someone new.
ics = HERE / "today.ics"
day = TODAY.strftime("%Y%m%d")
ics.write_text(
    "BEGIN:VCALENDAR\r\nVERSION:2.0\r\nPRODID:-//deskpilot-demo//EN\r\n"
    f"BEGIN:VEVENT\r\nUID:demo-1@example.com\r\nDTSTART:{day}T110000\r\nDTEND:{day}T113000\r\n"
    "SUMMARY:Discovery call: Bluefin Health\r\nATTENDEE;CN=Daniel Okafor:mailto:daniel@bluefin.example\r\n"
    "ATTENDEE;CN=Alex Rivera:mailto:alex@brightline.example\r\nEND:VEVENT\r\n"
    f"BEGIN:VEVENT\r\nUID:demo-2@example.com\r\nDTSTART:{day}T153000\r\nDTEND:{day}T160000\r\n"
    "SUMMARY:Intro chat: Quarry Commerce product team\r\nATTENDEE;CN=Elena Petrova:mailto:elena@quarry.example\r\n"
    "ATTENDEE;CN=Alex Rivera:mailto:alex@brightline.example\r\nEND:VEVENT\r\nEND:VCALENDAR\r\n",
    encoding="utf-8",
)
print("seeded", len(ids), "leads")
