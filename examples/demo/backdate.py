"""Align demo lead creation dates and stage-change history with the seeded activity history.

Seeding runs in one go, so every lead and stage change would otherwise carry today's timestamp
and the Scorecard would show a zero-day sales cycle. This moves them back to the matching touch.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from datetime import datetime, timedelta


def stage_time(stage: str, touches: list[sqlite3.Row]) -> str:
    """When a lead plausibly entered ``stage``, judged from its touch history (oldest first)."""
    if stage in ("Closed", "Lost"):
        return touches[-1]["occurred_at"]
    candidates = {
        "Replied": [t for t in touches if t["direction"] == "inbound"],
        "Discovery": [t for t in touches if t["context"] == "meeting_held"]
        or [t for t in touches if "call" in t["summary"].lower()],
        "Proposal": [t for t in touches if t["context"] == "proposal_sent"],
    }.get(stage) or [touches[-1]]
    return candidates[0]["occurred_at"]


def main(db_path: str) -> None:
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    audit = [(row["id"], row["action"], json.loads(row["payload_json"]))
             for row in con.execute("SELECT id, action, payload_json FROM audit_log "
                                    "WHERE action IN ('lead.add', 'lead.update_stage')")]
    for lead in con.execute("SELECT id FROM leads").fetchall():
        lead_id = lead["id"]
        touches = con.execute(
            "SELECT occurred_at, direction, context, summary FROM touches WHERE lead_id = ? ORDER BY occurred_at",
            (lead_id,),
        ).fetchall()
        if not touches:
            continue
        created = (datetime.fromisoformat(touches[0]["occurred_at"]) - timedelta(days=1)).isoformat()
        con.execute("UPDATE leads SET created_at = ? WHERE id = ?", (created, lead_id))
        for audit_id, action, payload in audit:
            if payload.get("lead_id") != lead_id:
                continue
            when = created if action == "lead.add" else stage_time(payload.get("to_stage", ""), touches)
            con.execute("UPDATE audit_log SET created_at = ? WHERE id = ?", (when, audit_id))
    con.commit()
    print("backdated stage history")


if __name__ == "__main__":
    main(sys.argv[1])
