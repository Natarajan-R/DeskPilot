"""Strict Pydantic v2 schemas and enums for DeskPilot data entities."""

from __future__ import annotations

import re
from datetime import date, datetime
from enum import Enum
from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _validate_iso_date(value: str) -> str:
    if not _ISO_DATE_RE.fullmatch(value):
        raise ValueError(f"Expected ISO date YYYY-MM-DD, got {value!r}")
    date.fromisoformat(value)
    return value


def _validate_iso_datetime(value: str) -> str:
    if _ISO_DATE_RE.fullmatch(value):
        date.fromisoformat(value)
        return value
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError(f"Expected ISO date or datetime, got {value!r}") from exc
    return value


IsoDate = Annotated[str, AfterValidator(_validate_iso_date)]
IsoDateTime = Annotated[str, AfterValidator(_validate_iso_datetime)]


class LeadStage(str, Enum):
    """Pipeline stage for a Mini CRM lead."""

    CONNECTED = "Connected"
    REPLIED = "Replied"
    DISCOVERY = "Discovery"
    PROPOSAL = "Proposal"
    CLOSED = "Closed"
    LOST = "Lost"


class DraftType(str, Enum):
    """Supported outreach and content draft formats."""

    LINKEDIN_DM = "linkedin_dm"
    EMAIL = "email"
    FOLLOW_UP = "follow_up"
    LINKEDIN_POST = "linkedin_post"
    CALL_SCRIPT = "call_script"


class DraftStatus(str, Enum):
    """Approval lifecycle status for a draft."""

    PENDING_APPROVAL = "Pending Approval"
    APPROVED = "Approved"
    SENT = "Sent"
    REJECTED = "Rejected"


class DocumentType(str, Enum):
    """Category of an indexed local document."""

    BOOK = "book"
    WEB_PDF = "web_pdf"
    NOTE = "note"


class TaskPriority(str, Enum):
    """Priority level for a task."""

    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"


class TaskStatus(str, Enum):
    """Execution status for a task."""

    TODO = "Todo"
    IN_PROGRESS = "In Progress"
    WAITING = "Waiting"
    DONE = "Done"


class Offer(str, Enum):
    """Which business line a lead is for (product vs consulting motion)."""

    PRODUCT = "Product"
    CONSULTING = "Consulting"


class TouchChannel(str, Enum):
    """Channel through which an interaction happened."""

    LINKEDIN = "linkedin"
    EMAIL = "email"
    CALL = "call"
    MEETING = "meeting"
    OTHER = "other"


class TouchDirection(str, Enum):
    """Whether an interaction was sent by you (outbound) or received from the lead (inbound)."""

    OUTBOUND = "outbound"
    INBOUND = "inbound"


class TouchContext(str, Enum):
    """What an interaction was about; drives context-aware follow-up timing."""

    ASKED_FOR_DEMO = "asked_for_demo"
    ASKED_FOR_PROPOSAL = "asked_for_proposal"
    ASKED_FOR_INFO = "asked_for_info"
    INTERESTED = "interested"
    DECIDING_LATER = "deciding_later"
    NOT_NOW = "not_now"
    NOT_INTERESTED = "not_interested"
    REFERRAL = "referral"
    MEETING_HELD = "meeting_held"
    PROPOSAL_SENT = "proposal_sent"
    NO_RESPONSE = "no_response"


class ReportStatus(str, Enum):
    """Human review state of an AI account report."""

    UNREVIEWED = "unreviewed"
    REVIEWED = "reviewed"
    REJECTED = "rejected"


ACTIVE_STAGES = frozenset({"Connected", "Replied", "Discovery", "Proposal"})

# Suggested lost reasons (free text is also accepted).
LOST_REASONS = (
    "Price / budget",
    "No decision / went quiet",
    "Chose a competitor",
    "Building it in-house",
    "Bad timing",
    "Not a fit",
    "Other",
)

FitScore = Annotated[int, Field(ge=0, le=2)]

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def validate_email_value(value: str | None) -> str | None:
    """Return a normalized email or raise ValueError for an obviously malformed address."""
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    if not _EMAIL_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid email address: {cleaned!r}")
    return cleaned


def validate_url_value(value: str | None) -> str | None:
    """Return a cleaned http(s) URL or raise ValueError (blocks javascript:/data: links)."""
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    if "://" not in cleaned and re.match(r"^(www\.)?linkedin\.com/", cleaned, re.IGNORECASE):
        cleaned = "https://" + cleaned
    if not re.match(r"^https?://[^\s/$.?#][^\s]*$", cleaned, re.IGNORECASE):
        raise ValueError(f"URL must start with http:// or https://, got {cleaned!r}")
    return cleaned


class _DeskPilotModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Lead(_DeskPilotModel):
    """A contact or sales opportunity tracked in the Mini CRM."""

    id: int | None = None
    name: str = Field(min_length=1, max_length=200)
    company: str | None = None
    role: str | None = None
    linkedin_url: str | None = None
    email: str | None = None
    source: str | None = None
    stage: LeadStage = LeadStage.CONNECTED
    pain_point: str | None = None
    next_action_date: IsoDate | None = None
    last_contact_at: IsoDateTime | None = None
    notes: str | None = None
    deal_value: float | None = Field(default=None, ge=0)
    expected_close_date: IsoDate | None = None
    offer: Offer | None = None
    next_step: str | None = Field(default=None, max_length=500)
    fit_company: FitScore | None = None
    fit_problem: FitScore | None = None
    fit_authority: FitScore | None = None
    fit_opportunity: FitScore | None = None
    lost_reason: str | None = Field(default=None, max_length=500)
    campaign_id: int | None = Field(default=None, ge=1)
    created_at: IsoDateTime | None = None


class Campaign(_DeskPilotModel):
    """A named outreach effort (post series, event, referral drive) that leads can belong to."""

    id: int | None = None
    name: str = Field(min_length=1, max_length=120)
    channel: str | None = Field(default=None, max_length=60)
    offer: Offer | None = None
    start_date: IsoDate | None = None
    end_date: IsoDate | None = None
    notes: str | None = Field(default=None, max_length=2000)
    created_at: IsoDateTime | None = None


class Touch(_DeskPilotModel):
    """A single logged interaction with a lead (message sent, reply received, call, meeting)."""

    id: int | None = None
    lead_id: int = Field(ge=1)
    occurred_at: IsoDateTime
    channel: TouchChannel = TouchChannel.LINKEDIN
    direction: TouchDirection = TouchDirection.OUTBOUND
    summary: str | None = Field(default=None, max_length=4000)
    draft_id: int | None = None
    context: TouchContext | None = None
    created_at: IsoDateTime | None = None


class Draft(_DeskPilotModel):
    """An outreach message or content draft gated by human approval."""

    id: int | None = None
    lead_id: int | None = Field(default=None, ge=1)
    draft_type: DraftType
    subject: str | None = None
    body: str = Field(min_length=1)
    citations_json: str | None = None
    status: DraftStatus = DraftStatus.PENDING_APPROVAL
    created_at: IsoDateTime | None = None


class Task(_DeskPilotModel):
    """An actionable task optionally tied to a high-level goal."""

    id: int | None = None
    goal: str | None = None
    title: str = Field(min_length=1, max_length=300)
    due_date: IsoDate | None = None
    priority: TaskPriority = TaskPriority.MEDIUM
    status: TaskStatus = TaskStatus.TODO
    created_at: IsoDateTime | None = None


class Document(_DeskPilotModel):
    """Metadata for a locally indexed book, saved web PDF, or note."""

    id: int | None = None
    file_path: str = Field(min_length=1)
    title: str | None = None
    doc_type: DocumentType | None = None
    sha256_hash: str = Field(min_length=64, max_length=64, pattern=r"^[0-9a-fA-F]{64}$")
    page_count: int | None = Field(default=None, ge=0)
    indexed_at: IsoDateTime | None = None


class QueryCacheEntry(_DeskPilotModel):
    """A cached research query result with a time-to-live in days."""

    id: int | None = None
    query_text: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    sources_json: str | None = None
    ttl_days: int = Field(default=7, ge=0)
    created_at: IsoDateTime | None = None


class Snippet(_DeskPilotModel):
    """A reusable piece of message text (intro, case-study line, call-to-action)."""

    id: int | None = None
    title: str = Field(min_length=1, max_length=200)
    body: str = Field(min_length=1, max_length=4000)
    created_at: IsoDateTime | None = None


class AuditLogEntry(_DeskPilotModel):
    """An immutable audit record for a mutating DeskPilot operation."""

    id: int | None = None
    action: str = Field(min_length=1)
    payload_json: str | None = None
    created_at: IsoDateTime | None = None

