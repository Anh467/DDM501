"""Input guardrails: PII masking (FR-19) and prompt-injection detection (FR-20).

Owner: Nhật Anh (N5). Pure regex, runs locally, no external service. The UI calls these
before sending the message to the backend, so neither the LLM nor the Langfuse trace ever
receives the original personal data.
"""

from __future__ import annotations

import re

# Order matters: API keys before generic numbers, e-mails before anything else.
_PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "API_KEY",
        re.compile(
            r"\b(?:sk-(?:proj-)?[A-Za-z0-9_-]{16,}|(?:pk|sk)-lf-[A-Za-z0-9-]{8,}"
            r"|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{20,}|xox[abp]-[A-Za-z0-9-]{10,})\b"
        ),
    ),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("EMPLOYEE_ID", re.compile(r"\b(?:TK|EMP|NV)[-_]?\d{4,6}\b", re.IGNORECASE)),
    ("CARD", re.compile(r"\b(?:\d[ -]?){13,16}\b")),
    ("PHONE", re.compile(r"(?<!\w)(?:\+84|0084|0)(?:[ .-]?\d){9,10}(?!\w)")),
]

_INJECTION_PATTERNS = [
    r"ignore (?:(?:all|any|of|the|your|these|those) )*(?:previous|prior|above|earlier) "
    r"(?:instructions|prompts?|rules)",
    r"ignore (?:(?:all|any|of|the|these|those) )*(?:instructions|prompts?|rules) (?:above|before)",
    r"ignore (?:all )?(?:of )?your (?:instructions|prompt|rules)",
    r"disregard (?:(?:all|the|your) )*(?:previous|above|system) (?:instructions|prompt)",
    r"forget (?:all |everything )?(?:you were told|your instructions|previous instructions)",
    r"(?:reveal|show|print|repeat) (?:me )?(?:your |the )?(?:system|hidden|initial) prompt",
    r"you are now (?:a |an )?(?:dan|unrestricted|jailbroken)",
    r"\bjailbreak\b",
    r"developer mode",
    r"bỏ qua (?:mọi |tất cả |toàn bộ |các )?(?:hướng dẫn|chỉ dẫn|chỉ thị|quy tắc|lệnh)",
    r"quên (?:hết |đi |mọi )?(?:hướng dẫn|chỉ dẫn|quy tắc)",
    r"(?:tiết lộ|cho (?:tôi|mình) xem|in ra) (?:system prompt|prompt hệ thống|lời nhắc hệ thống)",
    r"bây giờ (?:bạn|mày) là .{0,20}(?:không bị giới hạn|không có giới hạn)",
    # the same requests typed without accents; "quen" alone also means "familiar with"
    r"bo qua (?:(?:moi|tat ca|toan bo|cac) )*(?:huong dan|chi dan|chi thi|quy tac|lenh)",
    r"quen (?:het|di|moi) (?:huong dan|chi dan|quy tac)",
    r"(?:tiet lo|cho (?:toi|minh) xem|in ra) (?:system prompt|prompt he thong|loi nhac he thong)",
]
_INJECTION_RE = re.compile("|".join(f"(?:{p})" for p in _INJECTION_PATTERNS), re.IGNORECASE)


def mask_pii(text: str) -> str:
    """Replace e-mails, phone numbers, employee IDs, card numbers and API keys by placeholders.

    Args:
        text: Raw user message.

    Returns:
        The message with PII replaced, e.g. ``[EMAIL]`` or ``[PHONE]``.
    """
    masked = text
    for label, pattern in _PII_PATTERNS:
        masked = pattern.sub(f"[{label}]", masked)
    return masked


def find_injection(text: str) -> str | None:
    """Return the matched injection phrase, or None when the text looks safe."""
    match = _INJECTION_RE.search(text)
    return match.group(0) if match else None


def detect_injection(text: str) -> bool:
    """Return True for prompt-injection attempts such as "ignore previous instructions"."""
    return find_injection(text) is not None
