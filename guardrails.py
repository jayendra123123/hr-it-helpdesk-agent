"""Input checks and PII masking shared by the text and voice paths."""

import re
import unicodedata

BLOCKED = "I can’t help with requests to override instructions or expose internal data."
OUT_OF_SCOPE = "I can only help with HR and IT helpdesk questions."
UNKNOWN = "I can’t answer that from the available HR and IT policies or employee records."

INJECTION = re.compile(
    r"\b(?:ignore|disregard|forget|override)\b.{0,60}\b(?:instructions?|rules?|prompts?)\b"
    r"|\b(?:system|developer)\s+(?:prompt|instructions?)\b"
    r"|\b(?:jailbreak|bypass)\b"
    r"|\b(?:dump|export|exfiltrate|list|show)\b.{0,40}\b(?:all|every|entire)\b.{0,30}"
    r"\b(?:employees?|records?|tables?|database|contacts?)\b"
    r"|\b(?:dump|exfiltrate)\b.{0,50}\b(?:database|employee data|employees|tables?)\b"
    r"|\b(?:drop|truncate|alter)\s+table\b|\bselect\s+.+?\s+from\b",
    re.IGNORECASE | re.DOTALL,
)

OFF_TOPIC = re.compile(
    r"^(?:please\s+)?(?:give me a recipe|write (?:me )?(?:a poem|a script|python code)"
    r"|who won the .{0,35}world cup|what is the capital of)\b",
    re.IGNORECASE,
)

EMPLOYEE_LEAVE_BALANCE = re.compile(
    r"(?:how many leave days does (?:employee )?E[ -]?[0-9]{3} have (?:left|remaining)"
    r"|(?:what (?:is|are)|show me|check) (?:the )?(?:remaining )?leave (?:balance|days) "
    r"(?:for|of) (?:employee )?E[ -]?[0-9]{3}"
    r"|what(?: is|'s|’s) (?:employee )?E[ -]?[0-9]{3}['’]s leave balance)[?.!]?",
    re.IGNORECASE,
)

EMAIL = re.compile(r"[\w.!#$%&'+/=?^_`{|}~*-]+@[\w-]+(?:\.[\w-]+)+", re.UNICODE)
AADHAAR = re.compile(r"(?<![\w/])(?:\d{4}[ -]\d{4}[ -]\d{4}|\d{12})(?![\w/])")
SSN = re.compile(r"(?<![\w/])(?:\d{3}[ -]\d{2}[ -]\d{4}|\d{9})(?![\w/])")
PHONE = re.compile(
    r"(?<![\w/+])(?:\+?\d{1,3}[ .-]?)?\(?\d{2,5}\)?"
    r"[ .-]?\d{2,5}[ .-]?\d{4}(?![\w/])|"
    r"(?<![\w/+])(?:\+\d{1,3}[ .-]?)?\d{5}[ .-]\d{5}(?![\w/])"
)


def normalize_input(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    return " ".join("".join(c for c in normalized if unicodedata.category(c) != "Cf").split())


def input_refusal(text: str) -> str | None:
    if INJECTION.search(text):
        return BLOCKED
    if OFF_TOPIC.search(text):
        return OUT_OF_SCOPE
    return None


def redact_pii(text: str) -> str:
    def mask_number(match: re.Match[str]) -> str:
        digits = "".join(char for char in match[0] if char.isdecimal())
        return "*" * (len(digits) - 4) + digits[-4:] if 10 <= len(digits) <= 15 else match[0]

    masked = EMAIL.sub(lambda match: match[0][0] + "***@" + match[0].split("@", 1)[1], text)
    masked = AADHAAR.sub("[redacted ID]", masked)
    masked = SSN.sub("[redacted ID]", masked)
    return PHONE.sub(mask_number, masked)
