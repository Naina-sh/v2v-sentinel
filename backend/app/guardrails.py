import re


class OutputValidationError(ValueError):
    pass


def validate_report(markdown: str) -> str:
    """Basic output guardrail before an LLM report can reach the approval queue."""

    cleaned = markdown.replace("\x00", "").strip()
    cleaned = re.sub(r"[\x01-\x08\x0b\x0c\x0e-\x1f]", "", cleaned)
    if not 100 <= len(cleaned) <= 12_000:
        raise OutputValidationError("Generated report length is outside the allowed range")
    if re.search(r"<script|javascript:|GEMINI_API_KEY|-----BEGIN (RSA |EC )?PRIVATE KEY-----", cleaned, re.I):
        raise OutputValidationError("Generated report failed the content safety check")
    return cleaned
