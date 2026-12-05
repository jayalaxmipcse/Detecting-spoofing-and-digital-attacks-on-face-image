import re

SUSPICIOUS_PATTERNS = [
    r"<script",
    r"javascript:",
    r"\.\./",
    r"/etc/passwd",
    r"union\s+select",
    r"or\s+1\s*=\s*1"
]


def detect_suspicious_request(request_data):

    if not request_data:
        return False

    for pattern in SUSPICIOUS_PATTERNS:

        if re.search(pattern, request_data, re.IGNORECASE):
            return True

    return False