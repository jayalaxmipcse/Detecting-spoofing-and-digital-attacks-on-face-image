import re

SQL_PATTERNS = [
    r"\bUNION\s+SELECT\b",
    r"\bOR\s+1\s*=\s*1\b",
    r"--",
    r";\s*DROP\s+TABLE\b",
    r"\bINSERT\s+INTO\b",
    r"\bDELETE\s+FROM\b"
]

def detect_sql_injection(text):
    if not text:
        return False

    for pattern in SQL_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            return True

    return False