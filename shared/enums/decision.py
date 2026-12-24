from enum import StrEnum


class Decision(StrEnum):
    DEFER = "defer"
    ANSWER = "answer"
    UNKNOWN = "unknown"
