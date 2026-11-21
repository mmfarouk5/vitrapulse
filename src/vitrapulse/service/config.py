"""Read required service settings from the deployment environment."""

import os


def required(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise ValueError(f"Missing setting {name}")
    return value
