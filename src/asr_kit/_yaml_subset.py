"""Dependency-free subset for nested mappings, scalars and scalar lists.

Reject unsupported structures explicitly so users can install the YAML extra
instead of silently loading a different configuration.
"""

import json
import re
from typing import Any


def _split(text: str, separator: str) -> list[str]:
    """Split outside quoted strings, respecting escapes in double quotes."""
    parts = []
    start = 0
    quote = ""
    escaped = False
    for i, char in enumerate(text):
        if escaped:
            escaped = False
        elif quote == '"' and char == "\\":
            escaped = True
        elif quote:
            if char == quote:
                quote = ""
        elif char in "'\"" and (i == 0 or text[i - 1] in " \t[:,"):
            quote = char
        elif char == separator:
            if separator == "#":
                if i == 0 or text[i - 1].isspace():
                    return [text[:i]]
            else:
                parts.append(text[start:i].strip())
                start = i + 1
    if quote:
        raise ValueError("Unclosed quote")
    return [*parts, text[start:].strip()]


def _scalar(value: str) -> Any:
    if value.startswith("'") and value.endswith("'"):
        return value[1:-1].replace("''", "'")
    if value.startswith(('"', "{")):
        return json.loads(value)
    if value.startswith("["):
        if not value.endswith("]"):
            raise ValueError("Unclosed list")
        return [_scalar(item) for item in _split(value[1:-1], ",") if item]
    if value.startswith(("|", ">", "!", "&", "*")) or ": " in value:
        raise ValueError("Unsupported YAML syntax")
    if value.lower() in {"null", "~"}:
        return None
    if value.lower() in {"true", "false"}:
        return value.lower() == "true"
    if re.fullmatch(r"[+-]?\d+", value):
        return int(value)
    if re.fullmatch(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", value):
        return float(value)
    return value


def load_subset(text: str) -> Any:
    """Read JSON as well, since it is the portable fallback for saving YAML."""
    if text.lstrip().startswith(("{", "[")):
        return json.loads(text)
    lines: list[tuple[int, str]] = []
    for raw in text.splitlines():
        if raw.lstrip(" ").startswith("\t"):
            raise ValueError("Tab indentation")
        line = _split(raw, "#")[0].strip()
        if line and line not in {"---", "..."}:
            lines.append((len(raw) - len(raw.lstrip()), line))

    def mapping(index: int, indent: int) -> tuple[dict[str, Any], int]:
        result: dict[str, Any] = {}
        while index < len(lines) and lines[index][0] == indent:
            _, line = lines[index]
            key, sep, value = line.partition(":")
            key = key.strip()
            if not sep or not re.fullmatch(r"[\w.-]+", key) or key in result:
                raise ValueError("Invalid or repeated key")
            index += 1
            if value.strip():
                result[key] = _scalar(value.strip())
            elif (
                index < len(lines)
                and lines[index][0] >= indent
                and lines[index][1].startswith("- ")
            ):
                # YAML also permits a list at the same indentation as its key.
                items = []
                item_indent = lines[index][0]
                while index < len(lines) and lines[index][0] == item_indent:
                    item = lines[index][1]
                    if not item.startswith("- "):
                        break
                    items.append(_scalar(item[2:].strip()))
                    index += 1
                result[key] = items
            elif index < len(lines) and lines[index][0] > indent:
                result[key], index = mapping(index, lines[index][0])
            else:
                result[key] = None
        return result, index

    data, end = mapping(0, 0)
    if end != len(lines):
        raise ValueError("Invalid indentation")
    return data
