"""MeTTa text form of a SubRep explanation request, carrying exactly what the JSON carries.

It is plain text, written and read without hyperon, so it works wherever SubRep runs.
The shape follows ``certification/metta_bridge.py`` (``(Certificate (field value) ...)``):

    (subrep-explanation-request
      (schema_version "subrep.omegaclaw.explanation.request.v4")
      (objective_order (list "safety" "efficiency"))
      (subrep_decision (selected_skill_id "skill_safety") (abstain False) ...)
      (exclusions (list (record (skill_id "x") (stage "OPERATOR") ...)))
      ...)

A mapping is a field whose contents are fields; a list is ``(list ...)``, and a mapping
inside a list is ``(record ...)``. Scalars are strings in double quotes, integers, floats
(always written with a point or exponent, so 1.0 stays a float), ``True``, ``False`` and
``Nil`` for null. A field name is the JSON key, so a JSON evidence path such as
``subrep_decision.selected_score`` names the same value in both forms. A key that is not
a plain symbol (``"recent history"``, ``"list"``) is written as a quoted string, so every
key the JSON form accepts is accepted here too.
"""

from __future__ import annotations

import math
import re
from typing import Any, Mapping

ROOT_SYMBOL = "subrep-explanation-request"
_LIST = "list"
_RECORD = "record"
_RESERVED = frozenset({_LIST, _RECORD, "True", "False", "Nil"})
_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*")
_TOKEN = re.compile(r'\s*(?:(?P<open>\()|(?P<close>\))|(?P<string>"(?:[^"\\]|\\.)*")|(?P<atom>[^\s()"]+))')
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


def request_to_metta(payload: Mapping[str, Any]) -> str:
    """Render a request payload (``RecommendationRequest.to_dict()``) as MeTTa text."""

    if not isinstance(payload, Mapping):
        raise ValueError("payload must be a mapping")
    lines = [f"({ROOT_SYMBOL}"]
    lines.extend(f"  {_field(key, value)}" for key, value in payload.items())
    return "\n".join(lines) + ")"


def metta_to_payload(text: str) -> dict[str, Any]:
    """Read text written by ``request_to_metta`` back into the same payload."""

    tokens = _tokens(text)
    tree, position = _parse(tokens, 0)
    if position != len(tokens):
        raise ValueError("unexpected text after the request expression")
    if not isinstance(tree, list) or not tree or tree[0] != ("atom", ROOT_SYMBOL):
        raise ValueError(f"MeTTa request must start with ({ROOT_SYMBOL} ...)")
    return _fields(tree[1:])


def _field(key: Any, value: Any) -> str:
    if not isinstance(key, str):
        raise ValueError(f"key {key!r} cannot be a MeTTa field name: field names must be strings")
    name = key if _KEY.fullmatch(key) and key not in _RESERVED else _value(key)
    if isinstance(value, Mapping):
        return "(" + " ".join([name, *(_field(k, v) for k, v in value.items())]) + ")"
    return f"({name} {_value(value)})"


def _value(value: Any) -> str:
    if value is None:
        return "Nil"
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"MeTTa export needs finite numbers, got {value!r}")
        return repr(value)
    if isinstance(value, str):
        escaped = value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
        return f'"{escaped}"'
    if isinstance(value, (list, tuple)):
        return "(" + " ".join([_LIST, *(_item(item) for item in value)]) + ")"
    raise ValueError(f"cannot export a {type(value).__name__} value to MeTTa")


def _item(value: Any) -> str:
    if isinstance(value, Mapping):
        return "(" + " ".join([_RECORD, *(_field(k, v) for k, v in value.items())]) + ")"
    return _value(value)


def _tokens(text: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    position = 0
    text = text.rstrip()
    while position < len(text):
        match = _TOKEN.match(text, position)
        if match is None:
            raise ValueError(f"cannot read MeTTa text at position {position}")
        kind = match.lastgroup
        tokens.append((kind, match.group(kind)))
        position = match.end()
    return tokens


def _parse(tokens: list[tuple[str, str]], position: int) -> tuple[Any, int]:
    if position >= len(tokens):
        raise ValueError("MeTTa text ends inside an expression")
    kind, text = tokens[position]
    if kind == "close":
        raise ValueError("unexpected ')'")
    if kind != "open":
        return (kind, text), position + 1
    items: list[Any] = []
    position += 1
    while position < len(tokens) and tokens[position][0] != "close":
        item, position = _parse(tokens, position)
        items.append(item)
    if position >= len(tokens):
        raise ValueError("MeTTa text is missing a ')'")
    return items, position + 1


def _fields(items: list[Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for item in items:
        if not _is_field(item):
            raise ValueError("expected a (name value) field")
        kind, text = item[0]
        key = _unquote(text) if kind == "string" else text
        if key in result:
            raise ValueError(f"field {key!r} appears twice")
        result[key] = _field_value(item[1:])
    return result


def _field_value(rest: list[Any]) -> Any:
    if len(rest) == 1 and not _is_field(rest[0]):
        return _read_value(rest[0])
    return _fields(rest)


def _is_field(node: Any) -> bool:
    if not isinstance(node, list) or not node or not isinstance(node[0], tuple):
        return False
    kind, text = node[0]
    return kind == "string" or (kind == "atom" and text not in _RESERVED)


def _read_value(node: Any) -> Any:
    if isinstance(node, list):
        head = node[0][1] if node and node[0][0] == "atom" else None
        if head == _LIST:
            return [_read_item(item) for item in node[1:]]
        raise ValueError("expected a value, a (list ...) or a field")
    kind, text = node
    if kind == "string":
        return _unquote(text)
    if text == "Nil":
        return None
    if text in {"True", "False"}:
        return text == "True"
    try:
        return float(text) if any(mark in text for mark in ".eE") else int(text)
    except ValueError as exc:
        raise ValueError(f"unexpected symbol {text!r} where a value belongs") from exc


def _unquote(text: str) -> str:
    return re.sub(r"\\(.)", lambda match: _ESCAPES.get(match.group(1), match.group(1)), text[1:-1])


def _read_item(node: Any) -> Any:
    if isinstance(node, list) and node and node[0] == ("atom", _RECORD):
        return _fields(node[1:])
    return _read_value(node)
