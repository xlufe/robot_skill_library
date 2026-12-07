"""Minimal PyYAML stand-in for offline experiment environments.

The skill library declares PyYAML>=6.0. When the host interpreter cannot install
it, the experiment system injects this shim through ``PYTHONPATH`` so the
existing MCP Server can import ``yaml`` unchanged.

``safe_dump`` emits JSON (a YAML subset) so ``SkillMetadata`` round-trips work;
``safe_load`` accepts JSON first and falls back to a tiny top-level
``key: value`` parser for hand-written YAML fixtures. It is only used by the
experiment harness, never by skill algorithms.
"""

import json


def safe_dump(data, **kwargs):
    return json.dumps(data, ensure_ascii=False, default=str)


def _coerce(value):
    if value in ("", "~", "null"):
        return None
    if value in ("true", "True"):
        return True
    if value in ("false", "False"):
        return False
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value.strip("\"'")


def _parse_simple_yaml(text):
    result = {}
    list_key = None
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("- "):
            if list_key is not None:
                result.setdefault(list_key, []).append(_coerce(stripped[2:].strip()))
            continue
        if ":" not in stripped:
            continue
        key, _, value = stripped.partition(":")
        key, value = key.strip(), value.strip()
        if value == "":
            list_key = key
            result[key] = []
        else:
            result[key] = _coerce(value)
            list_key = None
    return result


def safe_load(text):
    if not text or not text.strip():
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return _parse_simple_yaml(text)


def dump(data, stream=None, **kwargs):
    text = safe_dump(data, **kwargs)
    if stream is not None:
        stream.write(text)
        return None
    return text


def load(text, **kwargs):
    return safe_load(text)
