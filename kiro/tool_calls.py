# -*- coding: utf-8 -*-

# Kiro Gateway
# https://github.com/jwadow/kiro-gateway
# Copyright (C) 2025 Jwadow
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.

"""
Tool names Kiro accepts, and tool calls a model wrote into its text.

Both follow @mi/magpie-kiro 0.2.0 (toolName, InvokeSniffer).
"""

import hashlib
import json
import re
import uuid
from typing import Any, Dict, List, Optional, Tuple


# Kiro answers a tool named past 64 characters, or with other characters,
# "Invalid tool use format." (kirodotdev/Kiro#7684).
_KIRO_TOOL_NAME = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_HASH_LENGTH = 12


def kiro_tool_name(name: str) -> str:
    """
    The name a tool is sent to Kiro under.

    A name Kiro takes is kept. Another becomes its head plus a hash of the whole
    name, the same every time, so the conversation's later turns name it the same way.
    """
    name = name or ""
    if _KIRO_TOOL_NAME.match(name):
        return name
    digest = hashlib.sha256(name.encode("utf-8")).hexdigest()[:_HASH_LENGTH]
    head = re.sub(r"[^a-zA-Z0-9_-]", "_", name)[: 64 - 1 - _HASH_LENGTH]
    return f"{head}_{digest}"


OfferedTools = Dict[str, Tuple[str, Optional[Dict[str, Any]]]]


def offered_tools(request_tools: Optional[list]) -> OfferedTools:
    """Kiro's name → (client's name, input schema) for each tool the request offered."""
    offered: OfferedTools = {}
    for tool in request_tools or []:
        if not isinstance(tool, dict):
            continue
        function = tool.get("function") if isinstance(tool.get("function"), dict) else {}
        name = function.get("name") or tool.get("name")
        if not name:
            continue
        schema = function.get("parameters") or tool.get("input_schema") or tool.get("parameters")
        offered[kiro_tool_name(name)] = (name, schema if isinstance(schema, dict) else None)
    return offered


def restore_tool_names(calls: List[Dict[str, Any]], offered: OfferedTools) -> List[Dict[str, Any]]:
    """Puts back the client's name on calls (OpenAI tool_call format) Kiro made under its own."""
    for call in calls:
        function = call.get("function")
        if isinstance(function, dict) and function.get("name") in offered:
            function["name"] = offered[function["name"]][0]
    return calls


# ---- tool calls a model wrote into its text ------------------------------------------
#
# Claude models on Kiro sometimes write a call as text in long contexts instead of
# making it:  <invoke name="bash"><parameter name="command">ls</parameter></invoke>
# (with or without a namespace prefix, sometimes inside <function_calls>, sometimes
# after a stray word like "call" or "court"). Left as text the turn ends with
# nothing done. A block is taken back only when it opens a line, is outside a code
# fence, and names a tool the request offered; anything else stays text.

_OPEN_TAG = re.compile(r"<(?:\w+:)?invoke\b")
_CLOSE_INVOKE = re.compile(r"</(?:\w+:)?invoke>")
_PARAMETER = re.compile(r"<(?:\w+:)?parameter\s+name=\"([^\"]*)\"\s*>")
_CLOSE_PARAMETER = re.compile(r"</(?:\w+:)?parameter>")
_NAME_ATTR = re.compile(r"name=\"([^\"]*)\"")
_WRAPPER_LINE = re.compile(r"^</?(?:\w+:)?function_calls>$")
_CLOSING_WRAPPER = re.compile(r"^\s*</(?:\w+:)?function_calls>")
_STRAY_LINES = frozenset({"call", "count", "card", "court"})
_QUOTE_BEFORE = set("`\"'\\#!@$%^&*()-_=+[]{};:<>,.?/")


def _last_close(text: str, pattern: "re.Pattern[str]", start: int, end: int) -> Optional[Tuple[int, int]]:
    found = None
    for match in pattern.finditer(text, start, end):
        found = (match.start(), match.end())
    return found


def _block_end(text: str, start: int) -> int:
    """End of the invoke block at start: its last </invoke> before the next block opens, -1 if open."""
    gt = text.find(">", start)
    if gt < 0:
        return -1
    next_open = _OPEN_TAG.search(text, gt + 1)
    limit = next_open.start() if next_open else len(text)
    close = _last_close(text, _CLOSE_INVOKE, start, limit)
    return close[1] if close else -1


def _parse_invoke(block: str) -> Optional[Tuple[str, Dict[str, str], bool]]:
    """(tool name, string arguments, whether every parameter closed) of an invoke block."""
    gt = block.find(">")
    name_match = _NAME_ATTR.search(block[: gt + 1])
    if not name_match or not name_match.group(1):
        return None
    body = block[gt + 1:]
    tail = _last_close(body, _CLOSE_INVOKE, 0, len(body))
    tail_start = tail[0] if tail else len(body)
    arguments: Dict[str, str] = {}
    whole = True
    after = 0
    params = list(_PARAMETER.finditer(body, 0, tail_start))
    for index, param in enumerate(params):
        if body[after:param.start()].strip():
            whole = False
        limit = params[index + 1].start() if index + 1 < len(params) else tail_start
        close = _last_close(body, _CLOSE_PARAMETER, param.end(), limit)
        if not close:
            whole = False
            break
        arguments[param.group(1)] = body[param.end():close[0]]
        after = close[1]
    if body[after:tail_start].strip():
        whole = False
    return name_match.group(1), arguments, whole


def _typed(arguments: Dict[str, str], schema: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Each argument as the tool's schema types it: the model wrote them all as text."""
    properties = (schema or {}).get("properties") if isinstance(schema, dict) else None
    properties = properties if isinstance(properties, dict) else {}
    typed: Dict[str, Any] = {}
    for key, value in arguments.items():
        typed[key] = value
        kind = (properties.get(key) or {}).get("type") if isinstance(properties.get(key), dict) else None
        if kind not in ("number", "integer", "boolean", "array", "object"):
            continue
        try:
            parsed = json.loads(value.strip())
        except ValueError:
            continue
        ok = {
            "array": isinstance(parsed, list),
            "object": isinstance(parsed, dict),
            "integer": isinstance(parsed, int) and not isinstance(parsed, bool),
            "number": isinstance(parsed, (int, float)) and not isinstance(parsed, bool),
            "boolean": isinstance(parsed, bool),
        }[kind]
        if ok:
            typed[key] = parsed
    return typed


def _strip_lead_in(before: str) -> str:
    """The text before a leaked call, without the lines that only lead into it."""
    while True:
        trimmed = before.rstrip("\r\n")
        start = trimmed.rfind("\n") + 1
        line = trimmed[start:].strip()
        if line not in _STRAY_LINES and not _WRAPPER_LINE.match(line):
            return before
        before = trimmed[:start]
        if not before:
            return ""


def _opens_line(before: str) -> bool:
    stripped = before.rstrip(" \t")
    return not stripped or stripped.endswith(("\n", "\r"))


def _inside_fence(text: str) -> bool:
    return sum(1 for line in text.split("\n") if line.lstrip().startswith("```")) % 2 == 1


def take_back_invoke_calls(text: str, offered: OfferedTools) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Splits a reply's text into the text to show and the calls it leaked.

    Args:
        text: The reply's full text
        offered: The tools the request offered (offered_tools)

    Returns:
        (text with each taken-back block removed, calls in OpenAI tool_call format,
        named as Kiro knows the tools; restore_tool_names gives the client's names)
    """
    if not offered or "invoke" not in text:
        return text, []
    kept: List[str] = []
    calls: List[Dict[str, Any]] = []
    rest = text
    while True:
        match = _OPEN_TAG.search(rest)
        if not match:
            kept.append(rest)
            break
        start = match.start()
        if start > 0 and rest[start - 1] in _QUOTE_BEFORE:
            kept.append(rest[: match.end()])
            rest = rest[match.end():]
            continue
        before = _strip_lead_in(rest[:start])
        end = _block_end(rest, start)
        if end < 0:
            kept.append(rest)
            break
        leaked = _opens_line(before) and not _inside_fence("".join(kept) + before)
        parsed = _parse_invoke(rest[start:end]) if leaked else None
        name = ""
        if parsed and parsed[2]:
            name = parsed[0] if parsed[0] in offered else kiro_tool_name(parsed[0])
            name = name if name in offered else ""
        if not name:
            kept.append(rest[:end])
            rest = rest[end:]
            continue
        kept.append(before)
        calls.append({
            "id": f"toolu_{uuid.uuid4().hex[:24]}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(_typed(parsed[1], offered[name][1]))},
        })
        rest = _CLOSING_WRAPPER.sub("", rest[end:], count=1)
    return "".join(kept), calls


_MAX_HOLD = 256 * 1024


class InvokeSniffer:
    """
    take_back_invoke_calls for a streamed reply.

    Feed text as it arrives and get back the text safe to forward now. The reply
    is kept whole and re-read on each piece, so a block that arrives in many pieces
    is taken back exactly as it would be from the full text; only the end that may
    still become (or lead into) a leaked block is held back.
    """

    def __init__(self, offered: OfferedTools):
        self._offered = offered
        self._text = ""
        self._sent = 0
        self.calls: List[Dict[str, Any]] = []

    def feed(self, text: str) -> str:
        if not self._offered:
            return text
        self._text += text
        return self._forward(final=False)

    def finish(self) -> str:
        if not self._offered:
            return ""
        return self._forward(final=True)

    def _forward(self, final: bool) -> str:
        visible, calls = take_back_invoke_calls(self._text, self._offered)
        if final:
            stable = len(visible)
            self.calls = calls
        else:
            stable = _held_from(visible)
            if calls and not visible[stable:].strip():
                # Hold the blank tail after a taken-back call: its closing
                # </function_calls>, removed from the full text, may be on its way
                stable = len(visible.rstrip())
        stable = max(stable, self._sent)
        out = visible[self._sent:stable]
        self._sent = stable
        return out


def _held_from(text: str) -> int:
    """Where the end of text that may still become (or lead into) a leaked block starts."""
    for match in _OPEN_TAG.finditer(text):
        before = _strip_lead_in(text[: match.start()])
        if not _opens_line(before) or _inside_fence(before) or len(text) - match.start() > _MAX_HOLD:
            continue
        end = _block_end(text, match.start())
        # Unclosed, or closed early at a literal </invoke> inside an argument
        if end < 0 or not (_parse_invoke(text[match.start():end]) or ("", {}, False))[2]:
            return len(before)
    held = end = len(text)
    whole = False
    while end > 0:
        line_end = end - 1 if whole else end
        start = text.rfind("\n", 0, line_end) + 1
        line = text[start:line_end].strip()
        if not whole:
            if not (any(word.startswith(line) for word in _STRAY_LINES)
                    or _WRAPPER_LINE.match(line)
                    or (line.startswith("<") and ">" not in line)):
                break
            held = start
        elif line:
            if line not in _STRAY_LINES and not _WRAPPER_LINE.match(line):
                break
            held = start
        end = start
        whole = True
    return held
