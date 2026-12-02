"""Shared E2E fixtures, isolation guards, deterministic TWSE generators, and boundary mocks.

Collection-safe: NEVER import `core`, `plugins`, `web`, `bot`, `mcp_server`,
`fastapi`, `discord`, `google.genai`, or `mcp` at module top level.
"""

from __future__ import annotations

import importlib
import ipaddress
import json
import math
import os
import re
import shlex
import shutil
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import types
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
MCP_CONFIG_PATH = Path(
    os.getenv("MCP_CONFIG_PATH")
    or (Path.home() / ".gemini" / "config" / "mcp_config.json")
)
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
LIVE_PI_HOST = os.getenv("LIVE_PI_HOST", "").strip()
BLOCKED_EXTERNAL_DOMAINS = (
    *([LIVE_PI_HOST] if LIVE_PI_HOST else []),
    "www.twse.com.tw",
    "mis.twse.com.tw",
    "twse.com.tw",
    "discord.com",
    "discordapp.com",
    "generativelanguage.googleapis.com",
)


def _is_loopback_host(host: str) -> bool:
    cleaned = host.strip().lower().strip("[]")
    if not cleaned:
        return False
    if cleaned in LOOPBACK_HOSTS:
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


_SSH_TOOLS = frozenset({"ssh", "scp", "rsync", "sftp"})
_SHELL_BINS = frozenset({"sh", "bash", "zsh", "dash", "ash", "ksh", "csh", "tcsh", "fish"})
_SHELL_SHORT_FLAGS = frozenset("abCefhiklmnprstuvxBCHPDcOo")
_SHELL_SEPARATORS = frozenset({";", "&&", "||", "|", "&", "\n"})
_IPV4_RE = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")
_BRACKET_IPV6_RE = re.compile(r"\[([0-9a-fA-F:]+)\]")
_USER_AT_HOST_RE = re.compile(r"[^\s,;\"'/=]+@(\[[^\]]+\]|[^\s,;:\"'/]+)")
_SSH_VALUE_FLAGS = frozenset("BbcDEeFIiJLlmOoQpRSwW")
_SCP_VALUE_FLAGS = frozenset("cDFiJloPSX")
_SFTP_VALUE_FLAGS = frozenset("BbcDFiJloPRS")
_RSYNC_VALUE_FLAGS = frozenset("e")
_TYPED_ADDR_PROTOS = frozenset(
    {
        "TCP",
        "TCP4",
        "TCP6",
        "UDP",
        "UDP4",
        "UDP6",
        "SSL",
        "OPENSSL",
        "SCTP",
        "SCTP4",
        "SCTP6",
    }
)


def _extract_host_from_target(
    tok: str,
    *,
    copy_tool: bool = False,
    require_remote: bool = False,
    allow_typed_proto: bool = False,
) -> str | None:
    s = tok.strip()
    if not s:
        return "" if require_remote else None
    if "://" in s:
        parsed = urlparse(s)
        return parsed.hostname or ""
    if s.startswith(("/", ".", "~")):
        return "" if require_remote else None

    has_at = False
    rest = s
    if "@" in s:
        user_part, candidate = s.split("@", 1)
        if "/" in user_part:
            return "" if require_remote else None
        has_at = True
        rest = candidate

    if rest.startswith("["):
        m = re.match(r"^\[([^\]]+)\](?::(.*))?$", rest)
        if m:
            return m.group(1)
        return rest

    try:
        ipaddress.ip_address(rest)
        return rest
    except ValueError:
        pass

    if copy_tool and not has_at and not require_remote:
        colon_idx = rest.find(":")
        slash_idx = rest.find("/")
        if colon_idx != -1 and (slash_idx == -1 or colon_idx < slash_idx):
            return rest[:colon_idx]
        return None

    if allow_typed_proto and ":" in rest:
        proto_parts = _split_colon_respecting_brackets(rest)
        if len(proto_parts) >= 3 and proto_parts[0].upper() in _TYPED_ADDR_PROTOS:
            host_spec = proto_parts[1].split(",", 1)[0].strip()
            return _extract_host_from_target(
                host_spec,
                copy_tool=copy_tool,
                require_remote=require_remote,
                allow_typed_proto=False,
            )

    if ":" in rest:
        return rest.split(":", 1)[0]
    return rest


def _split_colon_respecting_brackets(spec: str) -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    in_brackets = False
    for ch in spec:
        if ch == "[":
            in_brackets = True
        elif ch == "]":
            in_brackets = False
        elif ch == ":" and not in_brackets:
            parts.append("".join(cur))
            cur = []
            continue
        cur.append(ch)
    parts.append("".join(cur))
    return parts


_ANSI_C_SIMPLE_ESCAPES = {
    "a": "\a",
    "b": "\b",
    "e": "\x1b",
    "E": "\x1b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
    "v": "\v",
    "\\": "\\",
    "'": "'",
    '"': '"',
    "?": "?",
}
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")
_OCTAL_DIGITS = frozenset("01234567")


def _decode_ansi_c_escape(script: str, backslash_idx: int) -> tuple[str, int]:
    """Decode one ANSI-C backslash escape starting at `backslash_idx` inside $'...'."""
    n = len(script)
    esc = script[backslash_idx + 1]
    if esc in _ANSI_C_SIMPLE_ESCAPES:
        return _ANSI_C_SIMPLE_ESCAPES[esc], backslash_idx + 2
    if esc == "x":
        j = backslash_idx + 2
        while j < n and j < backslash_idx + 4 and script[j] in _HEX_DIGITS:
            j += 1
        if j > backslash_idx + 2:
            return chr(int(script[backslash_idx + 2 : j], 16)), j
        return "\\x", backslash_idx + 2
    if esc in ("u", "U"):
        max_len = 4 if esc == "u" else 8
        j = backslash_idx + 2
        while j < n and j < backslash_idx + 2 + max_len and script[j] in _HEX_DIGITS:
            j += 1
        if j > backslash_idx + 2:
            digits = script[backslash_idx + 2 : j]
            val = int(digits, 16)
            if 0 <= val <= 0x10FFFF:
                return chr(val), j
            return f"\\{esc}{digits}", j
        return f"\\{esc}", backslash_idx + 2
    if esc in _OCTAL_DIGITS:
        j = backslash_idx + 1
        while j < n and j < backslash_idx + 4 and script[j] in _OCTAL_DIGITS:
            j += 1
        return chr(int(script[backslash_idx + 1 : j], 8) & 0xFF), j
    if esc == "c":
        if backslash_idx + 2 < n:
            ctrl_ch = script[backslash_idx + 2]
            if ctrl_ch == "?":
                return "\x7f", backslash_idx + 3
            upper = ctrl_ch.upper()
            if 0x40 <= ord(upper) <= 0x5F:
                return chr(ord(upper) ^ 0x40), backslash_idx + 3
            return chr(ord(ctrl_ch) & 0x1F), backslash_idx + 3
        return "\\c", backslash_idx + 2
    return f"\\{esc}", backslash_idx + 2


def _scan_ansi_c_quote_end(text: str, start: int) -> int:
    """Return index right after closing quote of $'...' starting at `$`."""
    n = len(text)
    k = start + 2
    while k < n:
        if text[k] == "\\":
            k += 2
            continue
        if text[k] == "'":
            return k + 1
        k += 1
    return n


def _scan_backtick_end(text: str, start: int, in_double: bool) -> tuple[str, int, bool]:
    """Scan a backtick command substitution starting at `start` (the opening `` ` ``)."""
    n = len(text)
    j = start + 1
    buf: list[str] = []
    while j < n:
        if text[j] == "\\" and j + 1 < n:
            nxt = text[j + 1]
            if nxt in ("$", "`", "\\") or (in_double and nxt == '"'):
                buf.append(nxt)
            elif nxt != "\n":
                buf.append("\\")
                buf.append(nxt)
            j += 2
            continue
        if text[j] == "`":
            return "".join(buf), j + 1, True
        buf.append(text[j])
        j += 1
    return "".join(buf), n, False


def _scan_posix_char_class_end(text: str, start: int) -> int | None:
    """Scan a POSIX bracket expression `[...]` starting at `start`; return index after `]` or None."""
    n = len(text)
    p = start + 1
    if p < n and text[p] in ("!", "^"):
        p += 1
    if p < n and text[p] == "]":
        p += 1
    while p < n:
        ch = text[p]
        if ch == "\\" and p + 1 < n:
            p += 2
            continue
        if ch == "[" and p + 1 < n and text[p + 1] in (":", ".", "="):
            marker = text[p + 1]
            close = text.find(f"{marker}]", p + 2)
            if close != -1:
                p = close + 2
                continue
        if ch == "]":
            return p + 1
        p += 1
    return None


def _scan_balanced_subshell(text: str, open_end: int) -> tuple[str, int] | None:
    """Scan balanced `$(...)`, `<(...)`, or `>(...)` starting right after the 2-char opener."""
    n = len(text)
    j = open_end
    buf: list[str] = []
    paren_double_stack: list[bool] = [False]
    # Each entry: [state, paren_depth] where state in EXPECT_WORD, EXPECT_IN, IN_PATTERN, IN_BODY
    case_stack: list[list[Any]] = []
    at_cmd_pos = True
    expect_pattern_start = False

    def _finish_word_for_case() -> None:
        if (
            case_stack
            and case_stack[-1][1] == len(paren_double_stack)
            and case_stack[-1][0] == "EXPECT_WORD"
        ):
            case_stack[-1][0] = "EXPECT_IN"

    while j < n and paren_double_stack:
        sub_dq = paren_double_stack[-1]
        if sub_dq:
            if text[j] == "\\" and j + 1 < n:
                buf.append(text[j : j + 2])
                j += 2
                continue
            if text[j] == '"':
                buf.append('"')
                paren_double_stack[-1] = False
                j += 1
                _finish_word_for_case()
                continue
            if text[j : j + 2] == "$(":
                paren_double_stack.append(False)
                buf.append("$(")
                at_cmd_pos = True
                expect_pattern_start = False
                j += 2
                continue
            if text[j] == "`":
                _, end_pos, closed = _scan_backtick_end(text, j, in_double=True)
                buf.append(text[j:end_pos])
                j = end_pos
                if not closed:
                    break
                continue
            buf.append(text[j])
            j += 1
            continue

        ch = text[j]
        if ch in (" ", "\t", "\r"):
            buf.append(ch)
            j += 1
            continue
        if ch == "\n":
            buf.append(ch)
            at_cmd_pos = True
            j += 1
            continue
        if ch == "#" and (j == open_end or text[j - 1] in (" ", "\t", "\r", "\n", ";", "&", "|", "(", "{")):
            nl = text.find("\n", j)
            end_pos = n if nl == -1 else nl
            buf.append(text[j:end_pos])
            j = end_pos
            continue
        if ch == "\\" and j + 1 < n:
            buf.append(text[j : j + 2])
            j += 2
            at_cmd_pos = False
            expect_pattern_start = False
            _finish_word_for_case()
            continue
        if text[j : j + 2] == "$'":
            end_pos = _scan_ansi_c_quote_end(text, j)
            buf.append(text[j:end_pos])
            j = end_pos
            at_cmd_pos = False
            expect_pattern_start = False
            _finish_word_for_case()
            continue
        if ch == "'":
            end = text.find("'", j + 1)
            end_pos = n if end == -1 else end + 1
            buf.append(text[j:end_pos])
            j = end_pos
            at_cmd_pos = False
            expect_pattern_start = False
            _finish_word_for_case()
            continue
        if text[j : j + 2] == '$"':
            buf.append('$"')
            paren_double_stack[-1] = True
            j += 2
            at_cmd_pos = False
            expect_pattern_start = False
            continue
        if ch == '"':
            buf.append('"')
            paren_double_stack[-1] = True
            j += 1
            at_cmd_pos = False
            expect_pattern_start = False
            continue
        if ch == "`":
            _, end_pos, closed = _scan_backtick_end(text, j, in_double=False)
            buf.append(text[j:end_pos])
            j = end_pos
            at_cmd_pos = False
            expect_pattern_start = False
            _finish_word_for_case()
            if not closed:
                break
            continue
        if text[j : j + 2] in ("$(", "<(", ">("):
            buf.append(text[j : j + 2])
            paren_double_stack.append(False)
            at_cmd_pos = True
            expect_pattern_start = False
            j += 2
            continue
        if (
            ch == "["
            and case_stack
            and case_stack[-1][1] == len(paren_double_stack)
            and case_stack[-1][0] == "IN_PATTERN"
        ):
            cc_end = _scan_posix_char_class_end(text, j)
            if cc_end is not None:
                buf.append(text[j:cc_end])
                j = cc_end
                at_cmd_pos = False
                expect_pattern_start = False
                continue
        if text[j : j + 3] == ";;&" or text[j : j + 2] in (";;", ";&"):
            op_len = 3 if text[j : j + 3] == ";;&" else 2
            buf.append(text[j : j + op_len])
            j += op_len
            at_cmd_pos = True
            if (
                case_stack
                and case_stack[-1][1] == len(paren_double_stack)
                and case_stack[-1][0] == "IN_BODY"
            ):
                case_stack[-1][0] = "IN_PATTERN"
                expect_pattern_start = True
            continue
        if text[j : j + 2] in ("|&", "||", "&&"):
            op = text[j : j + 2]
            buf.append(op)
            j += 2
            at_cmd_pos = True
            expect_pattern_start = False
            continue
        if ch in (";", "&", "|"):
            buf.append(ch)
            j += 1
            if (
                ch == "|"
                and case_stack
                and case_stack[-1][1] == len(paren_double_stack)
                and case_stack[-1][0] == "IN_PATTERN"
            ):
                expect_pattern_start = True
            else:
                at_cmd_pos = True
                expect_pattern_start = False
            continue
        if ch == "(":
            if (
                case_stack
                and case_stack[-1][1] == len(paren_double_stack)
                and case_stack[-1][0] == "IN_PATTERN"
                and expect_pattern_start
            ):
                buf.append("(")
                expect_pattern_start = False
                j += 1
                continue
            paren_double_stack.append(False)
            buf.append("(")
            at_cmd_pos = True
            expect_pattern_start = False
            j += 1
            continue
        if ch == ")":
            if (
                case_stack
                and case_stack[-1][1] == len(paren_double_stack)
                and case_stack[-1][0] == "IN_PATTERN"
            ):
                case_stack[-1][0] = "IN_BODY"
                at_cmd_pos = True
                expect_pattern_start = False
                buf.append(")")
                j += 1
                continue
            paren_double_stack.pop()
            if not paren_double_stack:
                return "".join(buf), j + 1
            buf.append(")")
            at_cmd_pos = True
            expect_pattern_start = False
            _finish_word_for_case()
            j += 1
            continue
        if ch in ("<", ">"):
            buf.append(ch)
            j += 1
            at_cmd_pos = False
            expect_pattern_start = False
            continue

        word_start = j
        while j < n and text[j] not in (
            " ",
            "\t",
            "\r",
            "\n",
            ";",
            "&",
            "|",
            "(",
            ")",
            "<",
            ">",
            "'",
            '"',
            "`",
            "\\",
            "[",
        ):
            if text[j : j + 2] in ("$(", "$'", '$"'):
                break
            j += 1
        word = text[word_start:j]
        if not word:
            buf.append(text[j])
            j += 1
            at_cmd_pos = False
            expect_pattern_start = False
            continue
        buf.append(word)
        if case_stack and case_stack[-1][1] == len(paren_double_stack):
            state = case_stack[-1][0]
            if state == "EXPECT_WORD":
                case_stack[-1][0] = "EXPECT_IN"
                at_cmd_pos = False
                expect_pattern_start = False
                continue
            if state == "EXPECT_IN" and word == "in":
                case_stack[-1][0] = "IN_PATTERN"
                expect_pattern_start = True
                at_cmd_pos = False
                continue
            if state == "IN_PATTERN" and expect_pattern_start and word == "esac":
                case_stack.pop()
                at_cmd_pos = False
                expect_pattern_start = False
                continue
        if word == "case" and at_cmd_pos:
            case_stack.append(["EXPECT_WORD", len(paren_double_stack)])
            at_cmd_pos = False
            expect_pattern_start = False
        elif (
            word == "esac"
            and at_cmd_pos
            and case_stack
            and case_stack[-1][1] == len(paren_double_stack)
            and case_stack[-1][0] == "IN_BODY"
        ):
            case_stack.pop()
            at_cmd_pos = False
            expect_pattern_start = False
        elif (
            word
            in (
                "then",
                "do",
                "else",
                "elif",
                "if",
                "while",
                "until",
                "!",
                "{",
                "time",
                "coproc",
                "nocorrect",
                "noglob",
            )
            and at_cmd_pos
        ):
            at_cmd_pos = True
            expect_pattern_start = False
        else:
            at_cmd_pos = False
            expect_pattern_start = False

    return None


def _extract_subshell_payloads(text: str) -> list[str]:
    payloads: list[str] = []
    n = len(text)
    i = 0
    in_double = False
    while i < n:
        if not in_double:
            if text[i] == "\\":
                i += 2
                continue
            if text[i : i + 2] == "$'":
                i = _scan_ansi_c_quote_end(text, i)
                continue
            if text[i] == "'":
                end = text.find("'", i + 1)
                i = n if end == -1 else end + 1
                continue
            if text[i : i + 2] == '$"':
                in_double = True
                i += 2
                continue
            if text[i] == '"':
                in_double = True
                i += 1
                continue
        else:
            if text[i] == "\\":
                i += 2
                continue
            if text[i] == '"':
                in_double = False
                i += 1
                continue
        if text[i] == "`":
            inner, next_pos, closed = _scan_backtick_end(text, i, in_double=in_double)
            if closed and inner:
                payloads.append(inner)
            i = next_pos
            continue
        if text[i : i + 2] == "$(" or (not in_double and text[i : i + 2] in ("<(", ">(")):
            scanned = _scan_balanced_subshell(text, i + 2)
            if scanned is not None:
                inner, next_pos = scanned
                if inner:
                    payloads.append(inner)
                i = next_pos
            else:
                i += 2
            continue
        i += 1
    return payloads


class _ShellToken:
    __slots__ = ("pieces", "kind", "proc_subs_in", "proc_subs_out", "subshells")

    def __init__(
        self,
        pieces: list[tuple[str, bool, bool]],
        kind: str = "word",
        proc_subs_in: list[str] | None = None,
        proc_subs_out: list[str] | None = None,
        subshells: list[str] | None = None,
    ) -> None:
        self.pieces = pieces
        self.kind = kind
        self.proc_subs_in = proc_subs_in or []
        self.proc_subs_out = proc_subs_out or []
        self.subshells = subshells or []

    def text(self) -> str:
        return "".join(p[0] for p in self.pieces)


class _ShellSegment:
    __slots__ = ("tokens", "pipe_to_next", "heredocs")

    def __init__(
        self,
        tokens: list[_ShellToken],
        pipe_to_next: bool = False,
        heredocs: list[tuple[int, str, bool]] | None = None,
    ) -> None:
        self.tokens = tokens
        self.pipe_to_next = pipe_to_next
        self.heredocs = heredocs if heredocs is not None else []


def _scan_param_brace_end(text: str, start: int) -> int:
    """Scan `${...}` starting at `$`; return index right after closing `}` (or end)."""
    n = len(text)
    depth = 1
    p = start + 2
    in_sq = False
    in_dq = False
    while p < n and depth > 0:
        c = text[p]
        if in_sq:
            if c == "'":
                in_sq = False
            p += 1
            continue
        if in_dq:
            if c == "\\" and p + 1 < n:
                p += 2
                continue
            if c == '"':
                in_dq = False
            p += 1
            continue
        if c == "\\" and p + 1 < n:
            p += 2
            continue
        if c == "'":
            in_sq = True
            p += 1
            continue
        if c == '"':
            in_dq = True
            p += 1
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
        p += 1
    return p


def _parse_shell_segments(script: str) -> list[_ShellSegment]:
    segments: list[_ShellSegment] = []
    current: list[_ShellToken] = []
    cur_heredocs: list[tuple[int, str, bool]] = []
    pending_heredocs: list[tuple[list[tuple[int, str, bool]], int, str, bool, bool]] = []
    pieces: list[tuple[str, bool, bool]] = []
    proc_subs_in: list[str] = []
    proc_subs_out: list[str] = []
    subshells: list[str] = []
    has_token = False
    subshell_depth = 0
    case_stack: list[list[Any]] = []
    at_cmd_pos = True
    expect_pattern_start = False
    n = len(script)
    i = 0

    def _flush_token() -> None:
        nonlocal has_token, proc_subs_in, proc_subs_out, subshells
        nonlocal at_cmd_pos, expect_pattern_start
        if not has_token:
            return
        tok = _ShellToken(
            pieces.copy(),
            kind="word",
            proc_subs_in=proc_subs_in,
            proc_subs_out=proc_subs_out,
            subshells=subshells,
        )
        pieces.clear()
        proc_subs_in = []
        proc_subs_out = []
        subshells = []
        has_token = False

        if current and current[-1].kind == "redir_op":
            redir_txt = current[-1].text()
            j_fd = 0
            while j_fd < len(redir_txt) and redir_txt[j_fd].isdigit():
                j_fd += 1
            op_str = redir_txt[j_fd:]
            if op_str in ("<<", "<<-"):
                fd_num = int(redir_txt[:j_fd]) if j_fd > 0 else 0
                delim = tok.text()
                quoted_delim = any(q for _, q, _ in tok.pieces)
                pending_heredocs.append(
                    (cur_heredocs, fd_num, delim, quoted_delim, op_str == "<<-")
                )
            current.append(tok)
            return

        current.append(tok)

        is_plain_unquoted = (
            not tok.proc_subs_in
            and not tok.proc_subs_out
            and not tok.subshells
            and all(not q for _, q, _ in tok.pieces)
        )
        word = tok.text() if is_plain_unquoted else None
        if case_stack and case_stack[-1][1] == subshell_depth:
            cstate = case_stack[-1][0]
            if cstate == "EXPECT_WORD":
                case_stack[-1][0] = "EXPECT_IN"
                at_cmd_pos = False
                expect_pattern_start = False
                return
            if cstate == "EXPECT_IN" and word == "in":
                case_stack[-1][0] = "IN_PATTERN"
                expect_pattern_start = True
                at_cmd_pos = False
                return
            if cstate == "IN_PATTERN" and expect_pattern_start and word == "esac":
                case_stack.pop()
                at_cmd_pos = False
                expect_pattern_start = False
                return
        if word == "case" and at_cmd_pos:
            case_stack.append(["EXPECT_WORD", subshell_depth])
            at_cmd_pos = False
            expect_pattern_start = False
        elif (
            word == "esac"
            and at_cmd_pos
            and case_stack
            and case_stack[-1][1] == subshell_depth
            and case_stack[-1][0] == "IN_BODY"
        ):
            case_stack.pop()
            at_cmd_pos = False
            expect_pattern_start = False
        elif (
            word
            in (
                "then",
                "do",
                "else",
                "elif",
                "if",
                "while",
                "until",
                "!",
                "{",
                "time",
                "coproc",
                "nocorrect",
                "noglob",
            )
            and at_cmd_pos
        ):
            at_cmd_pos = True
            expect_pattern_start = False
        else:
            at_cmd_pos = False
            expect_pattern_start = False

    def _flush_segment(pipe_to_next: bool = False) -> None:
        nonlocal current, cur_heredocs
        _flush_token()
        if current:
            segments.append(
                _ShellSegment(current, pipe_to_next=pipe_to_next, heredocs=cur_heredocs)
            )
            current = []
            cur_heredocs = []

    def _consume_redir(op: str) -> None:
        nonlocal has_token, proc_subs_in, proc_subs_out, subshells
        fd_prefix = ""
        if (
            has_token
            and pieces
            and all((not q) and txt.isdigit() for txt, q, _ in pieces)
            and not proc_subs_in
            and not proc_subs_out
            and not subshells
        ):
            fd_prefix = "".join(txt for txt, _, _ in pieces)
            pieces.clear()
            proc_subs_in = []
            proc_subs_out = []
            subshells = []
            has_token = False
        else:
            _flush_token()
        current.append(_ShellToken([(f"{fd_prefix}{op}", False, False)], kind="redir_op"))

    while i < n:
        ch = script[i]
        if ch in (" ", "\t", "\r"):
            _flush_token()
            i += 1
            continue
        if ch == "#" and not has_token:
            while i < n and script[i] != "\n":
                i += 1
            continue
        if script[i : i + 2] == "|&":
            _flush_segment(pipe_to_next=True)
            at_cmd_pos = True
            expect_pattern_start = False
            i += 2
            continue
        if script[i : i + 2] in ("||", "&&"):
            _flush_segment(pipe_to_next=False)
            at_cmd_pos = True
            expect_pattern_start = False
            i += 2
            continue
        if script[i : i + 3] == ";;&" or script[i : i + 2] in (";;", ";&"):
            op_len = 3 if script[i : i + 3] == ";;&" else 2
            _flush_segment(pipe_to_next=False)
            at_cmd_pos = True
            if (
                case_stack
                and case_stack[-1][1] == subshell_depth
                and case_stack[-1][0] == "IN_BODY"
            ):
                case_stack[-1][0] = "IN_PATTERN"
                expect_pattern_start = True
            else:
                expect_pattern_start = False
            i += op_len
            continue
        if ch == "\n":
            _flush_segment(pipe_to_next=False)
            at_cmd_pos = True
            expect_pattern_start = False
            i += 1
            if pending_heredocs:
                for target_list, fd_num, delim, quoted_delim, strip_tabs in pending_heredocs:
                    body_lines: list[str] = []
                    while i <= n:
                        nl = script.find("\n", i)
                        if nl == -1:
                            raw_line = script[i:]
                            next_i = n
                        else:
                            raw_line = script[i:nl]
                            next_i = nl + 1
                        cmp_line = raw_line.lstrip("\t") if strip_tabs else raw_line
                        if cmp_line == delim:
                            i = next_i
                            break
                        body_lines.append(cmp_line)
                        i = next_i
                        if nl == -1:
                            break
                    target_list.append((fd_num, "\n".join(body_lines), not quoted_delim))
                pending_heredocs.clear()
            continue
        if ch in (";", "|", "&"):
            # Note: `&>` and `&>>` must be checked BEFORE single `&`.
            if ch == "&" and script[i : i + 3] == "&>>":
                _flush_token()
                current.append(_ShellToken([("&>>", False, False)], kind="redir_op"))
                i += 3
                continue
            if ch == "&" and script[i : i + 2] == "&>":
                _flush_token()
                current.append(_ShellToken([("&>", False, False)], kind="redir_op"))
                i += 2
                continue
            if (
                ch == "|"
                and case_stack
                and case_stack[-1][1] == subshell_depth
                and case_stack[-1][0] == "IN_PATTERN"
            ):
                _flush_token()
                expect_pattern_start = True
                i += 1
                continue
            _flush_segment(pipe_to_next=(ch == "|"))
            at_cmd_pos = True
            expect_pattern_start = False
            i += 1
            continue
        if (
            ch == "["
            and case_stack
            and case_stack[-1][1] == subshell_depth
            and case_stack[-1][0] == "IN_PATTERN"
        ):
            cc_end = _scan_posix_char_class_end(script, i)
            if cc_end is not None:
                has_token = True
                pieces.append((script[i:cc_end], False, True))
                i = cc_end
                continue
        if script[i : i + 2] in ("<(", ">("):
            scanned = _scan_balanced_subshell(script, i + 2)
            if scanned is not None:
                inner, next_pos = scanned
                has_token = True
                pieces.append((script[i:next_pos], False, False))
                if inner:
                    if script[i] == "<":
                        proc_subs_in.append(inner)
                    else:
                        proc_subs_out.append(inner)
                i = next_pos
                continue
            _flush_token()
            i += 1
            continue
        if script[i : i + 2] == "$(":
            scanned = _scan_balanced_subshell(script, i + 2)
            if scanned is not None:
                inner, next_pos = scanned
                has_token = True
                pieces.append((script[i:next_pos], False, False))
                if inner:
                    subshells.append(inner)
                i = next_pos
                continue
        if script[i : i + 2] == "${":
            end_pos = _scan_param_brace_end(script, i)
            has_token = True
            tok_slice = script[i:end_pos]
            pieces.append((tok_slice, False, True))
            subshells.extend(_extract_subshell_payloads(tok_slice))
            i = end_pos
            continue
        if ch == "`":
            inner, next_pos, closed = _scan_backtick_end(script, i, in_double=False)
            has_token = True
            pieces.append((script[i:next_pos], False, False))
            if closed and inner:
                subshells.append(inner)
            i = next_pos
            continue
        if script[i : i + 3] in ("<<<", "<<-"):
            op = script[i : i + 3]
            _consume_redir(op)
            i += 3
            continue
        if script[i : i + 2] in ("<<", "<&", "<>", ">>", ">&", ">|"):
            op = script[i : i + 2]
            _consume_redir(op)
            i += 2
            continue
        if ch in ("<", ">"):
            _consume_redir(ch)
            i += 1
            continue
        if ch == "(" and not has_token:
            if (
                case_stack
                and case_stack[-1][1] == subshell_depth
                and case_stack[-1][0] == "IN_PATTERN"
                and expect_pattern_start
            ):
                expect_pattern_start = False
                i += 1
                continue
            _flush_segment(pipe_to_next=False)
            subshell_depth += 1
            current.append(_ShellToken([("(", False, False)], kind="group_open"))
            at_cmd_pos = True
            expect_pattern_start = False
            i += 1
            continue
        if ch == ")":
            _flush_token()
            if (
                case_stack
                and case_stack[-1][1] == subshell_depth
                and case_stack[-1][0] == "IN_PATTERN"
            ):
                case_stack[-1][0] = "IN_BODY"
                _flush_segment(pipe_to_next=False)
                at_cmd_pos = True
                expect_pattern_start = False
                i += 1
                continue
            _flush_segment(pipe_to_next=False)
            if subshell_depth > 0:
                subshell_depth -= 1
                current.append(_ShellToken([(")", False, False)], kind="group_close"))
            at_cmd_pos = True
            expect_pattern_start = False
            i += 1
            continue
        if script[i : i + 2] == "$'":
            has_token = True
            i += 2
            truncated = False
            closed = False
            ansi_buf: list[str] = []
            while i < n:
                c = script[i]
                if c == "'":
                    i += 1
                    closed = True
                    break
                if c == "\\":
                    if i + 1 >= n:
                        raise ValueError("No closing quotation")
                    decoded, i = _decode_ansi_c_escape(script, i)
                    if not truncated:
                        if "\x00" in decoded:
                            before_nul = decoded.split("\x00", 1)[0]
                            if before_nul:
                                ansi_buf.append(before_nul)
                            truncated = True
                        else:
                            ansi_buf.append(decoded)
                    continue
                if not truncated:
                    if c == "\x00":
                        truncated = True
                    else:
                        ansi_buf.append(c)
                i += 1
            if not closed:
                raise ValueError("No closing quotation")
            pieces.append(("".join(ansi_buf), True, False))
            continue
        if script[i : i + 2] == '$"':
            i += 1
            continue
        if ch == "'":
            has_token = True
            end = script.find("'", i + 1)
            if end == -1:
                raise ValueError("No closing quotation")
            pieces.append((script[i + 1 : end], True, False))
            i = end + 1
            continue
        if ch == '"':
            has_token = True
            i += 1
            closed = False
            dq_buf: list[str] = []
            while i < n:
                c = script[i]
                if c == '"':
                    i += 1
                    closed = True
                    break
                if c == "\\":
                    if i + 1 >= n:
                        raise ValueError("No closing quotation")
                    nxt = script[i + 1]
                    if nxt == "\n":
                        i += 2
                    elif nxt in ('"', "\\", "$", "`"):
                        if dq_buf:
                            pieces.append(("".join(dq_buf), True, True))
                            dq_buf.clear()
                        pieces.append((nxt, True, False))
                        i += 2
                    else:
                        dq_buf.append("\\")
                        dq_buf.append(nxt)
                        i += 2
                    continue
                if script[i : i + 2] == "$(":
                    scanned = _scan_balanced_subshell(script, i + 2)
                    if scanned is not None:
                        inner, next_pos = scanned
                        dq_buf.append(script[i:next_pos])
                        if inner:
                            subshells.append(inner)
                        i = next_pos
                        continue
                if script[i : i + 2] == "${":
                    end_pos = _scan_param_brace_end(script, i)
                    tok_slice = script[i:end_pos]
                    dq_buf.append(tok_slice)
                    subshells.extend(_extract_subshell_payloads(tok_slice))
                    i = end_pos
                    continue
                if c == "`":
                    inner, next_pos, bt_closed = _scan_backtick_end(script, i, in_double=True)
                    dq_buf.append(script[i:next_pos])
                    if bt_closed and inner:
                        subshells.append(inner)
                    i = next_pos
                    continue
                dq_buf.append(c)
                i += 1
            if not closed:
                raise ValueError("No closing quotation")
            if dq_buf or not pieces:
                pieces.append(("".join(dq_buf), True, True))
            continue
        if ch == "\\":
            if i + 1 < n:
                nxt = script[i + 1]
                if nxt == "\n":
                    i += 2
                else:
                    has_token = True
                    pieces.append((nxt, True, False))
                    i += 2
            else:
                i += 1
            continue
        has_token = True
        if pieces and not pieces[-1][1] and pieces[-1][2]:
            pieces[-1] = (pieces[-1][0] + ch, False, True)
        else:
            pieces.append((ch, False, True))
        i += 1

    _flush_segment(pipe_to_next=False)
    return segments


def _split_shell_segments(script: str) -> list[list[str]]:
    return [[tok.text() for tok in seg.tokens] for seg in _parse_shell_segments(script)]


def _check_embedded_hosts_in_text(val: str, raw_text: str) -> None:
    if not val:
        return
    if LIVE_PI_HOST and LIVE_PI_HOST in val:
        raise AssertionError(
            f"SAFETY VIOLATION: Attempted real SSH/SCP/RSYNC to {LIVE_PI_HOST}: {raw_text}"
        )
    for host_match in _USER_AT_HOST_RE.findall(val):
        cleaned = _extract_host_from_target(host_match, require_remote=True) or host_match
        if not _is_loopback_host(cleaned):
            raise AssertionError(
                f"SAFETY VIOLATION: Attempted real SSH/SCP/RSYNC with non-loopback host '{cleaned}': {raw_text}"
            )
    for ip_str in _IPV4_RE.findall(val):
        try:
            ip_obj = ipaddress.ip_address(ip_str)
        except ValueError:
            continue
        if not ip_obj.is_loopback:
            raise AssertionError(
                f"SAFETY VIOLATION: Attempted real SSH/SCP/RSYNC with non-loopback IP '{ip_str}': {raw_text}"
            )
    for ip6_str in _BRACKET_IPV6_RE.findall(val):
        if not _is_loopback_host(ip6_str):
            raise AssertionError(
                f"SAFETY VIOLATION: Attempted real SSH/SCP/RSYNC with non-loopback IPv6 '{ip6_str}': {raw_text}"
            )


def _check_jump_list(val: str, raw_text: str) -> None:
    items = [item.strip() for item in val.split(",") if item.strip()]
    if not items:
        raise AssertionError(
            f"SAFETY VIOLATION: Empty SSH jump host specification: {raw_text}"
        )
    for item in items:
        host = _extract_host_from_target(item, require_remote=True)
        if not host or not _is_loopback_host(host):
            raise AssertionError(
                f"SAFETY VIOLATION: Attempted SSH ProxyJump to non-loopback host '{item}': {raw_text}"
            )


def _check_forward_spec(spec: str, raw_text: str) -> None:
    _check_embedded_hosts_in_text(spec, raw_text)
    for part in _split_colon_respecting_brackets(spec):
        p = part.strip()
        if not p or p == "*" or p.isdigit() or p.startswith("/"):
            continue
        cleaned = p.strip("[]")
        if not _is_loopback_host(cleaned):
            raise AssertionError(
                f"SAFETY VIOLATION: Attempted SSH forwarding to non-loopback host '{cleaned}': {raw_text}"
            )


def _check_ssh_option(opt_val: str, raw_text: str, depth: int) -> None:
    _check_embedded_hosts_in_text(opt_val, raw_text)
    m = re.match(r"^\s*([A-Za-z0-9_]+)\s*(?:=|\s+)\s*(.+?)\s*$", opt_val)
    if not m:
        return
    key = m.group(1).lower()
    val = m.group(2).strip()
    if key == "proxycommand":
        if val.lower() == "none":
            return
        _check_shell_text(val, raw_text=raw_text, depth=depth + 1, in_proxy_command=True)
    elif key == "proxyjump":
        if val.lower() != "none":
            _check_jump_list(val, raw_text)
    elif key == "hostname":
        host = _extract_host_from_target(val, require_remote=True)
        if not host or not _is_loopback_host(host):
            raise AssertionError(
                f"SAFETY VIOLATION: Attempted SSH HostName override to non-loopback host '{val}': {raw_text}"
            )
    elif key in ("localforward", "remoteforward"):
        for part in val.split():
            _check_forward_spec(part, raw_text)
    elif key in ("dynamicforward", "bindaddress"):
        _check_forward_spec(val, raw_text)


def _check_ssh_invocation(
    tool_tokens: list[str],
    raw_text: str,
    depth: int = 0,
    in_proxy_command: bool = False,
    allow_implicit_target: bool = False,
) -> None:
    if LIVE_PI_HOST and LIVE_PI_HOST in raw_text:
        raise AssertionError(
            f"SAFETY VIOLATION: Attempted real SSH/SCP/RSYNC to {LIVE_PI_HOST}: {raw_text}"
        )
    exe = Path(tool_tokens[0]).name.lower()
    if exe == "ssh":
        value_flags = _SSH_VALUE_FLAGS
    elif exe == "scp":
        value_flags = _SCP_VALUE_FLAGS
    elif exe == "sftp":
        value_flags = _SFTP_VALUE_FLAGS
    else:
        value_flags = _RSYNC_VALUE_FLAGS

    positionals: list[str] = []
    i = 1
    while i < len(tool_tokens):
        tok = tool_tokens[i]
        if tok == "--":
            positionals.extend(tool_tokens[i + 1 :])
            break
        if tok.startswith("--"):
            if "=" in tok:
                opt_name, opt_val = tok.split("=", 1)
                if opt_name in ("--rsh", "--rsync-path") and exe == "rsync":
                    _check_shell_text(
                        opt_val,
                        raw_text=raw_text,
                        depth=depth + 1,
                        allow_implicit_target=True,
                    )
                _check_embedded_hosts_in_text(opt_val, raw_text)
                i += 1
            elif tok in ("--rsh", "--address", "--port", "--rsync-path", "--password-file") and i + 1 < len(tool_tokens):
                opt_val = tool_tokens[i + 1]
                if tok in ("--rsh", "--rsync-path") and exe == "rsync":
                    _check_shell_text(
                        opt_val,
                        raw_text=raw_text,
                        depth=depth + 1,
                        allow_implicit_target=True,
                    )
                _check_embedded_hosts_in_text(opt_val, raw_text)
                i += 2
            else:
                i += 1
            continue
        if tok.startswith("-") and len(tok) > 1:
            j = 1
            consumed_value = False
            while j < len(tok):
                ch = tok[j]
                if ch in value_flags:
                    if j + 1 < len(tok):
                        opt_val = tok[j + 1 :]
                        i += 1
                    elif i + 1 < len(tool_tokens):
                        opt_val = tool_tokens[i + 1]
                        i += 2
                    else:
                        opt_val = ""
                        i += 1
                    if ch == "o":
                        _check_ssh_option(opt_val, raw_text, depth)
                    elif ch == "J":
                        _check_jump_list(opt_val, raw_text)
                    elif ch == "W":
                        if not (in_proxy_command and opt_val.startswith("%h")):
                            host = _extract_host_from_target(opt_val, require_remote=True)
                            if not host or not _is_loopback_host(host):
                                raise AssertionError(
                                    f"SAFETY VIOLATION: Attempted SSH stdio tunnel (-W) to non-loopback target '{opt_val}': {raw_text}"
                                )
                    elif ch in ("L", "R", "D") and exe == "ssh":
                        _check_forward_spec(opt_val, raw_text)
                    elif ch == "b" and exe == "ssh":
                        if not opt_val or not _is_loopback_host(opt_val):
                            raise AssertionError(
                                f"SAFETY VIOLATION: Attempted SSH bind (-b) to non-loopback address '{opt_val}': {raw_text}"
                            )
                    elif ch == "e" and exe == "rsync":
                        _check_shell_text(
                            opt_val,
                            raw_text=raw_text,
                            depth=depth + 1,
                            allow_implicit_target=True,
                        )
                        _check_embedded_hosts_in_text(opt_val, raw_text)
                    elif ch == "S" and exe in ("scp", "sftp"):
                        _check_shell_text(
                            opt_val,
                            raw_text=raw_text,
                            depth=depth + 1,
                            allow_implicit_target=True,
                        )
                        _check_embedded_hosts_in_text(opt_val, raw_text)
                    else:
                        _check_embedded_hosts_in_text(opt_val, raw_text)
                    consumed_value = True
                    break
                j += 1
            if not consumed_value:
                i += 1
            continue
        if exe in ("ssh", "sftp"):
            positionals = tool_tokens[i:]
            break
        positionals.append(tok)
        i += 1

    if exe in ("ssh", "sftp"):
        if not positionals:
            if allow_implicit_target:
                return
            raise AssertionError(
                f"SAFETY VIOLATION: Attempted real SSH/SCP/RSYNC to non-loopback host: {raw_text}"
            )
        host = _extract_host_from_target(positionals[0], copy_tool=False, require_remote=True)
        if not host or not _is_loopback_host(host):
            raise AssertionError(
                f"SAFETY VIOLATION: Attempted real SSH/SCP/RSYNC to non-loopback host: {raw_text}"
            )
        if len(positionals) > 1:
            _check_shell_text(" ".join(positionals[1:]), raw_text=raw_text, depth=depth + 1)
        return

    remote_hosts: list[str] = []
    for pos in positionals:
        h = _extract_host_from_target(pos, copy_tool=True, require_remote=False)
        if h is not None:
            remote_hosts.append(h)
    if (exe != "rsync" and not allow_implicit_target and not remote_hosts) or any(
        not _is_loopback_host(h) for h in remote_hosts
    ):
        raise AssertionError(
            f"SAFETY VIOLATION: Attempted real SSH/SCP/RSYNC to non-loopback host: {raw_text}"
        )


def _parse_shell_short_flag(shell_name: str, flag: str) -> tuple[bool, int]:
    """Return (has_c, extra_option_args) for a short shell flag like -c, +c, -co, -eo, -oO."""
    body = flag[1:]
    if shell_name == "zsh":
        has_c = False
        extra_args = 0
        for k, ch in enumerate(body):
            if ch == "c":
                has_c = True
            elif ch == "o":
                if k + 1 == len(body):
                    extra_args += 1
                break
        return has_c, extra_args
    if set(body) <= _SHELL_SHORT_FLAGS:
        has_c = "c" in body
        extra_args = sum(1 for ch in body if ch in ("o", "O"))
        return has_c, extra_args
    return ("c" in body), 0


_VAR_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_VAR_NAME_PREFIX_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_DECL_BUILTINS = frozenset({"export", "local", "readonly", "declare", "typeset"})
_MAX_BRACE_EXPAND = 64


def _split_unquoted_brace_pieces(
    pieces: list[tuple[str, bool, bool]],
) -> list[tuple[str, bool, bool, bool]]:
    """Split pieces so unquoted `{`, `,`, `}` are isolated while `${...}` stays atomic."""
    out: list[tuple[str, bool, bool, bool]] = []
    for text, quoted, expand_vars in pieces:
        if quoted or not expand_vars:
            out.append((text, quoted, expand_vars, True))
            continue
        k = 0
        m = len(text)
        plain: list[str] = []

        def _flush_plain() -> None:
            if plain:
                out.append(("".join(plain), False, True, False))
                plain.clear()

        while k < m:
            if text[k : k + 2] == "${":
                _flush_plain()
                p = _scan_param_brace_end(text, k)
                out.append((text[k:p], False, True, True))
                k = p
                continue
            if text[k] in ("{", ",", "}"):
                _flush_plain()
                out.append((text[k], False, False, False))
                k += 1
                continue
            plain.append(text[k])
            k += 1
        _flush_plain()
    return out


def _combine_brace_sequences(
    acc: list[list[tuple[str, bool, bool]]],
    branch_results: list[list[tuple[str, bool, bool]]],
) -> list[list[tuple[str, bool, bool]]]:
    if not acc:
        return branch_results
    if not branch_results:
        return acc
    if len(acc) * len(branch_results) <= _MAX_BRACE_EXPAND:
        return [[*prefix, *suffix] for prefix in acc for suffix in branch_results]
    total = max(len(acc), len(branch_results))
    return [
        [*acc[idx % len(acc)], *branch_results[idx % len(branch_results)]]
        for idx in range(total)
    ]


def _expand_braces_in_pieces(
    pieces: list[tuple[str, bool, bool]],
) -> list[list[tuple[str, bool, bool]]]:
    """Expand bash-style unquoted `{a,b}` brace lists into candidate piece lists."""
    split = _split_unquoted_brace_pieces(pieces)
    if not any((not q and not atomic and txt == "{") for txt, q, _, atomic in split):
        return [pieces]

    # Each frame is a list of branches; each branch is a list of nodes.
    # Node is either ("lit", (txt, quoted, expand_vars)) or ("brace", branches).
    frames: list[list[list[Any]]] = [[[]]]
    for txt, quoted, expand_vars, atomic in split:
        if not quoted and not atomic and txt == "{":
            frames.append([[]])
        elif not quoted and not atomic and txt == "," and len(frames) > 1:
            frames[-1].append([])
        elif not quoted and not atomic and txt == "}" and len(frames) > 1:
            completed = frames.pop()
            if len(completed) >= 2:
                frames[-1][-1].append(("brace", completed))
            else:
                frames[-1][-1].append(("lit", ("{", False, False)))
                frames[-1][-1].extend(completed[0])
                frames[-1][-1].append(("lit", ("}", False, False)))
        else:
            frames[-1][-1].append(("lit", (txt, quoted, expand_vars)))

    while len(frames) > 1:
        unclosed = frames.pop()
        frames[-1][-1].append(("lit", ("{", False, False)))
        for b_idx, branch in enumerate(unclosed):
            if b_idx > 0:
                frames[-1][-1].append(("lit", (",", False, False)))
            frames[-1][-1].extend(branch)

    def _eval_nodes(nodes: list[Any]) -> list[list[tuple[str, bool, bool]]]:
        acc: list[list[tuple[str, bool, bool]]] = [[]]
        for kind, payload in nodes:
            if kind == "lit":
                for seq in acc:
                    seq.append(payload)
            else:
                branch_results: list[list[tuple[str, bool, bool]]] = []
                for branch in payload:
                    branch_eval = _eval_nodes(branch)
                    if len(branch_results) + len(branch_eval) <= 1024:
                        branch_results.extend(branch_eval)
                    elif branch_eval:
                        branch_results.append(branch_eval[0])
                        if len(branch_eval) > 1:
                            branch_results.append(branch_eval[-1])
                acc = _combine_brace_sequences(acc, branch_results)
        return acc

    return _eval_nodes(frames[0][0]) or [pieces]


def _split_ifs_field_chunks(val: str, ifs_chars: str) -> tuple[list[str], bool, bool]:
    """Split an expanded unquoted variable value according to POSIX `IFS`."""
    if not val:
        return [], False, False
    if not ifs_chars:
        return [val], False, False
    ws_chars = "".join(c for c in ifs_chars if c in " \t\n")
    non_ws_chars = "".join(c for c in ifs_chars if c not in " \t\n")
    starts_with_delim = val[0] in ifs_chars
    ends_with_delim = val[-1] in ifs_chars
    if not non_ws_chars:
        trimmed = val.strip(ws_chars)
        if not trimmed:
            return [], starts_with_delim, ends_with_delim
        fields = [p for p in re.split(f"[{re.escape(ws_chars)}]+", trimmed) if p]
        return fields, starts_with_delim, ends_with_delim

    ws_pat = f"[{re.escape(ws_chars)}]*" if ws_chars else ""
    nws_pat = f"[{re.escape(non_ws_chars)}]"
    ws_plus = f"[{re.escape(ws_chars)}]+" if ws_chars else ""
    delim_re = re.compile(f"(?:{ws_pat}{nws_pat}{ws_pat})|{ws_plus}" if ws_plus else nws_pat)
    trimmed = val.strip(ws_chars) if ws_chars else val
    if not trimmed:
        return [], starts_with_delim, ends_with_delim
    fields = delim_re.split(trimmed)
    if ends_with_delim and fields and fields[-1] == "":
        fields.pop()
    return fields, starts_with_delim, ends_with_delim


def _expand_param_arg(
    arg_raw: str,
    env_vars: dict[str, str],
    ifs_chars: str,
    *,
    outer_quoted: bool,
    depth: int,
) -> tuple[str, bool]:
    """Expand default/alt word inside `${VAR:-word}` respecting outer quoting."""
    if outer_quoted:
        expanded = _expand_vars_in_pieces(
            [(arg_raw, True, True)],
            env_vars,
            ifs_chars,
            allow_split=False,
            _var_depth=depth + 1,
        )
        return (expanded[0] if expanded else ""), True

    had_quotes = False
    pieces: list[tuple[str, bool, bool]] = []
    k = 0
    n = len(arg_raw)
    plain: list[str] = []

    def _flush() -> None:
        if plain:
            pieces.append(("".join(plain), False, True))
            plain.clear()

    while k < n:
        c = arg_raw[k]
        if c == "\\" and k + 1 < n:
            _flush()
            had_quotes = True
            pieces.append((arg_raw[k + 1], True, False))
            k += 2
            continue
        if c == "'":
            _flush()
            had_quotes = True
            end = arg_raw.find("'", k + 1)
            if end == -1:
                pieces.append((arg_raw[k + 1 :], True, False))
                k = n
            else:
                pieces.append((arg_raw[k + 1 : end], True, False))
                k = end + 1
            continue
        if c == '"':
            _flush()
            had_quotes = True
            k += 1
            dq: list[str] = []
            while k < n and arg_raw[k] != '"':
                if arg_raw[k] == "\\" and k + 1 < n and arg_raw[k + 1] in ('"', "\\", "$", "`"):
                    dq.append(arg_raw[k + 1])
                    k += 2
                else:
                    dq.append(arg_raw[k])
                    k += 1
            if k < n and arg_raw[k] == '"':
                k += 1
            pieces.append(("".join(dq), True, True))
            continue
        if arg_raw[k : k + 2] == "${":
            _flush()
            end_pos = _scan_param_brace_end(arg_raw, k)
            pieces.append((arg_raw[k:end_pos], False, True))
            k = end_pos
            continue
        plain.append(c)
        k += 1
    _flush()
    expanded = _expand_vars_in_pieces(
        pieces, env_vars, ifs_chars, allow_split=False, _var_depth=depth + 1
    )
    return (expanded[0] if expanded else ""), had_quotes


def _parse_slice_int(
    expr: str,
    env_vars: dict[str, str],
    ifs_chars: str,
    depth: int,
) -> int | None:
    expanded = _expand_vars_in_pieces(
        [(expr, True, True)],
        env_vars,
        ifs_chars,
        allow_split=False,
        _var_depth=depth + 1,
    )
    s = (expanded[0] if expanded else expr).strip()
    if s.startswith("(") and s.endswith(")"):
        s = s[1:-1].strip()
    try:
        return int(s, 0)
    except ValueError:
        return None


def _expand_vars_in_pieces(
    pieces: list[tuple[str, bool, bool]],
    env_vars: dict[str, str],
    ifs_chars: str,
    *,
    allow_split: bool,
    _var_depth: int = 0,
) -> list[str]:
    """Expand `$VAR`/`${VAR}` (incl. `:-`, `:+`, `:off[:len]`) and optionally split on `IFS`."""
    if _var_depth > 8:
        joined = "".join(t for t, _, _ in pieces)
        return [joined]
    chunks: list[tuple[str, bool]] = []
    for text, quoted, expand_vars in pieces:
        if not expand_vars or "$" not in text:
            chunks.append((text, False))
            continue
        pos = 0
        tlen = len(text)
        while pos < tlen:
            dollar = text.find("$", pos)
            if dollar == -1:
                chunks.append((text[pos:], False))
                break
            if dollar > pos:
                chunks.append((text[pos:dollar], False))
            if text[dollar : dollar + 2] == "${":
                end_pos = _scan_param_brace_end(text, dollar)
                if end_pos > dollar + 2 and text[end_pos - 1] == "}":
                    inner = text[dollar + 2 : end_pos - 1]
                    m_var = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)(.*)$", inner, re.DOTALL)
                    if not m_var:
                        chunks.append((text[dollar:end_pos], False))
                    else:
                        var_name, mod = m_var.group(1), m_var.group(2)
                        if mod == "":
                            if var_name in env_vars:
                                chunks.append((env_vars[var_name], allow_split and (not quoted)))
                            else:
                                chunks.append((text[dollar:end_pos], False))
                        elif mod.startswith((":-", "-", ":+", "+", ":=", "=")):
                            op = mod[:2] if mod[:2] in (":-", ":+", ":=") else mod[:1]
                            arg_raw = mod[len(op) :]
                            arg_val, arg_quoted = _expand_param_arg(
                                arg_raw,
                                env_vars,
                                ifs_chars,
                                outer_quoted=quoted,
                                depth=_var_depth,
                            )
                            is_set = var_name in env_vars
                            cur_val = env_vars.get(var_name, "")
                            if op in (":-", ":="):
                                use_arg = (not is_set) or (cur_val == "")
                                res = arg_val if use_arg else cur_val
                                can_split = (
                                    allow_split
                                    and (not quoted)
                                    and not (use_arg and arg_quoted)
                                )
                            elif op in ("-", "="):
                                use_arg = not is_set
                                res = arg_val if use_arg else cur_val
                                can_split = (
                                    allow_split
                                    and (not quoted)
                                    and not (use_arg and arg_quoted)
                                )
                            elif op == ":+":
                                use_arg = is_set and (cur_val != "")
                                res = arg_val if use_arg else ""
                                can_split = (
                                    allow_split
                                    and (not quoted)
                                    and not (use_arg and arg_quoted)
                                )
                            else:
                                use_arg = is_set
                                res = arg_val if use_arg else ""
                                can_split = (
                                    allow_split
                                    and (not quoted)
                                    and not (use_arg and arg_quoted)
                                )
                            chunks.append((res, can_split))
                        elif mod.startswith(":"):
                            if var_name in env_vars:
                                slice_parts = mod[1:].split(":", 1)
                                off = _parse_slice_int(
                                    slice_parts[0], env_vars, ifs_chars, _var_depth
                                )
                                length = (
                                    _parse_slice_int(
                                        slice_parts[1], env_vars, ifs_chars, _var_depth
                                    )
                                    if len(slice_parts) == 2
                                    else None
                                )
                                if off is not None and (len(slice_parts) == 1 or length is not None):
                                    cur_val = env_vars[var_name]
                                    start_i = max(0, len(cur_val) + off) if off < 0 else off
                                    if length is not None:
                                        if length >= 0:
                                            sliced = cur_val[start_i : start_i + length]
                                        else:
                                            end_i = max(start_i, len(cur_val) + length)
                                            sliced = cur_val[start_i:end_i]
                                    else:
                                        sliced = cur_val[start_i:]
                                    chunks.append((sliced, allow_split and (not quoted)))
                                else:
                                    chunks.append((text[dollar:end_pos], False))
                            else:
                                chunks.append((text[dollar:end_pos], False))
                        else:
                            chunks.append((text[dollar:end_pos], False))
                else:
                    chunks.append((text[dollar:end_pos], False))
                pos = end_pos
                continue
            m_short = _VAR_NAME_PREFIX_RE.match(text, dollar + 1)
            if m_short:
                var_name = m_short.group(0)
                if var_name in env_vars:
                    chunks.append((env_vars[var_name], allow_split and (not quoted)))
                else:
                    chunks.append((text[dollar : m_short.end()], False))
                pos = m_short.end()
                continue
            chunks.append(("$", False))
            pos = dollar + 1

    if not allow_split:
        return ["".join(txt for txt, _ in chunks)]

    out_words: list[str] = []
    cur_word: list[str] = []
    has_word = False

    def _flush_word() -> None:
        nonlocal has_word
        if has_word:
            out_words.append("".join(cur_word))
            cur_word.clear()
            has_word = False

    for chunk_text, split_allowed in chunks:
        if not split_allowed:
            cur_word.append(chunk_text)
            has_word = True
            continue
        fields, starts_delim, ends_delim = _split_ifs_field_chunks(chunk_text, ifs_chars)
        if not fields:
            if starts_delim or ends_delim:
                _flush_word()
            continue
        if starts_delim and has_word:
            _flush_word()
        for f_idx, field in enumerate(fields):
            if f_idx > 0:
                _flush_word()
            cur_word.append(field)
            has_word = True
        if ends_delim:
            _flush_word()

    _flush_word()
    return out_words


def _extract_var_assignment(
    tok: _ShellToken,
    env_vars: dict[str, str],
    ifs_chars: str,
) -> tuple[str, str] | None:
    """If `tok` is an unquoted `VAR=VALUE` or `VAR+=VALUE` assignment, return `(VAR, VALUE)`."""
    if tok.kind != "word" or tok.proc_subs_in or tok.proc_subs_out:
        return None
    name_parts: list[str] = []
    for p_idx, (txt, quoted, expand_vars) in enumerate(tok.pieces):
        if "=" in txt:
            if quoted:
                return None
            before, after = txt.split("=", 1)
            name_parts.append(before)
            lhs = "".join(name_parts)
            is_append = False
            if lhs.endswith("+") and _VAR_NAME_RE.match(lhs[:-1]):
                var_name = lhs[:-1]
                is_append = True
            elif _VAR_NAME_RE.match(lhs):
                var_name = lhs
            else:
                return None
            rhs_pieces: list[tuple[str, bool, bool]] = []
            if after:
                rhs_pieces.append((after, False, expand_vars))
            rhs_pieces.extend(tok.pieces[p_idx + 1 :])
            rhs_vals = _expand_vars_in_pieces(
                rhs_pieces, env_vars, ifs_chars, allow_split=False
            )
            rhs_str = rhs_vals[0] if rhs_vals else ""
            if is_append:
                rhs_str = env_vars.get(var_name, "") + rhs_str
            return var_name, rhs_str
        if quoted:
            return None
        name_parts.append(txt)
    return None


def _inspect_shell_invocation_info(tokens: list[str]) -> tuple[bool, bool]:
    """Return `(invokes_shell_or_source, has_c_flag)` for a segment's command tokens."""
    i = 0
    n = len(tokens)
    while i < n and "=" in tokens[i] and _VAR_NAME_RE.match(tokens[i].split("=", 1)[0]):
        i += 1
    while i < n:
        raw_tok = tokens[i]
        name = "." if raw_tok == "." else Path(raw_tok).name.lower()
        if name == "env":
            j = i + 1
            split_tokens: list[str] = []
            while j < n:
                etok = tokens[j]
                if etok == "--":
                    j += 1
                    break
                if etok == "--split-string" and j + 1 < n:
                    payload = tokens[j + 1]
                    try:
                        split_tokens.extend(shlex.split(payload))
                    except ValueError:
                        split_tokens.extend(payload.split())
                    j += 2
                    continue
                if etok.startswith("--split-string="):
                    payload = etok.split("=", 1)[1]
                    try:
                        split_tokens.extend(shlex.split(payload))
                    except ValueError:
                        split_tokens.extend(payload.split())
                    j += 1
                    continue
                if etok in ("--unset", "--chdir"):
                    j += 2
                    continue
                if etok.startswith(("--unset=", "--chdir=")) or etok.startswith("--"):
                    j += 1
                    continue
                if etok.startswith("-") and len(etok) > 1:
                    consumed = False
                    for k in range(1, len(etok)):
                        ch = etok[k]
                        if ch == "S":
                            if k + 1 < len(etok):
                                payload = etok[k + 1 :]
                                j += 1
                            elif j + 1 < n:
                                payload = tokens[j + 1]
                                j += 2
                            else:
                                payload = ""
                                j += 1
                            if payload:
                                try:
                                    split_tokens.extend(shlex.split(payload))
                                except ValueError:
                                    split_tokens.extend(payload.split())
                            consumed = True
                            break
                        if ch in ("u", "C"):
                            j += 1 if k + 1 < len(etok) else 2
                            consumed = True
                            break
                    if not consumed:
                        j += 1
                    continue
                break
            if split_tokens:
                return _inspect_shell_invocation_info([*split_tokens, *tokens[j:]])
            while j < n and "=" in tokens[j] and _VAR_NAME_RE.match(tokens[j].split("=", 1)[0]):
                j += 1
            i = j
            continue
        if name == "command":
            j = i + 1
            query_only = False
            while j < n:
                ctok = tokens[j]
                if ctok == "--":
                    j += 1
                    break
                if ctok.startswith("-") and len(ctok) > 1 and not ctok.startswith("--"):
                    if "v" in ctok[1:] or "V" in ctok[1:]:
                        query_only = True
                    j += 1
                    continue
                break
            if query_only:
                return False, False
            i = j
            continue
        if name == "exec":
            j = i + 1
            while j < n:
                etok = tokens[j]
                if etok == "--":
                    j += 1
                    break
                if etok.startswith("-") and len(etok) > 1 and not etok.startswith("--"):
                    if "a" in etok[1:] and etok.endswith("a") and j + 1 < n:
                        j += 2
                    else:
                        j += 1
                    continue
                break
            i = j
            continue
        if name in ("nohup", "setsid", "time", "builtin"):
            i += 1
            if i < n and tokens[i] == "--":
                i += 1
            continue
        if name == "nice":
            i += 1
            while i < n:
                ntok = tokens[i]
                if ntok == "--":
                    i += 1
                    break
                if ntok in ("-n", "--adjustment") and i + 1 < n:
                    i += 2
                    continue
                if ntok.startswith("-"):
                    i += 1
                    continue
                break
            continue
        if name == "timeout":
            i += 1
            while i < n:
                ttok = tokens[i]
                if ttok == "--":
                    i += 1
                    break
                if ttok in ("-k", "-s", "--kill-after", "--signal") and i + 1 < n:
                    i += 2
                    continue
                if ttok.startswith("-"):
                    i += 1
                    continue
                break
            if i < n:
                i += 1  # duration argument
            continue
        if name == "stdbuf":
            i += 1
            while i < n:
                stok = tokens[i]
                if stok == "--":
                    i += 1
                    break
                if stok in ("-i", "-o", "-e", "--input", "--output", "--error") and i + 1 < n:
                    i += 2
                    continue
                if stok.startswith("-"):
                    i += 1
                    continue
                break
            continue
        if name == "sudo":
            i += 1
            while i < n:
                utok = tokens[i]
                if utok == "--":
                    i += 1
                    break
                if utok in ("-u", "-g", "-h", "-p", "-C", "-D", "-R", "-T") and i + 1 < n:
                    i += 2
                    continue
                if utok.startswith("-"):
                    i += 1
                    continue
                break
            continue
        if name in ("source", "."):
            return True, False
        if name in _SHELL_BINS:
            c_idx = i + 1
            while c_idx < n:
                flag = tokens[c_idx]
                if flag == "--":
                    break
                if flag in ("--rcfile", "--init-file"):
                    c_idx += 2
                    continue
                if flag.startswith("--"):
                    c_idx += 1
                    continue
                if not (flag.startswith(("-", "+")) and len(flag) > 1):
                    break
                has_c, extra = _parse_shell_short_flag(name, flag)
                if has_c:
                    return True, True
                c_idx += 1 + extra
            return True, False
        return False, False
    return False, False


def _check_token_list(
    tokens: list[str],
    raw_text: str,
    depth: int = 0,
    in_proxy_command: bool = False,
    allow_implicit_target: bool = False,
    env_vars: dict[str, str] | None = None,
    ifs_chars: str = " \t\n",
) -> None:
    if depth > 8:
        raise AssertionError(
            f"SAFETY VIOLATION: Excessive shell nesting in subprocess guard: {raw_text}"
        )
    for idx, tok in enumerate(tokens):
        name = Path(tok).name.lower()
        if name in _SHELL_BINS:
            c_idx = idx + 1
            while c_idx < len(tokens):
                flag = tokens[c_idx]
                if flag == "--":
                    break
                if flag in ("--rcfile", "--init-file"):
                    c_idx += 2
                    continue
                if flag.startswith("--"):
                    c_idx += 1
                    continue
                if not (flag.startswith(("-", "+")) and len(flag) > 1):
                    break
                has_c, extra = _parse_shell_short_flag(name, flag)
                if has_c:
                    script_idx = c_idx + 1 + extra
                    while script_idx < len(tokens):
                        opt = tokens[script_idx]
                        if opt == "--":
                            script_idx += 1
                            break
                        if opt in ("--rcfile", "--init-file"):
                            script_idx += 2
                            continue
                        if opt.startswith("--"):
                            script_idx += 1
                            continue
                        if opt.startswith(("-", "+")) and len(opt) > 1:
                            _, opt_extra = _parse_shell_short_flag(name, opt)
                            script_idx += 1 + opt_extra
                            continue
                        break
                    if script_idx < len(tokens):
                        _check_shell_text(
                            tokens[script_idx],
                            raw_text=raw_text,
                            depth=depth + 1,
                            in_proxy_command=in_proxy_command,
                            allow_implicit_target=allow_implicit_target,
                            env_vars=env_vars,
                            ifs_chars=ifs_chars,
                        )
                    return
                c_idx += 1 + extra
        elif name == "eval":
            j = idx + 1
            if j < len(tokens) and tokens[j] == "--":
                j += 1
            if j < len(tokens):
                _check_shell_text(
                    " ".join(tokens[j:]),
                    raw_text=raw_text,
                    depth=depth + 1,
                    in_proxy_command=in_proxy_command,
                    allow_implicit_target=allow_implicit_target,
                    env_vars=env_vars,
                    ifs_chars=ifs_chars,
                )
            return
        elif name == "command":
            j = idx + 1
            query_only = False
            while j < len(tokens):
                ctok = tokens[j]
                if ctok == "--":
                    j += 1
                    break
                if ctok.startswith("-") and len(ctok) > 1 and not ctok.startswith("--"):
                    if "v" in ctok[1:] or "V" in ctok[1:]:
                        query_only = True
                    j += 1
                    continue
                break
            if not query_only and j < len(tokens):
                _check_token_list(
                    tokens[j:],
                    raw_text=raw_text,
                    depth=depth + 1,
                    in_proxy_command=in_proxy_command,
                    allow_implicit_target=allow_implicit_target,
                    env_vars=env_vars,
                    ifs_chars=ifs_chars,
                )
            return
        elif name == "exec":
            j = idx + 1
            while j < len(tokens):
                etok = tokens[j]
                if etok == "--":
                    j += 1
                    break
                if etok.startswith("-") and len(etok) > 1 and not etok.startswith("--"):
                    if "a" in etok[1:]:
                        if etok.endswith("a") and j + 1 < len(tokens):
                            j += 2
                        else:
                            j += 1
                    else:
                        j += 1
                    continue
                break
            if j < len(tokens):
                _check_token_list(
                    tokens[j:],
                    raw_text=raw_text,
                    depth=depth + 1,
                    in_proxy_command=in_proxy_command,
                    allow_implicit_target=allow_implicit_target,
                    env_vars=env_vars,
                    ifs_chars=ifs_chars,
                )
            return
        elif name == "env":
            j = idx + 1
            split_tokens: list[str] = []
            while j < len(tokens):
                etok = tokens[j]
                if etok == "--":
                    j += 1
                    break
                if etok == "--split-string" and j + 1 < len(tokens):
                    payload = tokens[j + 1]
                    try:
                        split_tokens.extend(shlex.split(payload))
                    except ValueError:
                        split_tokens.extend(payload.split())
                    j += 2
                    continue
                if etok.startswith("--split-string="):
                    payload = etok.split("=", 1)[1]
                    try:
                        split_tokens.extend(shlex.split(payload))
                    except ValueError:
                        split_tokens.extend(payload.split())
                    j += 1
                    continue
                if etok in ("--unset", "--chdir"):
                    j += 2
                    continue
                if etok.startswith(("--unset=", "--chdir=")):
                    j += 1
                    continue
                if etok.startswith("--"):
                    j += 1
                    continue
                if etok.startswith("-") and len(etok) > 1:
                    consumed_env_arg = False
                    for k in range(1, len(etok)):
                        ch = etok[k]
                        if ch == "S":
                            if k + 1 < len(etok):
                                payload = etok[k + 1 :]
                                j += 1
                            elif j + 1 < len(tokens):
                                payload = tokens[j + 1]
                                j += 2
                            else:
                                payload = ""
                                j += 1
                            if payload:
                                try:
                                    split_tokens.extend(shlex.split(payload))
                                except ValueError:
                                    split_tokens.extend(payload.split())
                            consumed_env_arg = True
                            break
                        if ch in ("u", "C"):
                            j += 1 if k + 1 < len(etok) else 2
                            consumed_env_arg = True
                            break
                    if not consumed_env_arg:
                        j += 1
                    continue
                break
            if split_tokens:
                _check_token_list(
                    ["env", *split_tokens, *tokens[j:]],
                    raw_text=raw_text,
                    depth=depth + 1,
                    in_proxy_command=in_proxy_command,
                    allow_implicit_target=allow_implicit_target,
                    env_vars=env_vars,
                    ifs_chars=ifs_chars,
                )
            elif j < len(tokens):
                _check_token_list(
                    tokens[j:],
                    raw_text=raw_text,
                    depth=depth + 1,
                    in_proxy_command=in_proxy_command,
                    allow_implicit_target=allow_implicit_target,
                    env_vars=env_vars,
                    ifs_chars=ifs_chars,
                )
            return
        elif name in _SSH_TOOLS:
            _check_ssh_invocation(
                tokens[idx:],
                raw_text=raw_text,
                depth=depth,
                in_proxy_command=in_proxy_command,
                allow_implicit_target=allow_implicit_target,
            )
            return
    if in_proxy_command and tokens:
        for tok in tokens[1:]:
            if tok.startswith(("-", "%", "/", ".", "~")) or tok.isdigit():
                continue
            if "." in tok or "@" in tok or ":" in tok:
                host = _extract_host_from_target(
                    tok, require_remote=True, allow_typed_proto=True
                )
                if not host or not _is_loopback_host(host):
                    raise AssertionError(
                        f"SAFETY VIOLATION: Attempted SSH ProxyCommand to non-loopback target '{tok}': {raw_text}"
                    )


_CONTROL_PREFIX_WORDS = frozenset(
    {"elif", "then", "else", "do", "time", "!", "coproc", "nocorrect", "noglob"}
)
_OPEN_COMPOUND_KINDS = {
    "{": "{",
    "if": "if",
    "for": "loop",
    "while": "loop",
    "until": "loop",
    "select": "loop",
    "case": "case",
}
_CLOSE_COMPOUND_KINDS = {
    "}": "{",
    "fi": "if",
    "done": "loop",
    "esac": "case",
}


def _is_plain_unquoted_word(tok: _ShellToken) -> str | None:
    if (
        tok.kind == "word"
        and not tok.proc_subs_in
        and not tok.proc_subs_out
        and not tok.subshells
        and all(not q for _, q, _ in tok.pieces)
    ):
        return tok.text()
    return None


def _decode_printf_escapes(text: str, *, stop_at_c: bool = False) -> tuple[str, bool]:
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch != "\\" or i + 1 >= n:
            out.append(ch)
            i += 1
            continue
        esc = text[i + 1]
        if stop_at_c and esc == "c":
            return "".join(out), True
        if esc in _ANSI_C_SIMPLE_ESCAPES:
            out.append(_ANSI_C_SIMPLE_ESCAPES[esc])
            i += 2
            continue
        if esc == "x":
            j = i + 2
            while j < n and j < i + 4 and text[j] in _HEX_DIGITS:
                j += 1
            if j > i + 2:
                out.append(chr(int(text[i + 2 : j], 16)))
                i = j
            else:
                out.append("\\x")
                i += 2
            continue
        if esc in ("u", "U"):
            max_len = 4 if esc == "u" else 8
            j = i + 2
            while j < n and j < i + 2 + max_len and text[j] in _HEX_DIGITS:
                j += 1
            if j > i + 2:
                val = int(text[i + 2 : j], 16)
                out.append(chr(val) if 0 <= val <= 0x10FFFF else text[i:j])
                i = j
            else:
                out.append(f"\\{esc}")
                i += 2
            continue
        if esc in _OCTAL_DIGITS:
            start = i + 2 if (esc == "0" and i + 2 < n and text[i + 2] in _OCTAL_DIGITS) else i + 1
            j = start
            while j < n and j < start + 3 and text[j] in _OCTAL_DIGITS:
                j += 1
            out.append(chr(int(text[start:j], 8) & 0xFF))
            i = j
            continue
        out.append("\\" + esc)
        i += 2
    return "".join(out), False


def _render_printf_payload(args: list[str]) -> str:
    idx = 0
    while idx < len(args):
        a = args[idx]
        if a == "--":
            idx += 1
            break
        if a == "-v":
            return ""
        if a.startswith("-v") and len(a) > 2:
            return ""
        break
    if idx >= len(args):
        return ""
    fmt = args[idx]
    params = args[idx + 1 :]
    if not fmt:
        return ""

    out: list[str] = []
    p_idx = 0
    cycles = 0
    while cycles < 64:
        cycles += 1
        start_p = p_idx
        j = 0
        flen = len(fmt)
        stopped = False
        while j < flen:
            ch = fmt[j]
            if ch == "\\":
                end_bs = j + 2
                if end_bs <= flen:
                    if fmt[j + 1] == "x":
                        end_bs = min(flen, j + 4)
                    elif fmt[j + 1] == "u":
                        end_bs = min(flen, j + 6)
                    elif fmt[j + 1] == "U":
                        end_bs = min(flen, j + 10)
                    elif fmt[j + 1] in _OCTAL_DIGITS:
                        end_bs = min(flen, j + 5)
                decoded, _ = _decode_printf_escapes(fmt[j:end_bs])
                out.append(decoded)
                j = end_bs
                continue
            if ch == "%" and j + 1 < flen:
                if fmt[j + 1] == "%":
                    out.append("%")
                    j += 2
                    continue
                k = j + 1
                while k < flen and fmt[k] in "-+ #0'":
                    k += 1
                while k < flen and (fmt[k].isdigit() or fmt[k] == "*"):
                    if fmt[k] == "*":
                        if p_idx < len(params):
                            p_idx += 1
                    k += 1
                if k < flen and fmt[k] == ".":
                    k += 1
                    while k < flen and (fmt[k].isdigit() or fmt[k] == "*"):
                        if fmt[k] == "*":
                            if p_idx < len(params):
                                p_idx += 1
                        k += 1
                if k < flen:
                    conv = fmt[k]
                    arg_val = params[p_idx] if p_idx < len(params) else ""
                    if p_idx < len(params):
                        p_idx += 1
                    if conv == "b":
                        dec_b, hit_c = _decode_printf_escapes(arg_val, stop_at_c=True)
                        out.append(dec_b)
                        if hit_c:
                            stopped = True
                            break
                    elif conv in ("s", "q"):
                        out.append(arg_val)
                    elif conv == "c":
                        out.append(arg_val[:1])
                    elif conv in ("d", "i", "u", "o", "x", "X"):
                        try:
                            num = int(arg_val, 0) if arg_val else 0
                            if conv == "o":
                                out.append(format(num, "o"))
                            elif conv in ("x", "X"):
                                out.append(format(num, conv))
                            else:
                                out.append(str(num))
                        except ValueError:
                            out.append(arg_val or "0")
                    else:
                        out.append(arg_val)
                    j = k + 1
                    continue
            out.append(ch)
            j += 1
        if stopped or p_idx >= len(params) or p_idx == start_p:
            break
    return "".join(out)


def _strip_compound_tokens(
    tokens: list[_ShellToken],
) -> tuple[list[_ShellToken], list[str], list[str]]:
    """Strip leading compound openers/prefixes and closers from a segment's tokens."""
    opened: list[str] = []
    closed: list[str] = []
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if tok.kind == "group_open":
            opened.append("(")
            i += 1
            continue
        word = _is_plain_unquoted_word(tok)
        if word in _CONTROL_PREFIX_WORDS:
            i += 1
            continue
        if word in _OPEN_COMPOUND_KINDS:
            opened.append(_OPEN_COMPOUND_KINDS[word])
            i += 1
            continue
        break
    while i < n:
        tok = tokens[i]
        if tok.kind == "group_close":
            closed.append("(")
            i += 1
            continue
        word = _is_plain_unquoted_word(tok)
        if word in _CLOSE_COMPOUND_KINDS:
            closed.append(_CLOSE_COMPOUND_KINDS[word])
            i += 1
            continue
        break
    return tokens[i:], opened, closed


def _proc_sub_invokes_stdin_shell(ps_script: str, depth: int = 0) -> bool:
    """Return True if a `>(...)` process substitution runs a shell/tee->shell reading stdin."""
    if depth > 4 or not ps_script.strip():
        return False
    try:
        segments = _parse_shell_segments(ps_script)
    except ValueError:
        return False
    for seg in segments:
        rem_tokens, _, _ = _strip_compound_tokens(seg.tokens)
        words: list[str] = []
        nested_out: list[str] = []
        idx = 0
        while idx < len(rem_tokens):
            tok = rem_tokens[idx]
            if tok.kind == "redir_op":
                op = tok.text().lstrip("0123456789")
                if idx + 1 < len(rem_tokens) and rem_tokens[idx + 1].kind == "word":
                    if op in (">", ">>", ">|", ">&", "&>", "&>>", "<>"):
                        nested_out.extend(rem_tokens[idx + 1].proc_subs_out)
                    idx += 2
                else:
                    idx += 1
                continue
            words.append(tok.text())
            nested_out.extend(tok.proc_subs_out)
            idx += 1
        if words:
            invokes_shell, has_c = _inspect_shell_invocation_info(words)
            if invokes_shell and not has_c:
                return True
        if any(_proc_sub_invokes_stdin_shell(sub, depth + 1) for sub in nested_out):
            return True
    return False


def _expand_segment_tokens(
    tokens: list[_ShellToken],
    heredocs: list[tuple[int, str, bool]],
    env_vars: dict[str, str],
    ifs_chars: str,
    *,
    persist_assignments: bool,
) -> tuple[
    list[str],
    list[str],
    list[str],
    list[str],
    list[str],
    dict[int, list[tuple[str, str]]],
    set[int],
    set[int],
    dict[str, str],
    str,
]:
    """Expand assignments, braces, redirections, and IFS-split vars for a segment."""
    raw_cmd_tokens: list[_ShellToken] = []
    here_string_tokens: list[tuple[int, _ShellToken]] = []
    proc_subs_in: list[str] = []
    proc_subs_out: list[str] = []
    fd_inputs: dict[int, list[tuple[str, str]]] = {}
    read_fds: set[int] = set()
    closed_fds: set[int] = set()

    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok.kind == "redir_op":
            raw_op = tok.text()
            fd_prefix = raw_op[: len(raw_op) - len(raw_op.lstrip("0123456789"))]
            op = raw_op[len(fd_prefix) :]
            default_fd = 1 if op.startswith((">", "&>")) else 0
            target_fd = int(fd_prefix) if fd_prefix else default_fd
            if idx + 1 < len(tokens) and tokens[idx + 1].kind == "word":
                target_tok = tokens[idx + 1]
                if op == "<<<":
                    here_string_tokens.append((target_fd, target_tok))
                elif op in ("<", "<>"):
                    for ps in target_tok.proc_subs_in:
                        fd_inputs.setdefault(target_fd, []).append(("ps", ps))
                        if target_fd == 0:
                            proc_subs_in.append(ps)
                    if op == "<>":
                        proc_subs_out.extend(target_tok.proc_subs_out)
                elif op in ("<&", ">&"):
                    t_txt = target_tok.text().strip()
                    if t_txt == "-":
                        closed_fds.add(target_fd)
                    elif t_txt.isdigit() and target_fd == 0:
                        read_fds.add(int(t_txt))
                    proc_subs_in.extend(target_tok.proc_subs_in)
                    proc_subs_out.extend(target_tok.proc_subs_out)
                elif op in (">", ">>", ">|", "&>", "&>>"):
                    proc_subs_out.extend(target_tok.proc_subs_out)
                idx += 2
            else:
                idx += 1
            continue
        raw_cmd_tokens.append(tok)
        proc_subs_in.extend(tok.proc_subs_in)
        proc_subs_out.extend(tok.proc_subs_out)
        idx += 1

    assigns: dict[str, str] = {}
    t_idx = 0
    while t_idx < len(raw_cmd_tokens):
        cur_vars = {**env_vars, **assigns}
        cur_ifs = assigns.get("IFS", ifs_chars)
        parsed_assign = _extract_var_assignment(raw_cmd_tokens[t_idx], cur_vars, cur_ifs)
        if parsed_assign is None:
            break
        assigns[parsed_assign[0]] = parsed_assign[1]
        t_idx += 1

    if t_idx == len(raw_cmd_tokens):
        if persist_assignments and assigns:
            env_vars.update(assigns)
        seg_vars = {**env_vars, **assigns}
        seg_ifs = seg_vars.get("IFS", ifs_chars)
        expanded_cmd_tokens: list[str] = []
    else:
        seg_vars = {**env_vars, **assigns}
        seg_ifs = seg_vars.get("IFS", ifs_chars)
        expanded_cmd_tokens = []
        for tok in raw_cmd_tokens[t_idx:]:
            for braced_pieces in _expand_braces_in_pieces(tok.pieces):
                expanded_cmd_tokens.extend(
                    _expand_vars_in_pieces(braced_pieces, seg_vars, seg_ifs, allow_split=True)
                )

        if expanded_cmd_tokens:
            head = Path(expanded_cmd_tokens[0]).name.lower()
            if head in _DECL_BUILTINS:
                for arg_tok in raw_cmd_tokens[t_idx + 1 :]:
                    parsed_assign = _extract_var_assignment(arg_tok, env_vars, ifs_chars)
                    if parsed_assign is not None and persist_assignments:
                        env_vars[parsed_assign[0]] = parsed_assign[1]
            elif head == "unset" and persist_assignments:
                for arg in expanded_cmd_tokens[1:]:
                    if arg.startswith("-"):
                        continue
                    env_vars.pop(arg, None)

    here_strings: list[str] = []
    for target_fd, ht in here_string_tokens:
        val = _expand_vars_in_pieces(ht.pieces, seg_vars, seg_ifs, allow_split=False)[0]
        fd_inputs.setdefault(target_fd, []).append(("hs", val))
        if target_fd == 0:
            here_strings.append(val)

    fd0_heredocs: list[str] = []
    for hd_fd, hd_body, hd_expand in heredocs:
        body_val = (
            _expand_vars_in_pieces([(hd_body, True, True)], seg_vars, seg_ifs, allow_split=False)[0]
            if hd_expand
            else hd_body
        )
        fd_inputs.setdefault(hd_fd, []).append(("hd", body_val))
        if hd_fd == 0:
            fd0_heredocs.append(body_val)

    return (
        expanded_cmd_tokens,
        here_strings,
        fd0_heredocs,
        proc_subs_in,
        proc_subs_out,
        fd_inputs,
        read_fds,
        closed_fds,
        seg_vars,
        seg_ifs,
    )


def _inspect_stdin_producer_script(
    producer_script: str,
    raw_text: str,
    depth: int,
    in_proxy_command: bool = False,
    allow_implicit_target: bool = False,
    env_vars: dict[str, str] | None = None,
    ifs_chars: str = " \t\n",
) -> None:
    """Inspect shell code produced by an upstream pipeline stage, `<(...)`, `<<`, or `<<<`."""
    if depth > 8 or not producer_script.strip():
        return
    _check_shell_text(
        producer_script,
        raw_text=raw_text,
        depth=depth,
        in_proxy_command=in_proxy_command,
        allow_implicit_target=allow_implicit_target,
        env_vars=env_vars,
        ifs_chars=ifs_chars,
    )
    try:
        segments = _parse_shell_segments(producer_script)
    except ValueError:
        return
    local_vars = dict(env_vars) if env_vars else {}
    local_vars.setdefault("IFS", ifs_chars)
    local_ifs = local_vars.get("IFS", " \t\n")
    all_arg_fragments: list[str] = []
    for seg in segments:
        rem_tokens, _, _ = _strip_compound_tokens(seg.tokens)
        (
            cmd_tokens,
            here_strings,
            fd0_heredocs,
            proc_subs_in,
            _,
            _,
            _,
            _,
            seg_vars,
            seg_ifs,
        ) = _expand_segment_tokens(
            rem_tokens,
            seg.heredocs,
            local_vars,
            local_ifs,
            persist_assignments=not seg.pipe_to_next,
        )
        if not seg.pipe_to_next:
            local_ifs = local_vars.get("IFS", " \t\n")
        if len(cmd_tokens) > 1:
            for arg in cmd_tokens[1:]:
                if any(ch in arg for ch in (" ", "\t", "\n", ";", "|", "&", "<", ">", "$", "`", "{")):
                    _check_shell_text(
                        arg,
                        raw_text=raw_text,
                        depth=depth + 1,
                        in_proxy_command=in_proxy_command,
                        allow_implicit_target=allow_implicit_target,
                        env_vars=seg_vars,
                        ifs_chars=seg_ifs,
                    )
            joined_args = " ".join(cmd_tokens[1:])
            _check_shell_text(
                joined_args,
                raw_text=raw_text,
                depth=depth + 1,
                in_proxy_command=in_proxy_command,
                allow_implicit_target=allow_implicit_target,
                env_vars=seg_vars,
                ifs_chars=seg_ifs,
            )
            if Path(cmd_tokens[0]).name.lower() == "printf":
                rendered = _render_printf_payload(cmd_tokens[1:])
                if rendered:
                    _inspect_stdin_producer_script(
                        rendered,
                        raw_text=raw_text,
                        depth=depth + 1,
                        in_proxy_command=in_proxy_command,
                        allow_implicit_target=allow_implicit_target,
                        env_vars=seg_vars,
                        ifs_chars=seg_ifs,
                    )
            all_arg_fragments.extend(cmd_tokens[1:])
        for src in (*here_strings, *fd0_heredocs, *proc_subs_in):
            _inspect_stdin_producer_script(
                src,
                raw_text=raw_text,
                depth=depth + 1,
                in_proxy_command=in_proxy_command,
                allow_implicit_target=allow_implicit_target,
                env_vars=seg_vars,
                ifs_chars=seg_ifs,
            )
    if len(segments) > 1 and all_arg_fragments:
        _check_shell_text(
            " ".join(all_arg_fragments),
            raw_text=raw_text,
            depth=depth + 1,
            in_proxy_command=in_proxy_command,
            allow_implicit_target=allow_implicit_target,
            env_vars=local_vars,
            ifs_chars=local_ifs,
        )


def _check_shell_text(
    script: str,
    raw_text: str | None = None,
    depth: int = 0,
    in_proxy_command: bool = False,
    allow_implicit_target: bool = False,
    env_vars: dict[str, str] | None = None,
    ifs_chars: str = " \t\n",
) -> None:
    if depth > 8:
        raise AssertionError(
            f"SAFETY VIOLATION: Excessive shell nesting in subprocess guard: {raw_text or script}"
        )
    raw = raw_text if raw_text is not None else script
    try:
        segments = _parse_shell_segments(script)
    except ValueError:
        for payload in _extract_subshell_payloads(script):
            _check_shell_text(
                payload,
                raw_text=raw,
                depth=depth + 1,
                in_proxy_command=in_proxy_command,
                allow_implicit_target=allow_implicit_target,
                env_vars=env_vars,
                ifs_chars=ifs_chars,
            )
        fallback_tokens = [tok for tok in re.split(r"[\s;|&<>]+", script) if tok]
        _check_token_list(
            fallback_tokens,
            raw_text=raw,
            depth=depth,
            in_proxy_command=in_proxy_command,
            allow_implicit_target=allow_implicit_target,
            env_vars=env_vars,
            ifs_chars=ifs_chars,
        )
        return

    local_vars = dict(env_vars) if env_vars else {}
    local_vars.setdefault("IFS", ifs_chars)
    local_ifs = local_vars.get("IFS", " \t\n")
    fd_sources: dict[int, list[tuple[str, str]]] = {}

    # Stage record: (cmd_tokens, here_strings, fd0_heredocs, proc_subs_in, read_fd_entries, seg_vars, seg_ifs)
    pipeline_stages: list[tuple[list[str], list[str], list[str], list[str], list[tuple[str, str]], dict[str, str], str]] = []
    # Compound block stack for (...), {...;}, if..fi, for/while/until/select..done, case..esac
    compound_stack: list[dict[str, Any]] = []

    def _inspect_upstream_stage(
        stage: tuple[list[str], list[str], list[str], list[str], list[tuple[str, str]], dict[str, str], str],
    ) -> list[str]:
        u_tokens, u_hs, u_heredocs, u_ps, u_fd_entries, u_vars, u_ifs = stage
        frags: list[str] = []
        if len(u_tokens) > 1:
            for arg in u_tokens[1:]:
                if any(ch in arg for ch in (" ", "\t", "\n", ";", "|", "&", "<", ">", "$", "`", "{")):
                    _check_shell_text(
                        arg,
                        raw_text=raw,
                        depth=depth + 1,
                        in_proxy_command=in_proxy_command,
                        allow_implicit_target=allow_implicit_target,
                        env_vars=u_vars,
                        ifs_chars=u_ifs,
                    )
            _check_shell_text(
                " ".join(u_tokens[1:]),
                raw_text=raw,
                depth=depth + 1,
                in_proxy_command=in_proxy_command,
                allow_implicit_target=allow_implicit_target,
                env_vars=u_vars,
                ifs_chars=u_ifs,
            )
            if Path(u_tokens[0]).name.lower() == "printf":
                rendered = _render_printf_payload(u_tokens[1:])
                if rendered:
                    _inspect_stdin_producer_script(
                        rendered,
                        raw_text=raw,
                        depth=depth + 1,
                        in_proxy_command=in_proxy_command,
                        allow_implicit_target=allow_implicit_target,
                        env_vars=u_vars,
                        ifs_chars=u_ifs,
                    )
            frags.extend(u_tokens[1:])
        for src in (*u_hs, *u_heredocs, *u_ps):
            _inspect_stdin_producer_script(
                src,
                raw_text=raw,
                depth=depth + 1,
                in_proxy_command=in_proxy_command,
                allow_implicit_target=allow_implicit_target,
                env_vars=u_vars,
                ifs_chars=u_ifs,
            )
        for _, fd_payload in u_fd_entries:
            _inspect_stdin_producer_script(
                fd_payload,
                raw_text=raw,
                depth=depth + 1,
                in_proxy_command=in_proxy_command,
                allow_implicit_target=allow_implicit_target,
                env_vars=u_vars,
                ifs_chars=u_ifs,
            )
        return frags

    def _inspect_stage_list(
        stages: list[tuple[list[str], list[str], list[str], list[str], list[tuple[str, str]], dict[str, str], str]],
        vars_ctx: dict[str, str],
        ifs_ctx: str,
    ) -> None:
        combined_frags: list[str] = []
        for up_stage in stages:
            combined_frags.extend(_inspect_upstream_stage(up_stage))
        if len(stages) > 1 and combined_frags:
            _check_shell_text(
                " ".join(combined_frags),
                raw_text=raw,
                depth=depth + 1,
                in_proxy_command=in_proxy_command,
                allow_implicit_target=allow_implicit_target,
                env_vars=vars_ctx,
                ifs_chars=ifs_ctx,
            )

    for seg in segments:
        all_seg_subshells = [sub for tok in seg.tokens for sub in tok.subshells]
        rem_tokens, opened_kinds, closed_kinds = _strip_compound_tokens(seg.tokens)

        for okind in opened_kinds:
            frame: dict[str, Any] = {
                "kind": okind,
                "incoming": list(pipeline_stages),
                "collected": [],
            }
            if okind == "(":
                frame["saved_vars"] = dict(local_vars)
            compound_stack.append(frame)

        just_closed_stages: list[
            tuple[list[str], list[str], list[str], list[str], list[tuple[str, str]], dict[str, str], str]
        ] = []
        for ckind in closed_kinds:
            match_idx = None
            for idx in range(len(compound_stack) - 1, -1, -1):
                if compound_stack[idx]["kind"] == ckind:
                    match_idx = idx
                    break
            if match_idx is not None:
                while len(compound_stack) > match_idx:
                    popped = compound_stack.pop()
                    if popped["kind"] == "(" and "saved_vars" in popped:
                        local_vars = popped["saved_vars"]
                        local_ifs = local_vars.get("IFS", " \t\n")
                    just_closed_stages.extend(popped["collected"])
                    if compound_stack:
                        compound_stack[-1]["collected"].extend(popped["collected"])

        (
            cmd_tokens,
            here_strings,
            fd0_heredocs,
            proc_subs_in,
            proc_subs_out,
            fd_inputs,
            read_fds,
            closed_fds,
            seg_vars,
            seg_ifs,
        ) = _expand_segment_tokens(
            rem_tokens,
            seg.heredocs,
            local_vars,
            local_ifs,
            persist_assignments=(not seg.pipe_to_next and not pipeline_stages),
        )
        if not seg.pipe_to_next and not pipeline_stages:
            local_ifs = local_vars.get("IFS", " \t\n")

        for sub_payload in all_seg_subshells:
            _check_shell_text(
                sub_payload,
                raw_text=raw,
                depth=depth + 1,
                in_proxy_command=in_proxy_command,
                allow_implicit_target=allow_implicit_target,
                env_vars=seg_vars,
                ifs_chars=seg_ifs,
            )

        if cmd_tokens == ["exec"] and not seg.pipe_to_next:
            for cfd in closed_fds:
                fd_sources.pop(cfd, None)
            for fd_num, entries in fd_inputs.items():
                fd_sources[fd_num] = list(entries)

        if cmd_tokens:
            _check_token_list(
                cmd_tokens,
                raw_text=raw,
                depth=depth,
                in_proxy_command=in_proxy_command,
                allow_implicit_target=allow_implicit_target,
                env_vars=seg_vars,
                ifs_chars=seg_ifs,
            )

        effective_upstream: list[
            tuple[list[str], list[str], list[str], list[str], list[tuple[str, str]], dict[str, str], str]
        ] = []
        seen_ids: set[int] = set()
        for frame in compound_stack:
            for st in frame["incoming"]:
                if id(st) not in seen_ids:
                    seen_ids.add(id(st))
                    effective_upstream.append(st)
        for st in pipeline_stages:
            if id(st) not in seen_ids:
                seen_ids.add(id(st))
                effective_upstream.append(st)

        read_fd_entries: list[tuple[str, str]] = []
        for rfd in sorted(read_fds):
            read_fd_entries.extend(fd_inputs.get(rfd, []))
            read_fd_entries.extend(fd_sources.get(rfd, []))

        invokes_shell, has_c = (
            _inspect_shell_invocation_info(cmd_tokens) if cmd_tokens else (False, False)
        )

        if invokes_shell:
            for hs in (*here_strings, *fd0_heredocs):
                _check_shell_text(
                    hs,
                    raw_text=raw,
                    depth=depth + 1,
                    in_proxy_command=in_proxy_command,
                    allow_implicit_target=allow_implicit_target,
                    env_vars=seg_vars,
                    ifs_chars=seg_ifs,
                )
                for hs_sub in _extract_subshell_payloads(hs):
                    _inspect_stdin_producer_script(
                        hs_sub,
                        raw_text=raw,
                        depth=depth + 1,
                        in_proxy_command=in_proxy_command,
                        allow_implicit_target=allow_implicit_target,
                        env_vars=seg_vars,
                        ifs_chars=seg_ifs,
                    )

        if invokes_shell and not has_c:
            for ps in proc_subs_in:
                _inspect_stdin_producer_script(
                    ps,
                    raw_text=raw,
                    depth=depth + 1,
                    in_proxy_command=in_proxy_command,
                    allow_implicit_target=allow_implicit_target,
                    env_vars=seg_vars,
                    ifs_chars=seg_ifs,
                )
            for _, fd_payload in read_fd_entries:
                _inspect_stdin_producer_script(
                    fd_payload,
                    raw_text=raw,
                    depth=depth + 1,
                    in_proxy_command=in_proxy_command,
                    allow_implicit_target=allow_implicit_target,
                    env_vars=seg_vars,
                    ifs_chars=seg_ifs,
                )
            if 0 in fd_sources:
                for _, fd_payload in fd_sources[0]:
                    _inspect_stdin_producer_script(
                        fd_payload,
                        raw_text=raw,
                        depth=depth + 1,
                        in_proxy_command=in_proxy_command,
                        allow_implicit_target=allow_implicit_target,
                        env_vars=seg_vars,
                        ifs_chars=seg_ifs,
                    )
            if effective_upstream:
                _inspect_stage_list(effective_upstream, local_vars, local_ifs)

        stage_rec = (
            cmd_tokens,
            here_strings,
            fd0_heredocs,
            proc_subs_in,
            read_fd_entries,
            seg_vars,
            seg_ifs,
        )

        if any(_proc_sub_invokes_stdin_shell(ps_out) for ps_out in proc_subs_out):
            sink_stages: list[
                tuple[list[str], list[str], list[str], list[str], list[tuple[str, str]], dict[str, str], str]
            ] = []
            for st in (*effective_upstream, *just_closed_stages, stage_rec):
                if id(st) not in {id(x) for x in sink_stages}:
                    sink_stages.append(st)
            _inspect_stage_list(sink_stages, seg_vars, seg_ifs)

        if compound_stack and (
            cmd_tokens
            or here_strings
            or fd0_heredocs
            or proc_subs_in
            or read_fd_entries
        ):
            compound_stack[-1]["collected"].append(stage_rec)

        if seg.pipe_to_next:
            if just_closed_stages:
                pipeline_stages.extend(just_closed_stages)
            else:
                pipeline_stages.append(stage_rec)
        else:
            pipeline_stages.clear()


def load_symbol(module_name: str, attr: str | None = None) -> Any:
    """Lazy-import contracted modules inside tests/fixtures for pre-M1..M5 collection safety."""
    repo_str = str(REPO_ROOT)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    try:
        mod = importlib.import_module(module_name)
        return getattr(mod, attr) if attr else mod
    except (ImportError, AttributeError) as exc:
        target = f"{module_name}.{attr}" if attr else module_name
        pytest.fail(f"Contract target '{target}' unavailable: {exc}")


def parse_mcp_tool_json(result: dict[str, Any]) -> Any:
    """Extract and parse JSON payload from an MCP tools/call result."""
    if not isinstance(result, dict):
        raise AssertionError(f"Expected dict MCP result, got {type(result).__name__}: {result!r}")
    content = result.get("content") or []
    if isinstance(content, list) and content:
        text = str(content[0].get("text", "")).strip()
        if text:
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                pass
    sc = result.get("structuredContent")
    if sc is not None:
        if isinstance(sc, dict) and set(sc.keys()) == {"result"} and isinstance(sc["result"], (dict, list)):
            return sc["result"]
        return sc
    raise AssertionError(f"MCP tool result did not contain valid JSON: {result!r}")


# ---------------------------------------------------------------------------
# Autouse Safety Guards (Zero Pi Mutation, Zero Real External Network, Zero MCP Drift)
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def pi_and_network_safety_guard(monkeypatch: pytest.MonkeyPatch):
    """Block unmocked SSH/SCP/RSYNC/SFTP to non-loopback hosts and external network calls."""
    monkeypatch.setenv("PI_HOST", "127.0.0.1")
    monkeypatch.setenv("PI_USER", "e2e_mock_bot")
    monkeypatch.setenv("PI_STOCK_DIR", "/tmp/e2e_nonexistent_pi_dir")
    monkeypatch.setenv("GEMINI_API_KEY", "e2e-mock-gemini-key")
    monkeypatch.setenv("DISCORD_BOT_TOKEN", "e2e-mock-discord-token")
    monkeypatch.setenv("DISCORD_CHANNEL_ID", "0000000000")

    orig_run = subprocess.run
    orig_popen = subprocess.Popen
    orig_create_conn = socket.create_connection

    def _decode_cmd_item(item: Any) -> str:
        if isinstance(item, bytearray):
            return os.fsdecode(bytes(item))
        if isinstance(item, (bytes, os.PathLike)):
            return os.fsdecode(item)
        return str(item)

    def _check_subprocess(
        cmd: Any, shell: bool = False, executable: Any = None
    ) -> None:
        exe_str = _decode_cmd_item(executable) if executable is not None else None
        exe_name = Path(exe_str).name.lower() if exe_str else ""
        if isinstance(cmd, (list, tuple)):
            tokens = [_decode_cmd_item(x) for x in cmd]
            raw_text = " ".join(tokens)
            if shell and tokens:
                _check_shell_text(tokens[0], raw_text=raw_text, depth=0)
                return
            _check_token_list(tokens, raw_text=raw_text, depth=0)
            if exe_str and exe_name in (_SSH_TOOLS | _SHELL_BINS | {"env"}):
                override_tokens = [exe_str, *tokens[1:]] if tokens else [exe_str]
                _check_token_list(
                    override_tokens,
                    raw_text=f"{exe_str} {raw_text}".strip(),
                    depth=0,
                )
            return
        cmd_str = _decode_cmd_item(cmd)
        _check_shell_text(cmd_str, raw_text=cmd_str, depth=0)
        if not shell and exe_str and exe_name in (_SSH_TOOLS | _SHELL_BINS | {"env"}):
            _check_token_list(
                [exe_str],
                raw_text=f"{exe_str} {cmd_str}".strip(),
                depth=0,
            )

    def _extract_popen_exec_and_shell(
        args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> tuple[Any, bool]:
        executable = (
            kwargs.get("executable")
            if "executable" in kwargs
            else (args[1] if len(args) >= 2 else None)
        )
        shell = (
            bool(kwargs["shell"])
            if "shell" in kwargs
            else (bool(args[7]) if len(args) >= 8 else False)
        )
        return executable, shell

    def guarded_run(*popenargs: Any, **kwargs: Any):
        cmd = popenargs[0] if popenargs else kwargs.get("args")
        executable, shell = _extract_popen_exec_and_shell(popenargs[1:], kwargs)
        _check_subprocess(cmd, shell=shell, executable=executable)
        return orig_run(*popenargs, **kwargs)

    class GuardedPopen(orig_popen):  # type: ignore[misc]
        def __init__(self, *popenargs: Any, **kwargs: Any):
            cmd = popenargs[0] if popenargs else kwargs.get("args")
            executable, shell = _extract_popen_exec_and_shell(popenargs[1:], kwargs)
            _check_subprocess(cmd, shell=shell, executable=executable)
            super().__init__(*popenargs, **kwargs)

    def guarded_create_connection(address: tuple[str, int], *args: Any, **kwargs: Any):
        host = str(address[0]) if address else ""
        if not _is_loopback_host(host) or any(
            dom in host for dom in BLOCKED_EXTERNAL_DOMAINS if dom
        ):
            raise AssertionError(
                f"SAFETY VIOLATION: Unmocked outbound connection to '{host}'"
            )
        return orig_create_conn(address, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", guarded_run)
    monkeypatch.setattr(subprocess, "Popen", GuardedPopen)
    monkeypatch.setattr(socket, "create_connection", guarded_create_connection)


@pytest.fixture(scope="session", autouse=True)
def mcp_config_integrity_guard():
    """Ensure sibling MCP server configs in mcp_config.json remain byte-identical."""
    baseline: dict[str, Any] = {}
    if MCP_CONFIG_PATH.exists():
        data = json.loads(MCP_CONFIG_PATH.read_text(encoding="utf-8"))
        servers = data.get("mcpServers", {})
        for key in ("stock-sqlite-mcp", "twstock-ops-mcp"):
            if key in servers:
                baseline[key] = json.dumps(servers[key], sort_keys=True)
    yield
    if MCP_CONFIG_PATH.exists() and baseline:
        after = json.loads(MCP_CONFIG_PATH.read_text(encoding="utf-8"))
        after_servers = after.get("mcpServers", {})
        for key, expected_json in baseline.items():
            assert key in after_servers, f"Sibling MCP '{key}' removed from mcp_config.json!"
            actual_json = json.dumps(after_servers[key], sort_keys=True)
            assert actual_json == expected_json, (
                f"Sibling MCP '{key}' mutated in mcp_config.json!"
            )


# ---------------------------------------------------------------------------
# Reference SQLite Schema (100% matching Pi db_init.py) & Isolation Fixtures
# ---------------------------------------------------------------------------


def create_reference_schema(
    db_path: Path | str, initial_capital: float = 1_000_000.0
) -> Path:
    """Create the 4 Pi-compatible tables + indexes matching remote db_init.py."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    now_str = "2026-11-20 15:30:00"
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS stocks (
                    stock_id TEXT PRIMARY KEY,
                    stock_name TEXT NOT NULL,
                    market TEXT,
                    industry TEXT,
                    is_active BOOLEAN DEFAULT 1,
                    updated_at DATETIME
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    stock_id TEXT NOT NULL REFERENCES stocks(stock_id),
                    status TEXT NOT NULL,
                    status_updated_at DATETIME,
                    trigger_date TEXT,
                    trigger_close REAL,
                    trigger_turnover REAL,
                    trigger_volume_lots INTEGER,
                    support_price REAL,
                    ma20_slope REAL,
                    watch_days INTEGER DEFAULT 1,
                    last_check_date TEXT,
                    ai_score INTEGER,
                    ai_rationale TEXT,
                    quant_score REAL DEFAULT 0.0,
                    factor_details TEXT DEFAULT '',
                    strategy_type TEXT DEFAULT 'MOMENTUM',
                    stop_loss_price REAL,
                    breakeven_threshold REAL DEFAULT 0.05,
                    max_open_gap_pct REAL DEFAULT 0.02,
                    time_stop_days INTEGER DEFAULT 5,
                    ref_price REAL,
                    order_lots INTEGER DEFAULT 1,
                    approved_at DATETIME,
                    entry_date TEXT,
                    entry_price REAL,
                    slippage_pts REAL DEFAULT 0.0,
                    peak_price REAL,
                    trough_price REAL,
                    is_breakeven_active BOOLEAN DEFAULT 0,
                    exit_date TEXT,
                    exit_price REAL,
                    exit_reason TEXT,
                    holding_days INTEGER DEFAULT 0,
                    gross_pnl REAL,
                    fee_and_tax REAL,
                    net_pnl REAL,
                    return_pct REAL
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_trades_status ON trades(status);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_trades_stock_status ON trades(stock_id, status);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_trades_exit_date ON trades(exit_date);"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS daily_quotes (
                    date TEXT,
                    stock_id TEXT,
                    open REAL,
                    high REAL,
                    low REAL,
                    close REAL,
                    volume INTEGER,
                    value INTEGER,
                    foreign_buy_shares INTEGER DEFAULT 0,
                    trust_buy_shares INTEGER DEFAULT 0,
                    dealer_buy_shares INTEGER DEFAULT 0,
                    margin_balance INTEGER,
                    margin_change INTEGER,
                    PRIMARY KEY (date, stock_id)
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_quotes_stock_date ON daily_quotes(stock_id, date DESC);"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS account (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    initial_cash REAL,
                    available_cash REAL,
                    updated_at TEXT
                );
                """
            )
            conn.execute(
                """
                INSERT OR IGNORE INTO account (id, initial_cash, available_cash, updated_at)
                VALUES (1, ?, ?, ?)
                """,
                (initial_capital, initial_capital, now_str),
            )
    finally:
        conn.close()
    return path


def create_research_cache_marker(research_db: Path) -> str:
    """Create a local research cache DB marker table to verify sync_from_pi isolation."""
    research_db.parent.mkdir(parents=True, exist_ok=True)
    marker = "e2e_research_marker_v1"
    conn = sqlite3.connect(str(research_db))
    try:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS backtest_cache (
                    cache_key TEXT PRIMARY KEY,
                    payload TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                "INSERT OR REPLACE INTO backtest_cache VALUES (?, ?, ?)",
                (marker, '{"note":"do_not_overwrite"}', "2026-11-23T00:00:00Z"),
            )
    finally:
        conn.close()
    return marker


@pytest.fixture
def isolated_db_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> dict[str, Path]:
    """Provide isolated tmp_path paths for trading.db and research_cache.db."""
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    trading_db = data_dir / "trading.db"
    research_cache_db = data_dir / "research_cache.db"
    monkeypatch.setenv("DB_PATH", str(trading_db))
    monkeypatch.setenv("RESEARCH_CACHE_DB_PATH", str(research_cache_db))
    return {"trading_db": trading_db, "research_cache_db": research_cache_db}


@pytest.fixture
def isolated_config(
    tmp_path: Path,
    isolated_db_paths: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
):
    """Reload core.config against isolated tmp_path DBs and deterministic defaults."""
    monkeypatch.setenv("INITIAL_CAPITAL", "1000000.0")
    monkeypatch.setenv("MIN_BROKER_FEE", "20.0")
    monkeypatch.setenv("FORCE_ALL_STRATEGIES", "true")
    reload_config = load_symbol("core.config", "reload_config")
    return reload_config()


@pytest.fixture
def e2e_db(isolated_db_paths: dict[str, Path]) -> dict[str, Any]:
    """Initialize trading.db via core.data_manager.init_db and seed research_cache.db marker."""
    init_db = load_symbol("core.data_manager", "init_db")
    trading_db = Path(init_db(isolated_db_paths["trading_db"]))
    marker = create_research_cache_marker(isolated_db_paths["research_cache_db"])
    return {
        "trading_db": trading_db,
        "research_cache_db": isolated_db_paths["research_cache_db"],
        "research_marker": marker,
    }


@pytest.fixture
def isolated_plugins_sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Copy repo plugins/ into tmp_path/plugins_sandbox so strategy save/reload never dirties repo."""
    src_plugins = REPO_ROOT / "plugins"
    dst_plugins = tmp_path / "plugins_sandbox"
    if src_plugins.exists():
        shutil.copytree(src_plugins, dst_plugins)
    else:
        (dst_plugins / "screeners").mkdir(parents=True, exist_ok=True)
        (dst_plugins / "executions").mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("PLUGINS_DIR", str(dst_plugins))
    # Also redirect web.server plugin directory if module already loaded
    if "web.server" in sys.modules:
        ws = sys.modules["web.server"]
        for attr in ("PLUGINS_DIR", "plugins_dir"):
            if hasattr(ws, attr):
                monkeypatch.setattr(ws, attr, dst_plugins)
    return dst_plugins


# ---------------------------------------------------------------------------
# Deterministic Synthetic TWSE Market & Edge-Case Generators
# ---------------------------------------------------------------------------


def trading_dates(start: str = "2026-09-01", count: int = 45) -> list[str]:
    """Generate Mon-Fri YYYY-MM-DD trading date strings."""
    cur = datetime.strptime(start, "%Y-%m-%d")
    out: list[str] = []
    while len(out) < count:
        if cur.weekday() < 5:
            out.append(cur.strftime("%Y-%m-%d"))
        cur += timedelta(days=1)
    return out


def _base_rows(
    stock_id: str,
    dates: list[str],
    closes: list[float],
    opens: list[float] | None = None,
    highs: list[float] | None = None,
    lows: list[float] | None = None,
    volumes: list[int] | None = None,
    foreign: list[int] | None = None,
    trust: list[int] | None = None,
    dealer: list[int] | None = None,
    margin_bal: list[int | None] | None = None,
    margin_chg: list[int | None] | None = None,
) -> pd.DataFrame:
    n = len(dates)
    opens_v = opens if opens is not None else [round(c * 0.995, 2) for c in closes]
    highs_v = highs if highs is not None else [round(max(o, c) * 1.004, 2) for o, c in zip(opens_v, closes)]
    lows_v = lows if lows is not None else [round(min(o, c) * 0.996, 2) for o, c in zip(opens_v, closes)]
    vols_v = volumes if volumes is not None else [2_500_000] * n
    vals_v = [int(round(c * v)) for c, v in zip(closes, vols_v)]
    f_v = foreign if foreign is not None else [100_000] * n
    t_v = trust if trust is not None else [80_000] * n
    d_v = dealer if dealer is not None else [20_000] * n
    mb_v = margin_bal if margin_bal is not None else [1000 - i * 5 for i in range(n)]
    mc_v = margin_chg if margin_chg is not None else [-5] * n

    return pd.DataFrame(
        {
            "date": dates,
            "stock_id": [stock_id] * n,
            "open": opens_v,
            "high": highs_v,
            "low": lows_v,
            "close": closes,
            "volume": vols_v,
            "value": vals_v,
            "foreign_buy_shares": f_v,
            "trust_buy_shares": t_v,
            "dealer_buy_shares": d_v,
            "margin_balance": mb_v,
            "margin_change": mc_v,
        }
    )


def make_0050_series(dates: list[str], mode: str = "bull") -> pd.DataFrame:
    """Create 0050 benchmark series for bull, bear, bull_bear_bull, or holiday_dedup modes."""
    n = len(dates)
    if mode == "bull":
        closes = [round(80.0 + i * 0.4, 2) for i in range(n)]
        vols = [10_000_000] * n
    elif mode == "bear":
        closes = [round(105.0 - i * 0.5, 2) for i in range(n)]
        vols = [10_000_000] * n
    elif mode == "bull_bear_bull":
        closes = []
        for i in range(n):
            if i < 25:
                closes.append(round(85.0 + i * 0.45, 2))
            elif i < 40:
                closes.append(round(96.0 - (i - 25) * 1.1, 2))
            else:
                closes.append(round(80.0 + (i - 40) * 1.1, 2))
        vols = [10_000_000] * n
    elif mode == "holiday_dedup":
        closes = [round(82.0 + i * 0.35, 2) for i in range(n)]
        vols = [9_500_000] * n
        # Inject 3 consecutive identical close & volume > 0 rows in the middle
        if n >= 12:
            for idx in (10, 11, 12):
                closes[idx] = closes[9]
                vols[idx] = vols[9]
    else:
        raise ValueError(f"Unknown 0050 mode: {mode}")

    return _base_rows(
        "0050",
        dates,
        closes,
        volumes=vols,
        foreign=[0] * n,
        trust=[0] * n,
        dealer=[0] * n,
        margin_bal=[None] * n,
        margin_chg=[None] * n,
    )


def make_momentum_stock(
    stock_id: str, dates: list[str], tier: str = "strong", outlier: bool = False
) -> pd.DataFrame:
    """Synthetic MOMENTUM candidate passing liquidity, price, MA20 trend, and upper-shadow rules."""
    n = len(dates)
    base = 70.0 if tier == "strong" else (55.0 if tier == "mid" else 42.0)
    step = 0.55 if tier == "strong" else (0.30 if tier == "mid" else 0.15)
    closes = [round(base + i * step, 2) for i in range(n)]
    opens = [round(c * 0.992, 2) for c in closes]
    highs = [round(c * 1.004, 2) for c in closes]
    lows = [round(o * 0.996, 2) for o in opens]
    vols = [3_200_000 if tier == "strong" else (2_800_000 if tier == "mid" else 3_800_000)] * n
    if outlier:
        f_shares = [25_000_000] * n
        t_shares = [18_000_000] * n
        m_chg = [-500] * n
    elif tier == "strong":
        f_shares = [450_000] * n
        t_shares = [320_000] * n
        m_chg = [-30] * n
    elif tier == "mid":
        f_shares = [180_000] * n
        t_shares = [120_000] * n
        m_chg = [-10] * n
    else:
        f_shares = [60_000] * n
        t_shares = [40_000] * n
        m_chg = [5] * n

    return _base_rows(
        stock_id,
        dates,
        closes,
        opens=opens,
        highs=highs,
        lows=lows,
        volumes=vols,
        foreign=f_shares,
        trust=t_shares,
        dealer=[25_000] * n,
        margin_bal=[1200 - i * 10 for i in range(n)],
        margin_chg=m_chg,
    )


def make_pretrigger_momentum_stock(
    stock_id: str,
    dates: list[str],
    base_price: float = 70.0,
    trigger_last: bool = True,
    inst_scale: float = 1.0,
) -> pd.DataFrame:
    """Momentum candidate that stays non-triggering (black-K) on 0..n-2 and triggers ONLY on dates[-1] when trigger_last=True."""
    n = len(dates)
    closes = [round(base_price + (i % 3) * 0.1, 2) for i in range(n)]
    opens = [round(c * 1.015, 2) for c in closes]  # black K on 0..n-2 -> MOMENTUM=False
    highs = [round(o * 1.022, 2) for o in opens]   # ~4.7% daily TR -> 2*ATR > 8.5% cap
    lows = [round(c * 0.975, 2) for c in closes]
    if trigger_last and n >= 1:
        closes[-1] = round(base_price * 1.055, 2)
        opens[-1] = round(base_price * 1.01, 2)
        highs[-1] = round(closes[-1] * 1.004, 2)
        lows[-1] = round(opens[-1] * 0.996, 2)
    vol = 5_500_000 if base_price < 50.0 else 3_500_000
    return _base_rows(
        stock_id,
        dates,
        closes,
        opens=opens,
        highs=highs,
        lows=lows,
        volumes=[vol] * n,
        foreign=[int(round(450_000 * inst_scale))] * n,
        trust=[int(round(320_000 * inst_scale))] * n,
        dealer=[int(round(25_000 * inst_scale))] * n,
        margin_bal=[1200 - i * 10 for i in range(n)],
        margin_chg=[-30] * n,
    )


def make_trust_breakout_stock(stock_id: str, dates: list[str]) -> pd.DataFrame:
    """20d flat consolidation followed by trust accumulation + 20d high volume breakout on last day."""
    n = len(dates)
    closes = [round(78.0 + (i % 3) * 0.5, 2) for i in range(n)]
    opens = [round(c - 0.3, 2) for c in closes]
    highs = [round(c + 0.4, 2) for c in closes]
    lows = [round(o - 0.3, 2) for o in opens]
    vols = [1_200_000] * n
    trust = [20_000] * n
    for idx in range(max(0, n - 5), n):
        trust[idx] = 300_000
    # Final signal bar: 20d high breakout with vol_ratio ~ 2.2
    closes[-1] = 84.5
    opens[-1] = 80.5
    highs[-1] = 85.0
    lows[-1] = 80.2
    vols[-1] = 2_650_000

    return _base_rows(
        stock_id,
        dates,
        closes,
        opens=opens,
        highs=highs,
        lows=lows,
        volumes=vols,
        foreign=[120_000] * n,
        trust=trust,
        dealer=[15_000] * n,
        margin_bal=[900 - i * 4 for i in range(n)],
        margin_chg=[-8] * n,
    )


def make_pullback_20ma_stock(stock_id: str, dates: list[str]) -> pd.DataFrame:
    """Rising 20MA with controlled pullback to 0~3.5% bias, Taiwan red-K (close>=open), low vol."""
    n = len(dates)
    closes = []
    for i in range(n):
        if i < n - 5:
            closes.append(round(62.0 + i * 0.75, 2))
        else:
            # Pull back smoothly toward rising MA20
            peak = 62.0 + (n - 6) * 0.75
            closes.append(round(peak - (i - (n - 6)) * 0.9, 2))
    # Compute last-day MA20 to guarantee 0 < bias_ma20 <= 2.5%
    ma20_approx = sum(closes[-20:-1]) / 19.0
    target_close = round(ma20_approx * 1.015, 2)
    closes[-1] = target_close
    opens = [round(c - 0.3, 2) for c in closes]
    opens[-1] = round(target_close - 0.5, 2)  # Taiwan red-K: close >= open
    highs = [round(c + 0.4, 2) for c in closes]
    lows = [round(o - 0.3, 2) for o in opens]
    vols = [2_500_000] * n
    vols[-1] = 2_150_000  # value ~ 164.5M >= 150M, avg_turnover_20d ~ 187.3M, vol_ratio ~ 0.88 <= 1.35

    return _base_rows(
        stock_id,
        dates,
        closes,
        opens=opens,
        highs=highs,
        lows=lows,
        volumes=vols,
        foreign=[150_000] * n,
        trust=[90_000] * n,
        dealer=[10_000] * n,
        margin_bal=[1000 - i * 5 for i in range(n)],
        margin_chg=[-6] * n,
    )


def make_vcp_breakout_stock(stock_id: str, dates: list[str]) -> pd.DataFrame:
    """Prior 10d tight range <= 12%, prior 5d vol contraction, breakout > prior_high_10d with >=2% body."""
    n = len(dates)
    closes = [round(98.0 + (i % 4) * 0.8, 2) for i in range(n)]
    opens = [round(c - 0.4, 2) for c in closes]
    highs = [round(c + 0.6, 2) for c in closes]
    lows = [round(c - 0.8, 2) for c in closes]
    vols = [2_200_000] * n
    # Prior 10 days (t-10..t-1): tight [98.5, 104.0]
    for idx in range(max(0, n - 11), n - 1):
        closes[idx] = 101.0 + (idx % 2) * 1.0
        opens[idx] = 100.5
        highs[idx] = 104.0
        lows[idx] = 98.5
    # Prior 5 days (t-5..t-1): contracted volume
    for idx in range(max(0, n - 6), n - 1):
        vols[idx] = 950_000
    # Signal bar (t): breakout > 104.0 with k_body_pct >= 2.0% & 1.5 <= vol_ratio <= 3.5
    opens[-1] = 103.5
    closes[-1] = 108.5
    highs[-1] = 109.0
    lows[-1] = 103.2
    vols[-1] = 3_600_000

    return _base_rows(
        stock_id,
        dates,
        closes,
        opens=opens,
        highs=highs,
        lows=lows,
        volumes=vols,
        foreign=[220_000] * n,
        trust=[150_000] * n,
        dealer=[30_000] * n,
        margin_bal=[1100 - i * 3 for i in range(n)],
        margin_chg=[-5] * n,
    )


def make_reversal_stock(stock_id: str, dates: list[str]) -> pd.DataFrame:
    """Sharp 5d drop (bias_ma5 <= -10%), 3d margin contraction < 0, today inst > 0, value >= 1.5e8."""
    n = len(dates)
    closes = [62.0] * n
    if n >= 5:
        closes[-5:] = [62.0, 61.0, 59.0, 58.0, 50.0]  # MA5=58.0, bias_ma5=-13.79%
    opens = [round(c + 0.5, 2) for c in closes]
    opens[-1] = 51.0
    highs = [round(max(o, c) + 0.5, 2) for o, c in zip(opens, closes)]
    lows = [round(min(o, c) - 0.5, 2) for o, c in zip(opens, closes)]
    vols = [2_000_000] * n
    vols[-1] = 4_000_000  # value = 200_000_000 >= 150_000_000
    m_chg = [-10] * n
    if n >= 3:
        m_chg[-3:] = [-200, -250, -300]

    return _base_rows(
        stock_id,
        dates,
        closes,
        opens=opens,
        highs=highs,
        lows=lows,
        volumes=vols,
        foreign=[280_000] * n,
        trust=[120_000] * n,
        dealer=[10_000] * n,
        margin_bal=[1500 - i * 20 for i in range(n)],
        margin_chg=m_chg,
    )


def make_zscore_edge_pool(dates: list[str]) -> pd.DataFrame:
    """Edge-case universe: suspended (vol=0), NULL/NaN margin, explicit 0 margin, out-of-range price, low value, warrant."""
    n = len(dates)
    frames = [
        # (a) Suspended / zero-volume ticker
        _base_rows(
            "9901",
            dates,
            [60.0] * n,
            opens=[60.0] * n,
            highs=[60.0] * n,
            lows=[60.0] * n,
            volumes=[0] * n,
            foreign=[0] * n,
            trust=[0] * n,
            dealer=[0] * n,
            margin_bal=[500] * n,
            margin_chg=[0] * n,
        ),
        # (b) Non-marginable / missing MI_MARGN ticker (NaN/None)
        _base_rows(
            "9902",
            dates,
            [round(50.0 + i * 0.3, 2) for i in range(n)],
            volumes=[3_500_000] * n,
            foreign=[200_000] * n,
            trust=[150_000] * n,
            margin_bal=[None] * n,
            margin_chg=[None] * n,
        ),
        # (c) Explicit zero margin change ticker
        _base_rows(
            "9903",
            dates,
            [round(52.0 + i * 0.35, 2) for i in range(n)],
            volumes=[3_500_000] * n,
            foreign=[200_000] * n,
            trust=[150_000] * n,
            margin_bal=[500] * n,
            margin_chg=[0] * n,
        ),
        # (d) Out-of-range low price (< 25.0)
        _base_rows(
            "9904",
            dates,
            [18.0] * n,
            volumes=[10_000_000] * n,
        ),
        # (e) Low liquidity (< 150M TWD)
        _base_rows(
            "9905",
            dates,
            [65.0] * n,
            volumes=[300_000] * n,
        ),
        # (f) Non-4-digit warrant code
        _base_rows(
            "031234",
            dates,
            [35.0] * n,
            volumes=[5_000_000] * n,
        ),
    ]
    return pd.concat(frames, ignore_index=True)


def append_execution_bars(
    base_quotes: pd.DataFrame,
    scenario: str,
    ref_close: float,
    stop_loss: float,
    start_date: str | None = None,
) -> pd.DataFrame:
    """Append deterministic t+1..t+10 OHLCV bars to exercise every execution lifecycle scenario."""
    stock_id = str(base_quotes["stock_id"].iloc[-1])
    last_dt = start_date or str(base_quotes["date"].iloc[-1])
    next_dt = (datetime.strptime(last_dt, "%Y-%m-%d") + timedelta(days=1)).strftime(
        "%Y-%m-%d"
    )
    fut_dates = trading_dates(next_dt, 10)
    rows: list[dict[str, Any]] = []

    def _bar(dt: str, o: float, h: float, l: float, c: float, vol: int = 3_000_000):
        rows.append(
            {
                "date": dt,
                "stock_id": stock_id,
                "open": round(o, 2),
                "high": round(h, 2),
                "low": round(l, 2),
                "close": round(c, 2),
                "volume": vol,
                "value": int(round(c * vol)),
                "foreign_buy_shares": 100_000,
                "trust_buy_shares": 50_000,
                "dealer_buy_shares": 10_000,
                "margin_balance": 800,
                "margin_change": -5,
            }
        )

    if scenario == "normal_fill":
        _bar(fut_dates[0], ref_close * 1.005, ref_close * 1.02, ref_close * 0.995, ref_close * 1.01)
        for dt in fut_dates[1:]:
            _bar(dt, ref_close * 1.01, ref_close * 1.025, ref_close * 1.00, ref_close * 1.015)
    elif scenario == "limit_up_skip":
        _bar(fut_dates[0], ref_close * 1.098, ref_close * 1.098, ref_close * 1.098, ref_close * 1.098)
        for dt in fut_dates[1:]:
            _bar(dt, ref_close * 1.098, ref_close * 1.10, ref_close * 1.085, ref_close * 1.090)
    elif scenario == "gap_down_skip":
        _bar(fut_dates[0], ref_close * 0.96, ref_close * 0.965, ref_close * 0.94, ref_close * 0.95)
        for dt in fut_dates[1:]:
            _bar(dt, ref_close * 0.95, ref_close * 0.96, ref_close * 0.94, ref_close * 0.95)
    elif scenario == "pullback_fill":
        # Open +2.8% (>2% gap -> WAITING_PULLBACK), intraday low +0.8% (in +0.5%..+1.5% zone)
        _bar(fut_dates[0], ref_close * 1.028, ref_close * 1.032, ref_close * 1.008, ref_close * 1.015)
        for dt in fut_dates[1:]:
            _bar(dt, ref_close * 1.015, ref_close * 1.02, ref_close * 1.005, ref_close * 1.01)
    elif scenario == "pullback_timeout":
        # Open +3.5%, low +2.4% (never touches +0.5%..+1.5%), close < open (black-K) so skipped stock never re-triggers
        _bar(fut_dates[0], ref_close * 1.035, ref_close * 1.04, ref_close * 1.024, ref_close * 1.030)
        for dt in fut_dates[1:]:
            _bar(dt, ref_close * 1.032, ref_close * 1.035, ref_close * 1.02, ref_close * 1.025)
    elif scenario == "stop_loss":
        _bar(fut_dates[0], ref_close * 1.002, ref_close * 1.01, ref_close * 0.995, ref_close * 1.00)
        _bar(fut_dates[1], ref_close * 0.99, ref_close * 0.995, stop_loss * 0.985, stop_loss * 0.99)
        for dt in fut_dates[2:]:
            _bar(dt, stop_loss * 0.99, stop_loss * 1.0, stop_loss * 0.98, stop_loss * 0.99)
    elif scenario == "limit_down_trap":
        _bar(fut_dates[0], ref_close * 1.002, ref_close * 1.01, ref_close * 0.995, ref_close * 1.00)
        # Limit down locked (-9.8%): high == low == close
        ld = round(ref_close * 0.902, 2)
        _bar(fut_dates[1], ld, ld, ld, ld, vol=100_000)
        # Next day unlocks -> exits
        _bar(fut_dates[2], ld * 0.99, ld * 1.01, ld * 0.98, ld * 0.99)
        for dt in fut_dates[3:]:
            _bar(dt, ld * 0.99, ld * 1.00, ld * 0.98, ld * 0.99)
    elif scenario == "breakeven_exit":
        _bar(fut_dates[0], ref_close * 1.002, ref_close * 1.01, ref_close * 0.998, ref_close * 1.005)
        # Peak +6% then drop to <= entry * 1.002
        _bar(fut_dates[1], ref_close * 1.01, ref_close * 1.062, ref_close * 1.008, ref_close * 1.05)
        _bar(fut_dates[2], ref_close * 1.03, ref_close * 1.035, ref_close * 1.001, ref_close * 1.002)
        for dt in fut_dates[3:]:
            _bar(dt, ref_close * 0.98, ref_close * 0.985, ref_close * 0.96, ref_close * 0.965)
    elif scenario == "trailing_10ma":
        _bar(fut_dates[0], ref_close * 1.002, ref_close * 1.015, ref_close * 0.998, ref_close * 1.01)
        _bar(fut_dates[1], ref_close * 1.02, ref_close * 1.092, ref_close * 1.015, ref_close * 1.085)
        for idx, mult in enumerate((1.088, 1.092, 1.096, 1.100)):
            _bar(
                fut_dates[2 + idx],
                ref_close * (1.080 + idx * 0.005),
                ref_close * (1.095 + idx * 0.005),
                ref_close * (1.065 + idx * 0.005),
                ref_close * mult,
            )
        _bar(fut_dates[6], ref_close * 1.03, ref_close * 1.035, ref_close * 1.015, ref_close * 1.018)
        for dt in fut_dates[7:]:
            _bar(dt, ref_close * 1.02, ref_close * 1.022, ref_close * 0.995, ref_close * 1.00)
    elif scenario == "trailing_5ma":
        _bar(fut_dates[0], ref_close * 1.002, ref_close * 1.012, ref_close * 0.998, ref_close * 1.01)
        _bar(fut_dates[1], ref_close * 1.02, ref_close * 1.072, ref_close * 1.015, ref_close * 1.065)
        _bar(fut_dates[2], ref_close * 1.06, ref_close * 1.075, ref_close * 1.05, ref_close * 1.065)
        _bar(fut_dates[3], ref_close * 1.065, ref_close * 1.08, ref_close * 1.055, ref_close * 1.07)
        _bar(fut_dates[4], ref_close * 1.025, ref_close * 1.03, ref_close * 1.015, ref_close * 1.018)
        for dt in fut_dates[5:]:
            _bar(dt, ref_close * 1.015, ref_close * 1.02, ref_close * 0.99, ref_close * 0.995)
    elif scenario == "time_stop":
        _bar(fut_dates[0], ref_close * 1.002, ref_close * 1.01, ref_close * 0.998, ref_close * 1.002)
        # Flat/slightly below entry for 5+ days (no profit -> no extension)
        for dt in fut_dates[1:]:
            _bar(dt, ref_close * 0.995, ref_close * 1.00, ref_close * 0.988, ref_close * 0.992)
    elif scenario == "time_stop_extend":
        _bar(fut_dates[0], ref_close * 1.002, ref_close * 1.01, ref_close * 0.998, ref_close * 1.008)
        for dt in fut_dates[1:6]:
            _bar(dt, ref_close * 1.01, ref_close * 1.022, ref_close * 1.005, ref_close * 1.018)
        for dt in fut_dates[6:]:
            _bar(dt, ref_close * 1.015, ref_close * 1.025, ref_close * 1.01, ref_close * 1.02)
    elif scenario == "same_day_stop_and_be":
        _bar(fut_dates[0], ref_close * 1.002, ref_close * 1.01, ref_close * 0.998, ref_close * 1.005)
        # Single bar hits BOTH +6% high AND <= stop_loss low
        _bar(fut_dates[1], ref_close * 1.01, ref_close * 1.065, stop_loss * 0.98, stop_loss * 0.99)
        for dt in fut_dates[2:]:
            _bar(dt, stop_loss * 0.99, stop_loss * 1.0, stop_loss * 0.98, stop_loss * 0.99)
    else:
        raise ValueError(f"Unknown execution scenario: {scenario}")

    return pd.concat([base_quotes, pd.DataFrame(rows)], ignore_index=True)


def insert_quotes_df(db_path: Path | str, df: pd.DataFrame) -> None:
    """Insert synthetic stocks + daily_quotes DataFrame into an initialized trading.db."""
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA foreign_keys=ON;")
        with conn:
            for sid in df["stock_id"].unique():
                conn.execute(
                    """
                    INSERT OR IGNORE INTO stocks (stock_id, stock_name, market, industry, is_active, updated_at)
                    VALUES (?, ?, '上市', '半導體業', 1, '2026-11-20 15:30:00')
                    """,
                    (str(sid), f"Stock_{sid}"),
                )
            cols = [
                "date",
                "stock_id",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "value",
                "foreign_buy_shares",
                "trust_buy_shares",
                "dealer_buy_shares",
                "margin_balance",
                "margin_change",
            ]
            records = []
            for row in df[cols].itertuples(index=False, name=None):
                cleaned = tuple(
                    None if (isinstance(v, float) and math.isnan(v)) else v for v in row
                )
                records.append(cleaned)
            conn.executemany(
                f"INSERT OR REPLACE INTO daily_quotes ({','.join(cols)}) VALUES ({','.join('?' for _ in cols)})",
                records,
            )
    finally:
        conn.close()


def seed_legacy_pi_rows(db_path: Path | str) -> None:
    """Seed legacy Pi BROKEN/EXPIRED trades, Chinese exit_reason, 0-chip day, and extra tables."""
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA foreign_keys=ON;")
        with conn:
            for sid, name in (("2330", "台積電"), ("2317", "鴻海"), ("2454", "聯發科"), ("2603", "長榮")):
                conn.execute(
                    "INSERT OR IGNORE INTO stocks (stock_id, stock_name, market, industry, is_active, updated_at) VALUES (?, ?, '上市', '電子', 1, '2026-11-20 15:30:00')",
                    (sid, name),
                )
            # Legacy extra tables present on Pi
            conn.execute("CREATE TABLE IF NOT EXISTS watchlist (stock_id TEXT PRIMARY KEY);")
            conn.execute("CREATE TABLE IF NOT EXISTS candidates (stock_id TEXT PRIMARY KEY);")
            # Legacy BROKEN / EXPIRED rows + Chinese exit_reason + active rows
            conn.execute(
                """
                INSERT INTO trades (stock_id, status, trigger_date, ref_price, stop_loss_price, order_lots, strategy_type, exit_reason)
                VALUES ('2317', 'BROKEN', '2026-10-01', 150.0, 140.0, 1, 'MOMENTUM', '系統異常中斷')
                """
            )
            conn.execute(
                """
                INSERT INTO trades (stock_id, status, trigger_date, ref_price, stop_loss_price, order_lots, strategy_type, exit_reason)
                VALUES ('2454', 'EXPIRED', '2026-10-02', 900.0, 840.0, 1, 'MOMENTUM', '逾期未觸發')
                """
            )
            conn.execute(
                """
                INSERT INTO trades (stock_id, status, trigger_date, entry_date, entry_price, exit_date, exit_price, exit_reason, order_lots, strategy_type, gross_pnl, fee_and_tax, net_pnl, return_pct)
                VALUES ('2603', 'CLOSED', '2026-10-05', '2026-10-06', 100.0, '2026-10-12', 108.0, '移動停利(10MA)', 1, 'MOMENTUM', 8000.0, 500.0, 7500.0, 7.5)
                """
            )
            conn.execute(
                """
                INSERT INTO trades (stock_id, status, trigger_date, entry_date, entry_price, peak_price, stop_loss_price, order_lots, strategy_type, is_breakeven_active)
                VALUES ('2330', 'HOLDING', '2026-11-18', '2026-11-19', 100.0, 103.0, 93.0, 2, 'MOMENTUM', 0)
                """
            )
            # 0-chip quote day
            conn.execute(
                """
                INSERT OR REPLACE INTO daily_quotes (date, stock_id, open, high, low, close, volume, value, foreign_buy_shares, trust_buy_shares, dealer_buy_shares, margin_balance, margin_change)
                VALUES ('2026-11-20', '2330', 102.0, 104.0, 101.0, 103.0, 2000000, 206000000, 0, 0, 0, 1000, 0)
                """
            )
    finally:
        conn.close()


@pytest.fixture
def market_factory():
    """Bundle all deterministic synthetic market & edge-case builders."""
    return types.SimpleNamespace(
        trading_dates=trading_dates,
        make_0050_series=make_0050_series,
        make_momentum_stock=make_momentum_stock,
        make_pretrigger_momentum_stock=make_pretrigger_momentum_stock,
        make_trust_breakout_stock=make_trust_breakout_stock,
        make_pullback_20ma_stock=make_pullback_20ma_stock,
        make_vcp_breakout_stock=make_vcp_breakout_stock,
        make_reversal_stock=make_reversal_stock,
        make_zscore_edge_pool=make_zscore_edge_pool,
        append_execution_bars=append_execution_bars,
        insert_quotes_df=insert_quotes_df,
        seed_legacy_pi_rows=seed_legacy_pi_rows,
    )


# ---------------------------------------------------------------------------
# Boundary Mocks: FastAPI TestClient, Gemini, Pi SSH, TWSE HTTP, Discord, MCP
# ---------------------------------------------------------------------------


@pytest.fixture
def api_client(
    isolated_config: Any,
    isolated_db_paths: dict[str, Path],
    isolated_plugins_sandbox: Path,
):
    """FastAPI TestClient against web.server.app with async backtest polling helper."""
    from fastapi.testclient import TestClient  # lazy inside fixture

    server_mod = load_symbol("web.server")
    app = getattr(server_mod, "app")
    client = TestClient(app)

    def poll_backtest(
        payload: dict[str, Any], timeout: float = 15.0
    ) -> dict[str, Any]:
        resp = client.post("/api/backtest", json=payload)
        assert resp.status_code == 200, f"POST /api/backtest failed: {resp.text}"
        body = resp.json()
        assert body.get("status") == "accepted"
        task_id = body["taskId"]
        deadline = time.monotonic() + timeout
        last_data: dict[str, Any] = {}
        while time.monotonic() < deadline:
            prog = client.get("/api/tasks/progress", params={"taskId": task_id})
            assert prog.status_code == 200, f"Progress failed: {prog.text}"
            last_data = prog.json()
            if last_data.get("status") in ("completed", "error"):
                return last_data
            time.sleep(0.05)
        raise TimeoutError(f"Backtest task '{task_id}' did not complete: {last_data}")

    client.poll_backtest = poll_backtest  # type: ignore[attr-defined]
    return client


@pytest.fixture
def mock_gemini(monkeypatch: pytest.MonkeyPatch):
    """Deterministic fake google.genai.Client supporting valid, self-repair, smoke-fail, and diagnose modes."""
    VALID_SCREENER_CODE = '''from plugins.registry import register_screener, ScreenResult


@register_screener(
    name="AI_TEST_SCREENER",
    display_name="AI Test Screener",
    regime="ANY",
    max_slots=3,
    description="Deterministic AI generated test screener",
)
def evaluate(f, params=None):
    min_close = float((params or {}).get("min_close", 25.0))
    passed = f.close >= min_close and f.volume > 0 and f.value >= 100_000_000
    score = round(float(f.z_A or 0.0) + 1.0, 4)
    return ScreenResult(passed=bool(passed), score=score, reason="ai_ok" if passed else "below_threshold")
'''

    VALID_EXEC_CODE = '''from plugins.registry import register_execution, ExecutionPlugin


@register_execution(
    name="AI_TEST_EXEC",
    display_name="AI Test Execution",
    description="Deterministic AI generated test execution plugin",
)
class AiTestExec(ExecutionPlugin):
    def on_sizing(self, snapshot, equity, free_cash, config):
        stop = round(snapshot.close * 0.94, 2)
        lots = 1 if free_cash >= snapshot.close * 1000 * 1.02 else 0
        return {
            "order_lots": lots,
            "stop_loss_price": stop,
            "breakeven_threshold": 0.05,
            "max_open_gap_pct": 0.02,
            "time_stop_days": 5,
        }

    def on_entry_quote(self, trade, quote, config):
        return {"action": "FILL", "fill_price": quote["open"], "reason": "NORMAL_OPEN"}

    def on_position_quote(self, trade, quote, indicators, config):
        if quote["low"] <= trade["stop_loss_price"]:
            return {"action": "EXIT", "exit_price": trade["stop_loss_price"], "reason": "STOP_LOSS"}
        return {"action": "HOLD"}
'''

    SYNTAX_BROKEN_CODE = "def evaluate(f:\n    return None\n"
    RUNTIME_SMOKE_BROKEN_CODE = '''from plugins.registry import register_screener, ScreenResult


@register_screener(name="AI_BROKEN_RUNTIME", display_name="Broken Runtime", regime="ANY", max_slots=2)
def evaluate(f, params=None):
    _ = 1 / 0
    return ScreenResult(passed=True, score=1.0, reason="unreachable")
'''

    state = types.SimpleNamespace(
        mode="valid_screener",
        calls=[],
    )

    class _FakeModels:
        def generate_content(self, model: str, contents: Any, **kwargs: Any):
            call_idx = len(state.calls) + 1
            prompt_str = str(contents)
            state.calls.append({"attempt": call_idx, "model": model, "contents": prompt_str})

            if state.mode == "valid_screener":
                text = f"```python\n{VALID_SCREENER_CODE}\n```"
            elif state.mode == "valid_execution":
                text = f"```python\n{VALID_EXEC_CODE}\n```"
            elif state.mode == "bad_then_repaired":
                text = (
                    f"```python\n{SYNTAX_BROKEN_CODE}\n```"
                    if call_idx == 1
                    else f"```python\n{VALID_SCREENER_CODE}\n```"
                )
            elif state.mode == "always_invalid":
                text = f"```python\n{SYNTAX_BROKEN_CODE}\n```"
            elif state.mode == "smoke_fail":
                text = f"```python\n{RUNTIME_SMOKE_BROKEN_CODE}\n```"
            elif state.mode == "diagnose":
                text = json.dumps(
                    {
                        "diagnosis": "Win rate and drawdown show tight stop pressure on momentum entries.",
                        "recommendations": [
                            "Widen stop_loss ATR multiplier or enable RANK_HOLD_BUFFER",
                            "Verify commission and slippage impact on small lots",
                        ],
                        "suggested_code": VALID_SCREENER_CODE,
                    }
                )
            else:
                text = VALID_SCREENER_CODE
            return types.SimpleNamespace(text=text)

    class FakeGenaiClient:
        def __init__(self, api_key: str | None = None, **kwargs: Any):
            self.api_key = api_key
            self.models = _FakeModels()

    try:
        import google.genai as real_genai  # type: ignore

        monkeypatch.setattr(real_genai, "Client", FakeGenaiClient)
    except ImportError:
        fake_google = sys.modules.setdefault("google", types.ModuleType("google"))
        fake_genai = types.ModuleType("google.genai")
        fake_genai.Client = FakeGenaiClient  # type: ignore[attr-defined]
        fake_google.genai = fake_genai  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "google.genai", fake_genai)

    return state


@pytest.fixture
def mock_pi_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Simulated Raspberry Pi environment with WAL-mode pi_trading.db, backups, and health toggle."""
    pi_dir = tmp_path / "mock_pi_home" / "stock_system"
    pi_dir.mkdir(parents=True, exist_ok=True)
    pi_db = pi_dir / "trading.db"
    create_reference_schema(pi_db)

    # Seed WAL-mode uncheckpointed rows on Pi DB
    conn = sqlite3.connect(str(pi_db))
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA wal_autocheckpoint=0;")
    conn.execute(
        "INSERT OR IGNORE INTO stocks (stock_id, stock_name, market, industry, is_active, updated_at) VALUES ('2330', '台積電', '上市', '半導體', 1, '2026-11-20 15:30:00')"
    )
    conn.execute(
        "INSERT OR REPLACE INTO daily_quotes (date, stock_id, open, high, low, close, volume, value, foreign_buy_shares, trust_buy_shares, dealer_buy_shares, margin_balance, margin_change) VALUES ('2026-11-20', '2330', 100.0, 102.0, 99.5, 101.5, 3000000, 304500000, 200000, 100000, 10000, 1200, -10)"
    )
    conn.execute(
        "INSERT INTO trades (stock_id, status, trigger_date, entry_date, entry_price, peak_price, stop_loss_price, order_lots, strategy_type) VALUES ('2330', 'HOLDING', '2026-11-18', '2026-11-19', 100.0, 102.0, 93.0, 1, 'MOMENTUM')"
    )
    conn.commit()
    # Intentionally leave WAL uncheckpointed so only sqlite3 .backup() captures latest rows!
    conn.close()

    # Unrelated Pi file that scoped deploy MUST preserve
    unrelated_pi_file = pi_dir / "pi_unrelated_marker.py"
    unrelated_pi_file.write_text("# must not be overwritten by scoped deploy\n", encoding="utf-8")

    state = types.SimpleNamespace(
        pi_dir=pi_dir,
        pi_db=pi_db,
        unrelated_pi_file=unrelated_pi_file,
        offline=False,
        health_ok=True,
        pytest_ok=True,
        ssh_commands=[],
        copied_files=[],
        backup_dirs=[],
    )

    monkeypatch.setenv("PI_HOST", "127.0.0.1")
    monkeypatch.setenv("PI_USER", "mockbot")
    monkeypatch.setenv("PI_STOCK_DIR", str(pi_dir))
    venv_bin = pi_dir / "venv" / "bin"
    venv_bin.mkdir(parents=True, exist_ok=True)
    py_link = venv_bin / "python"
    if not py_link.exists():
        py_link.symlink_to(sys.executable)
    if "core.config" in sys.modules and hasattr(sys.modules["core.config"], "reload_config"):
        sys.modules["core.config"].reload_config()

    orig_run = subprocess.run

    def fake_subprocess_run(cmd: Any, *args: Any, **kwargs: Any):
        cmd_list = list(cmd) if isinstance(cmd, (list, tuple)) else str(cmd).split()
        cmd_str = " ".join(str(x) for x in cmd_list)
        use_text = bool(kwargs.get("text") or kwargs.get("universal_newlines"))
        exe_name = Path(str(cmd_list[0])).name if cmd_list else ""

        # Intercept pytest gate inside deploy (only actual pytest invocations, not tmp_path names!)
        is_pytest_cmd = (exe_name == "pytest") or (
            "python" in exe_name and len(cmd_list) >= 3 and cmd_list[1] == "-m" and cmd_list[2] == "pytest"
        )
        if is_pytest_cmd and "tests/e2e" not in cmd_str:
            state.ssh_commands.append(cmd_str)
            rc = 0 if state.pytest_ok else 1
            out = ("pytest gate ok" if rc == 0 else "pytest gate failed")
            return subprocess.CompletedProcess(
                cmd,
                rc,
                stdout=out if use_text else out.encode(),
                stderr="" if use_text else b"",
            )

        if exe_name in ("ssh", "scp", "rsync"):
            state.ssh_commands.append(cmd_str)
            if state.offline:
                return subprocess.CompletedProcess(
                    cmd,
                    255,
                    stdout="" if use_text else b"",
                    stderr="ssh: connect to host timed out" if use_text else b"ssh: connect to host timed out",
                )
            exe = Path(str(cmd_list[0])).name
            if exe == "scp":
                # Determine local -> remote or remote -> local
                srcs = [a for a in cmd_list[1:-1] if not str(a).startswith("-")]
                dst = str(cmd_list[-1])
                if ":" in dst:
                    remote_target = Path(dst.split(":", 1)[1])
                    remote_target.parent.mkdir(parents=True, exist_ok=True)
                    for s in srcs:
                        if ":" not in str(s) and Path(s).exists():
                            target = (
                                remote_target / Path(s).name
                                if remote_target.is_dir()
                                else remote_target
                            )
                            shutil.copy2(s, target)
                            state.copied_files.append(str(target))
                else:
                    for s in srcs:
                        if ":" in str(s):
                            remote_src = Path(str(s).split(":", 1)[1])
                            target = Path(dst)
                            if remote_src.exists():
                                shutil.copy2(remote_src, target)
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    stdout="" if use_text else b"",
                    stderr="" if use_text else b"",
                )

            # ssh command execution against local mock pi_dir
            remote_cmd = cmd_list[-1] if cmd_list else ""
            use_text = bool(kwargs.get("text") or kwargs.get("universal_newlines"))
            if "systemctl" in remote_cmd or "is-active" in remote_cmd or "health" in remote_cmd:
                if not state.health_ok:
                    out_err = "health check failed" if use_text else b"health check failed"
                    out_std = "inactive" if use_text else b"inactive"
                    return subprocess.CompletedProcess(cmd, 1, stdout=out_std, stderr=out_err)
                out_std = "active" if use_text else b"active"
                return subprocess.CompletedProcess(cmd, 0, stdout=out_std, stderr="" if use_text else b"")
            res = orig_run(
                ["bash", "-lc", remote_cmd],
                capture_output=True,
                text=use_text,
            )
            return subprocess.CompletedProcess(
                cmd, res.returncode, stdout=res.stdout, stderr=res.stderr
            )

        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", fake_subprocess_run)
    return state


@pytest.fixture
def mock_twse_http(monkeypatch: pytest.MonkeyPatch):
    """Intercept TWSE MI_INDEX, STOCK_DAY_ALL, T86, MI_MARGN, and MIS realtime HTTP calls."""
    state = types.SimpleNamespace(
        requests_seen=[],
        roc_date="1151120",
        mi_index_empty=False,
        http_status=200,
        omit_margin_for=set(["0050"]),
        custom_mi_rows=None,
        mis_z_value="102.50",
        mis_bid="102.00_101.50_",
        mis_ask="103.00_103.50_",
    )

    def _build_payload(url: str) -> tuple[int, dict[str, Any] | str]:
        if state.http_status != 200:
            return state.http_status, "<html>Maintenance</html>"

        if "MI_INDEX" in url:
            if state.mi_index_empty:
                return 200, {"stat": "OK", "tables": []}
            if state.custom_mi_rows is not None:
                rows = list(state.custom_mi_rows)
            else:
                # >500 rows table matching TWSE MI_INDEX schema
                rows = [
                    ["2330", "台積電", "3,000,000", "1,200", "306,000,000", "100.00", "103.00", "99.50", "102.00", "+", "2.00", "101.50", "10", "102.50", "12", "20.5"],
                    ["2317", "鴻海", "2,800,000", "900", "168,000,000", "59.50", "60.50", "59.00", "60.00", "+", "0.50", "59.90", "20", "60.10", "20", "12.0"],
                    ["0050", "元大台灣50", "10,000,000", "3,000", "900,000,000", "89.00", "90.50", "88.80", "90.00", "+", "1.00", "89.95", "50", "90.05", "40", "0.0"],
                ]
            for idx in range(510):
                code = f"{1101 + idx}"
                rows.append([code, f"Test{code}", "1,000,000", "400", "50,000,000", "50.00", "51.00", "49.50", "50.50", "+", "0.50", "50.40", "10", "50.60", "10", "12.0"])
            return 200, {
                "stat": "OK",
                "tables": [
                    {"title": "大盤統計", "data": [["加權指數", "22000"]]},
                    {"title": "每日收盤行情(全部)", "fields": ["證券代號", "證券名稱", "成交股數", "成交筆數", "成交金額", "開盤價", "最高價", "最低價", "收盤價"], "data": rows},
                ],
            }

        if "STOCK_DAY_ALL" in url:
            return 200, [
                {"Date": state.roc_date, "Code": "2330", "Name": "台積電", "TradeVolume": "3000000", "TradeValue": "306000000", "OpeningPrice": "100.00", "HighestPrice": "103.00", "LowestPrice": "99.50", "ClosingPrice": "102.00", "Change": "2.00", "Transaction": "1200"},
                {"Date": state.roc_date, "Code": "2317", "Name": "鴻海", "TradeVolume": "2800000", "TradeValue": "168000000", "OpeningPrice": "59.50", "HighestPrice": "60.50", "LowestPrice": "59.00", "ClosingPrice": "60.00", "Change": "0.50", "Transaction": "900"},
                {"Date": state.roc_date, "Code": "0050", "Name": "元大台灣50", "TradeVolume": "10000000", "TradeValue": "900000000", "OpeningPrice": "89.00", "HighestPrice": "90.50", "LowestPrice": "88.80", "ClosingPrice": "90.00", "Change": "1.00", "Transaction": "3000"},
            ]

        if "T86" in url:
            return 200, {
                "stat": "OK",
                "data": [
                    ["2330", "台積電", "500,000", "200,000", "300,000", "0", "0", "0", "150,000", "50,000", "100,000", "20,000", "0", "0", "0", "0", "0", "0", "420,000"],
                    ["2317", "鴻海", "250,000", "100,000", "150,000", "0", "0", "0", "80,000", "20,000", "60,000", "10,000", "0", "0", "0", "0", "0", "0", "220,000"],
                    ["0050", "元大台灣50", "100,000", "50,000", "50,000", "0", "0", "0", "20,000", "10,000", "10,000", "5,000", "0", "0", "0", "0", "0", "0", "65,000"],
                ],
            }

        if "MI_MARGN" in url:
            data_rows = []
            if "2330" not in state.omit_margin_for:
                data_rows.append(["2330", "台積電", "50", "40", "0", "1,000", "1,010", "1,500", "0", "0", "0", "0", "0", "0", "0", ""])
            if "2317" not in state.omit_margin_for:
                data_rows.append(["2317", "鴻海", "10", "10", "0", "500", "500", "1,000", "0", "0", "0", "0", "0", "0", "0", ""])
            return 200, {"stat": "OK", "tables": [{"data": data_rows}]}

        if "mis.twse.com.tw" in url:
            return 200, {
                "msgArray": [
                    {
                        "c": "2330",
                        "n": "台積電",
                        "z": state.mis_z_value,
                        "y": "100.00",
                        "o": "101.00",
                        "h": "103.50",
                        "l": "100.50",
                        "b": state.mis_bid,
                        "a": state.mis_ask,
                        "v": "3000",
                    }
                ]
            }

        return 404, {"error": f"Unhandled URL in mock_twse_http: {url}"}

    class _FakeResp:
        def __init__(self, status_code: int, payload: Any):
            self.status_code = status_code
            self._payload = payload
            self.text = payload if isinstance(payload, str) else json.dumps(payload)
            self.content = self.text.encode("utf-8")

        def json(self) -> Any:
            if isinstance(self._payload, str):
                raise ValueError("Invalid JSON")
            return self._payload

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

    def _fake_request(method: str, url: str, headers: dict | None = None, **kwargs: Any):
        state.requests_seen.append({"method": method, "url": url, "headers": dict(headers or {})})
        status, payload = _build_payload(url)
        return _FakeResp(status, payload)

    import requests

    monkeypatch.setattr(
        requests.Session,
        "request",
        lambda self, method, url, **kw: _fake_request(
            method, url, headers={**dict(self.headers), **dict(kw.pop("headers", {}) or {})}, **kw
        ),
    )
    monkeypatch.setattr(requests, "get", lambda url, **kw: _fake_request("GET", url, **kw))
    return state


@pytest.fixture
def mock_discord(monkeypatch: pytest.MonkeyPatch):
    """Capture Discord webhook/REST payloads and provide fake Interaction objects."""
    state = types.SimpleNamespace(
        sent_messages=[],
        http_status=200,
    )

    class _FakeResp:
        def __init__(self, status_code: int):
            self.status_code = status_code
            self.text = "{}" if status_code < 400 else "Discord error"

        def json(self):
            return {}

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"Discord HTTP {self.status_code}")

    def _capture_post(url: str, **kwargs: Any):
        payload = kwargs.get("json") or kwargs.get("data") or {}
        state.sent_messages.append({"url": url, "payload": payload})
        return _FakeResp(state.http_status)

    import requests

    orig_post = requests.post

    def _guarded_post(url: str, **kwargs: Any):
        if "discord" in str(url).lower() or "webhook" in str(url).lower():
            return _capture_post(url, **kwargs)
        return orig_post(url, **kwargs)

    monkeypatch.setattr(requests, "post", _guarded_post)
    return state


@pytest.fixture
def mcp_stdio_client(isolated_db_paths: dict[str, Path], isolated_config: Any):
    """Launch mcp_server.py as a real subprocess over newline-delimited JSON-RPC stdio."""

    @contextmanager
    def _launch(extra_env: dict[str, str] | None = None):
        venv_python = REPO_ROOT / ".venv" / "bin" / "python"
        py_bin = str(venv_python) if venv_python.exists() else sys.executable
        server_path = REPO_ROOT / "mcp_server.py"
        if not server_path.exists():
            pytest.fail(f"Contract target '{server_path}' does not exist yet")

        env = os.environ.copy()
        env["DB_PATH"] = str(isolated_db_paths["trading_db"])
        env["RESEARCH_CACHE_DB_PATH"] = str(isolated_db_paths["research_cache_db"])
        env["PI_HOST"] = "127.0.0.1"
        env["PYTHONUNBUFFERED"] = "1"
        if extra_env:
            env.update(extra_env)

        proc = subprocess.Popen(
            [py_bin, str(server_path)],
            cwd=str(REPO_ROOT),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        req_id = 0

        def _send(obj: dict[str, Any]) -> None:
            assert proc.stdin is not None
            proc.stdin.write(json.dumps(obj) + "\n")
            proc.stdin.flush()

        def _read_json(timeout: float = 8.0) -> dict[str, Any]:
            assert proc.stdout is not None
            result_box: list[str] = []
            err_box: list[BaseException] = []

            def _reader():
                try:
                    line = proc.stdout.readline()  # type: ignore[union-attr]
                    result_box.append(line)
                except BaseException as exc:  # pragma: no cover
                    err_box.append(exc)

            t = threading.Thread(target=_reader, daemon=True)
            t.start()
            t.join(timeout=timeout)
            if t.is_alive():
                raise TimeoutError("Timed out waiting for MCP stdio JSON-RPC line")
            if err_box:
                raise err_box[0]
            line = result_box[0] if result_box else ""
            if not line:
                stderr_out = proc.stderr.read() if proc.stderr else ""
                raise EOFError(f"MCP server closed stdout unexpectedly. stderr={stderr_out}")
            # Strictly assert stdout carries ONLY valid JSON-RPC
            return json.loads(line)

        def call(method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
            nonlocal req_id
            req_id += 1
            payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
            if params is not None:
                payload["params"] = params
            _send(payload)
            while True:
                msg = _read_json()
                if msg.get("id") == req_id:
                    return msg

        def notify(method: str, params: dict[str, Any] | None = None) -> None:
            payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
            if params is not None:
                payload["params"] = params
            _send(payload)

        client = types.SimpleNamespace(
            proc=proc,
            call=call,
            notify=notify,
        )
        try:
            init_resp = call(
                "initialize",
                {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "e2e-test-client", "version": "1.0.0"},
                },
            )
            assert "result" in init_resp, f"MCP initialize failed: {init_resp}"
            notify("notifications/initialized")
            yield client
        finally:
            try:
                if proc.stdin:
                    proc.stdin.close()
                proc.wait(timeout=5)
            except Exception:
                proc.kill()

    return _launch
