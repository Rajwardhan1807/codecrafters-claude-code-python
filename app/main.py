import argparse
from dataclasses import dataclass, field
import inspect
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote, urlparse
from openai import OpenAI

try:
    from app.lsp_client import LSPClient  # type: ignore
except ImportError:
    try:
        from lsp_client import LSPClient  # type: ignore
    except ImportError:
        LSPClient = None  # type: ignore

READ_TOOL = {
    "type": "function",
    "function": {
        "name": "Read",
        "description": "Read and return the contents of a file.",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "The path to the file to read.",
                }
            },
            "required": ["file_path"],
        },
    },
}

WRITE_TOOL = {
    "type": "function",
    "function": {
        "name": "Write",
        "description": "Write content to a file",
        "parameters": {
            "type": "object",
            "required": ["file_path", "content"],
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "The path of the file to write to",
                },
                "content": {
                    "type": "string",
                    "description": "The content to write to the file",
                },
            },
        },
    },
}

BASH_TOOL = {
    "type": "function",
    "function": {
        "name": "Bash",
        "description": "Execute a shell command",
        "parameters": {
            "type": "object",
            "required": ["command"],
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The command to execute",
                }
            },
        },
    },
}

SKILL_TOOL = {
    "type": "function",
    "function": {
        "name": "Skill",
        "description": "Load a skill's instructions into the conversation",
        "parameters": {
            "type": "object",
            "required": ["name"],
            "properties": {
                "name": {
                    "type": "string",
                    "description": "The name of the skill to use",
                },
                "args": {
                    "type": "string",
                    "description": "Optional arguments for the skill",
                },
            },
        },
    },
}

LSP_TOOL = {
    "type": "function",
    "function": {
        "name": "LSP",
        "description": (
            "Query the language server for symbol definitions (goToDefinition) "
            "or all references/usages including declarations (findReferences). "
            "Inputs use 1-based line and character positions."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "operation": {
                    "type": "string",
                    "enum": ["goToDefinition", "findReferences"],
                },
                "filePath": {
                    "type": "string",
                    "description": "Absolute path, or a path relative to the agent's current working directory.",
                },
                "line": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "1-based line number of the symbol.",
                },
                "character": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "1-based character offset in UTF-16 code units (same as character count for ASCII).",
                },
            },
            "required": ["operation", "filePath", "line", "character"],
        },
    },
}

BASE_TOOLS = [READ_TOOL, WRITE_TOOL, BASH_TOOL, SKILL_TOOL]

PLACEHOLDER_RE = re.compile(r"\$ARGUMENTS(?:\[(\d+)\])?|\$(\d+)")
TOKEN_RE = re.compile(r"\S+")


@dataclass
class SkillMeta:
    name: str
    description: str
    context: str = ""


@dataclass
class SkillEntry:
    name: str
    folder: Path
    body: str
    context: str = ""


@dataclass
class DiagnosticItem:
    rel_path: str
    line_1: int
    char_1: int
    message: str
    severity: int | None = None

    def key(self) -> tuple[str, int, int, str, int | None]:
        return (self.rel_path, self.line_1, self.char_1, self.message, self.severity)


@dataclass
class LSPState:
    client: object | None = None
    document_versions: dict[str, int] = field(default_factory=dict)
    notification_cursor: int = 0
    current_diagnostics: dict[str, list[DiagnosticItem]] = field(default_factory=dict)
    shown_diagnostics: dict[str, list[DiagnosticItem]] = field(default_factory=dict)


def _unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and (
        (value.startswith('"') and value.endswith('"'))
        or (value.startswith("'") and value.endswith("'"))
    ):
        return value[1:-1].strip()
    return value


def parse_skill_markdown(content: str) -> tuple[dict[str, str], str]:
    """Return (frontmatter_dict, body_after_closing_fence)."""
    lines = content.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, content.strip()

    meta: dict[str, str] = {}
    closing_idx: int | None = None

    for idx in range(1, len(lines)):
        stripped = lines[idx].strip()
        if stripped == "---":
            closing_idx = idx
            break
        if ":" not in lines[idx]:
            continue
        key, val = lines[idx].split(":", 1)
        meta[key.strip()] = _unquote(val)

    if closing_idx is None:
        return meta, ""

    body = "\n".join(lines[closing_idx + 1 :]).strip()
    return meta, body


def load_skills(skills_root: Path) -> list[SkillMeta]:
    """Scan .claude/skills/* for SKILL.md and return Level 1 metadata."""
    if not skills_root.is_dir():
        return []

    skills: list[SkillMeta] = []
    dirs = sorted((p for p in skills_root.iterdir() if p.is_dir()), key=lambda p: p.name)
    for skill_dir in dirs:
        skill_md = skill_dir / "SKILL.md"
        if not skill_md.is_file():
            continue
        meta, _ = parse_skill_markdown(skill_md.read_text(encoding="utf-8"))
        name = meta.get("name") or skill_dir.name
        description = meta.get("description", "")
        context = meta.get("context", "").strip().lower()
        if name and description:
            skills.append(SkillMeta(name=name, description=description, context=context))
    return skills


def build_skills_prompt(skills: list[SkillMeta]) -> str:
    """Format the Level 1 skills advertisement block and Skill tool guidance."""
    if not skills:
        return ""
    lines = ["You have access to the following skills:", ""]
    for s in skills:
        lines.append(f"- {s.name}: {s.description}")
    lines.append("")
    lines.append(
        "If a skill matches the user's request, call the Skill tool with its name "
        "and follow the instructions it returns."
    )
    return "\n".join(lines)


def load_skill_entry(skill_name: str, skills_root: Path) -> SkillEntry | None:
    """Load the invoked skill's folder, body, and context metadata."""
    if not skills_root.is_dir():
        return None

    direct_dir = skills_root / skill_name
    direct_path = direct_dir / "SKILL.md"
    if direct_path.is_file():
        meta, body = parse_skill_markdown(direct_path.read_text(encoding="utf-8"))
        resolved_name = meta.get("name") or skill_name
        context = meta.get("context", "").strip().lower()
        return SkillEntry(name=resolved_name, folder=direct_dir, body=body, context=context)

    for skill_dir in sorted((p for p in skills_root.iterdir() if p.is_dir()), key=lambda p: p.name):
        skill_md = skill_dir / "SKILL.md"
        if not skill_md.is_file():
            continue
        meta, body = parse_skill_markdown(skill_md.read_text(encoding="utf-8"))
        if meta.get("name") == skill_name:
            context = meta.get("context", "").strip().lower()
            return SkillEntry(name=skill_name, folder=skill_dir, body=body, context=context)

    return None


def substitute_placeholders(body: str, raw_args: str) -> str:
    """Substitute $ARGUMENTS, $ARGUMENTS[n], and $n in a single regex pass."""
    args = raw_args.split() if raw_args.strip() else []

    def _replace(match: re.Match[str]) -> str:
        bracket_idx = match.group(1)
        short_idx = match.group(2)

        if bracket_idx is not None:
            idx = int(bracket_idx)
            return args[idx] if idx < len(args) else ""
        if short_idx is not None:
            idx = int(short_idx)
            return args[idx] if idx < len(args) else ""
        return raw_args

    return PLACEHOLDER_RE.sub(_replace, body)


def format_skill_location(folder: Path, cwd: Path) -> str:
    """Return a clean project-relative path when possible."""
    try:
        rel = folder.resolve().relative_to(cwd.resolve())
        return rel.as_posix()
    except ValueError:
        return folder.as_posix()


def format_skill_payload(entry: SkillEntry, raw_args: str, cwd: Path) -> str:
    """Render a skill body with its folder header and substituted placeholders."""
    substituted = substitute_placeholders(entry.body, raw_args)
    location = format_skill_location(entry.folder, cwd)
    header = (
        f"Skill: {entry.name} (located at {location})\n"
        "Paths in the instructions below are relative to that folder."
    )
    return f"{header}\n\n{substituted}"


def resolve_user_prompts(prompt: str, skills_root: Path, cwd: Path) -> list[str]:
    """Expand stacked leading /skill tokens; a forked skill ends stacking."""
    entries: list[SkillEntry] = []
    pos = 0
    length = len(prompt)
    stopped_on_fork = False

    while True:
        match = TOKEN_RE.search(prompt, pos)
        if not match:
            remainder = ""
            break

        token = match.group(0)
        if not token.startswith("/") or len(token) == 1:
            remainder = prompt[match.start() :].strip()
            break

        skill_name = token[1:]
        entry = load_skill_entry(skill_name, skills_root)
        if entry is None:
            remainder = prompt[match.start() :].strip()
            break

        entries.append(entry)
        pos = match.end()

        if entry.context == "fork":
            remainder = prompt[pos:].strip()
            stopped_on_fork = True
            break

        if pos >= length:
            remainder = ""
            break

    if not entries:
        return [prompt]

    if stopped_on_fork:
        last = entries[-1]
        substituted = substitute_placeholders(last.body, remainder)
        messages = [format_skill_payload(entry, "", cwd) for entry in entries[:-1]]
        location = format_skill_location(last.folder, cwd)
        header = (
            f"Skill: {last.name} (located at {location})\n"
            "Paths in the instructions below are relative to that folder."
        )
        messages.append(f"{header}\n\n{substituted}")
        return messages

    return [format_skill_payload(entry, remainder, cwd) for entry in entries]


def serialize_assistant_message(message) -> dict:
    tool_calls = getattr(message, "tool_calls", None) or []
    entry: dict = {
        "role": "assistant",
        "content": message.content if message.content is not None else ("" if tool_calls else None),
    }
    if tool_calls:
        entry["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.function.name,
                    "arguments": call.function.arguments or "{}",
                },
            }
            for call in tool_calls
        ]
    return entry


def init_lsp_client() -> object | None:
    if LSPClient is None:
        return None
    try:
        client = LSPClient.from_environment()
    except Exception as exc:
        print(f"LSP client initialization failed: {exc}", file=sys.stderr)
        return None
    if client is not None:
        sys.stderr.write("LSP client connected\n")
        sys.stderr.flush()
    return client


def close_lsp_client(lsp_client: object | None) -> None:
    if lsp_client is None:
        return
    for method in ("close", "shutdown", "stop"):
        fn = getattr(lsp_client, method, None)
        if callable(fn):
            try:
                res = fn()
                if inspect.isawaitable(res):
                    import asyncio
                    asyncio.run(res)
            except Exception:
                pass
            return


def _resolve_maybe_awaitable(value):
    if inspect.isawaitable(value):
        import asyncio
        return asyncio.run(value)
    return value


def _lsp_call(lsp_client: object, action: str, payload: dict):
    call_fn = getattr(lsp_client, "call", None)
    if callable(call_fn):
        return _resolve_maybe_awaitable(call_fn(action, payload))
    method_fn = getattr(lsp_client, action, None)
    if callable(method_fn):
        return _resolve_maybe_awaitable(method_fn(payload))
    raise RuntimeError(f"LSP client does not support action '{action}'")


def _uri_to_path(uri: str) -> Path:
    parsed = urlparse(uri)
    if parsed.scheme == "file":
        return Path(unquote(parsed.path))
    return Path(uri)


def _to_relative_path(target_path: Path, cwd: Path) -> str:
    resolved_target = target_path.resolve()
    try:
        return Path(os.path.relpath(resolved_target, cwd.resolve())).as_posix()
    except ValueError:
        return resolved_target.as_posix()


def _resolve_language_id(abs_path: Path, lsp_client: object) -> str | None:
    ext_map = getattr(lsp_client, "extension_to_language", None)
    ext = abs_path.suffix.lower()
    if isinstance(ext_map, dict) and ext_map:
        return ext_map.get(ext)
    if ext == ".py":
        return "python"
    return None


def _parse_location_item(loc) -> tuple[str, int, int] | None:
    if not isinstance(loc, dict):
        return None
    if "uri" in loc and "range" in loc:
        uri = loc["uri"]
        start = loc["range"].get("start", {})
    elif "targetUri" in loc:
        uri = loc["targetUri"]
        rng = loc.get("targetSelectionRange") or loc.get("targetRange") or {}
        start = rng.get("start", {})
    else:
        return None
    return uri, int(start.get("line", 0)), int(start.get("character", 0))


def _extract_locations(result) -> list[tuple[str, int, int]]:
    if isinstance(result, dict) and "result" in result:
        result = result["result"]
    if result is None:
        return []
    items = result if isinstance(result, list) else [result]
    locations: list[tuple[str, int, int]] = []
    for item in items:
        parsed = _parse_location_item(item)
        if parsed is not None:
            locations.append(parsed)
    return locations


def _ensure_document_open(abs_path: Path, uri: str, lsp_state: LSPState) -> None:
    if lsp_state.client is None or uri in lsp_state.document_versions:
        return
    language_id = _resolve_language_id(abs_path, lsp_state.client) or "python"
    text = abs_path.read_text(encoding="utf-8")
    did_open_payload = {
        "method": "textDocument/didOpen",
        "params": {
            "textDocument": {
                "uri": uri,
                "languageId": language_id,
                "version": 1,
                "text": text,
            }
        },
    }
    _lsp_call(lsp_state.client, "notify", did_open_payload)
    lsp_state.document_versions[uri] = 1


def _sync_document_after_write(abs_path: Path, content: str, lsp_state: LSPState) -> None:
    if lsp_state.client is None:
        return
    language_id = _resolve_language_id(abs_path, lsp_state.client)
    if language_id is None:
        return

    uri = abs_path.as_uri()
    current_version = lsp_state.document_versions.get(uri)
    if current_version is None:
        payload = {
            "method": "textDocument/didOpen",
            "params": {
                "textDocument": {
                    "uri": uri,
                    "languageId": language_id,
                    "version": 1,
                    "text": content,
                }
            },
        }
        _lsp_call(lsp_state.client, "notify", payload)
        lsp_state.document_versions[uri] = 1
    else:
        next_version = current_version + 1
        payload = {
            "method": "textDocument/didChange",
            "params": {
                "textDocument": {
                    "uri": uri,
                    "version": next_version,
                },
                "contentChanges": [{"text": content}],
            },
        }
        _lsp_call(lsp_state.client, "notify", payload)
        lsp_state.document_versions[uri] = next_version


def _poll_new_diagnostics(lsp_state: LSPState, cwd: Path) -> str | None:
    if lsp_state.client is None:
        return None

    response = _lsp_call(
        lsp_state.client,
        "notifications",
        {"after": lsp_state.notification_cursor, "timeoutMs": 0},
    )
    if not isinstance(response, dict):
        return None

    if "cursor" in response and response["cursor"] is not None:
        lsp_state.notification_cursor = int(response["cursor"])

    notifications = response.get("notifications") or []
    for notif in notifications:
        if not isinstance(notif, dict):
            continue
        if notif.get("method") != "textDocument/publishDiagnostics":
            continue
        params = notif.get("params") or {}
        uri = params.get("uri")
        if not uri:
            continue

        version = params.get("version")
        known_version = lsp_state.document_versions.get(uri)
        if version is not None and known_version is not None and int(version) != known_version:
            continue

        rel_path = _to_relative_path(_uri_to_path(uri), cwd)
        raw_diags = params.get("diagnostics") or []
        parsed_diags: list[DiagnosticItem] = []
        for d in raw_diags:
            if not isinstance(d, dict):
                continue
            rng = d.get("range") or {}
            start = rng.get("start") or {}
            line_1 = int(start.get("line", 0)) + 1
            char_1 = int(start.get("character", 0)) + 1
            message = str(d.get("message", ""))
            severity = d.get("severity")
            parsed_diags.append(
                DiagnosticItem(
                    rel_path=rel_path,
                    line_1=line_1,
                    char_1=char_1,
                    message=message,
                    severity=int(severity) if severity is not None else None,
                )
            )

        lsp_state.current_diagnostics[uri] = parsed_diags

    new_by_file: dict[str, list[DiagnosticItem]] = {}
    for uri, current_items in lsp_state.current_diagnostics.items():
        shown_keys = {item.key() for item in lsp_state.shown_diagnostics.get(uri, [])}
        new_items = [item for item in current_items if item.key() not in shown_keys]
        if new_items:
            new_by_file.setdefault(item_path := current_items[0].rel_path, []).extend(new_items)
        lsp_state.shown_diagnostics[uri] = list(current_items)

    if not new_by_file:
        return None

    lines = ["The following new diagnostic issues were detected:"]
    for rel_path, items in new_by_file.items():
        lines.append("")
        lines.append(f"{rel_path}:")
        for item in items:
            lines.append(f"  [Line {item.line_1}:{item.char_1}] {item.message}")

    return f"<new-diagnostics>{'\n'.join(lines)}</new-diagnostics>"


def _append_diagnostics_to_last_tool_message(messages: list[dict], feedback: str) -> None:
    for msg in reversed(messages):
        if msg.get("role") == "tool":
            existing = msg.get("content") or ""
            msg["content"] = f"{existing}\n\n{feedback}" if existing else feedback
            return


def execute_lsp(arguments: dict, lsp_state: LSPState, cwd: Path) -> str:
    if lsp_state.client is None:
        raise RuntimeError("LSP client is not connected")

    operation = arguments.get("operation")
    if operation not in ("goToDefinition", "findReferences"):
        raise ValueError(f"Unsupported LSP operation: {operation}")

    raw_file_path = str(arguments["filePath"])
    line_1 = int(arguments["line"])
    char_1 = int(arguments["character"])

    abs_path = Path(raw_file_path)
    if not abs_path.is_absolute():
        abs_path = (cwd / abs_path).resolve()
    else:
        abs_path = abs_path.resolve()

    uri = abs_path.as_uri()
    _ensure_document_open(abs_path, uri, lsp_state)

    position = {
        "line": max(0, line_1 - 1),
        "character": max(0, char_1 - 1),
    }

    if operation == "goToDefinition":
        def_payload = {
            "method": "textDocument/definition",
            "params": {
                "textDocument": {"uri": uri},
                "position": position,
            },
        }
        raw_result = _lsp_call(lsp_state.client, "request", def_payload)
        locations = _extract_locations(raw_result)
        if not locations:
            return "No definition found"

        target_uri, line_0, char_0 = locations[0]
        rel_path = _to_relative_path(_uri_to_path(target_uri), cwd)
        return f"Defined in {rel_path}:{line_0 + 1}:{char_0 + 1}"

    ref_payload = {
        "method": "textDocument/references",
        "params": {
            "textDocument": {"uri": uri},
            "position": position,
            "context": {"includeDeclaration": True},
        },
    }
    raw_result = _lsp_call(lsp_state.client, "request", ref_payload)
    locations = _extract_locations(raw_result)
    if not locations:
        return "No references found"

    grouped: dict[str, list[tuple[int, int]]] = {}
    for target_uri, line_0, char_0 in locations:
        rel_path = _to_relative_path(_uri_to_path(target_uri), cwd)
        grouped.setdefault(rel_path, []).append((line_0 + 1, char_0 + 1))

    total_refs = len(locations)
    total_files = len(grouped)
    ref_word = "reference" if total_refs == 1 else "references"
    file_word = "file" if total_files == 1 else "files"

    lines = [f"Found {total_refs} {ref_word} across {total_files} {file_word}:"]
    for rel_path, coords in grouped.items():
        lines.append("")
        lines.append(f"{rel_path}:")
        for line_num, char_num in coords:
            lines.append(f"  Line {line_num}:{char_num}")

    return "\n".join(lines)


def execute_tool(
    name: str,
    arguments: dict,
    client: OpenAI,
    model: str,
    tools: list[dict],
    skills_root: Path,
    cwd: Path,
    lsp_state: LSPState,
    allow_fork: bool = True,
) -> str:
    if name == "LSP":
        return execute_lsp(arguments, lsp_state, cwd)

    if name == "Skill":
        skill_name = str(arguments.get("name", "")).strip()
        raw_args = str(arguments.get("args") or "")
        if not skill_name:
            raise ValueError("Skill name is required")
        entry = load_skill_entry(skill_name, skills_root)
        if entry is None:
            raise ValueError(f"Unknown skill: {skill_name}")

        substituted_body = substitute_placeholders(entry.body, raw_args)
        if allow_fork and entry.context == "fork":
            sub_messages = [{"role": "user", "content": substituted_body}]
            answer = run_agent_loop(
                client=client,
                model=model,
                messages=sub_messages,
                tools=tools,
                skills_root=skills_root,
                cwd=cwd,
                lsp_state=lsp_state,
                allow_fork=False,
            )
            return f"Skill {entry.name} ran in a separate context and returned: {answer}"

        location = format_skill_location(entry.folder, cwd)
        header = (
            f"Skill: {entry.name} (located at {location})\n"
            "Paths in the instructions below are relative to that folder."
        )
        return f"{header}\n\n{substituted_body}"

    if name == "Read":
        file_path = arguments["file_path"]
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()

    if name == "Write":
        file_path = arguments["file_path"]
        content = arguments["content"]
        abs_path = Path(file_path)
        if not abs_path.is_absolute():
            abs_path = (cwd / abs_path).resolve()
        else:
            abs_path = abs_path.resolve()

        parent = abs_path.parent
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(abs_path, "w", encoding="utf-8") as f:
            f.write(content)

        _sync_document_after_write(abs_path, content, lsp_state)
        return f"Wrote {len(content)} bytes to {file_path}"

    if name == "Bash":
        command = arguments["command"]
        try:
            completed = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                timeout=60,
            )
        except subprocess.TimeoutExpired as exc:
            return f"Command timed out after {exc.timeout}s"

        combined = (completed.stdout or "") + (completed.stderr or "")
        if completed.returncode != 0:
            return f"Exit code {completed.returncode}\n{combined}".strip()
        return combined

    raise ValueError(f"Unknown tool: {name}")


def run_agent_loop(
    client: OpenAI,
    model: str,
    messages: list[dict],
    tools: list[dict],
    skills_root: Path,
    cwd: Path,
    lsp_state: LSPState,
    allow_fork: bool = True,
) -> str:
    """Run the tool-calling loop over `messages` and return the final text."""
    max_turns = int(os.environ.get("MAX_AGENT_TURNS", "30"))
    for _ in range(max_turns):
        if any(m.get("role") == "tool" for m in messages):
            feedback = _poll_new_diagnostics(lsp_state, cwd)
            if feedback:
                _append_diagnostics_to_last_tool_message(messages, feedback)

        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=tools,
        )

        if not response.choices:
            return ""

        choice = response.choices[0]
        message = choice.message
        tool_calls = getattr(message, "tool_calls", None) or []

        messages.append(serialize_assistant_message(message))

        if not tool_calls:
            return message.content or ""

        for call in tool_calls:
            fn_name = call.function.name
            raw_args = call.function.arguments or "{}"
            try:
                params = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                if not isinstance(params, dict):
                    raise ValueError("Tool arguments must be a JSON object")
                result = execute_tool(
                    fn_name,
                    params,
                    client=client,
                    model=model,
                    tools=tools,
                    skills_root=skills_root,
                    cwd=cwd,
                    lsp_state=lsp_state,
                    allow_fork=allow_fork,
                )
            except Exception as exc:
                result = f"Error executing {fn_name}: {exc}"

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": result,
                }
            )

    raise RuntimeError("Reached max agent turns without final response")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--prompt", required=True)
    args = parser.parse_args()

    api_key = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("OPENROUTER_BASE_URL") or os.environ.get("OPENAI_BASE_URL")

    if not api_key:
        print("Missing OPENROUTER_API_KEY or OPENAI_API_KEY", file=sys.stderr)
        return 1

    client_kwargs = {"api_key": api_key}
    if base_url:
        client_kwargs["base_url"] = base_url

    client = OpenAI(**client_kwargs)
    model = os.environ.get("MODEL_NAME", "anthropic/claude-haiku-4.5")

    lsp_state = LSPState(client=init_lsp_client())
    active_tools = list(BASE_TOOLS)
    if lsp_state.client is not None:
        active_tools.append(LSP_TOOL)

    cwd = Path.cwd()
    skills_root = cwd / ".claude/skills"
    messages: list[dict] = []

    skills_prompt = build_skills_prompt(load_skills(skills_root))
    if skills_prompt:
        messages.append({"role": "system", "content": skills_prompt})

    if lsp_state.client is not None:
        lsp_note = (
            "LSP tool is available for goToDefinition and findReferences using "
            "1-based line and character positions. Use Write to edit files so "
            "changes are synchronized with the language server. Any "
            "<new-diagnostics> blocks attached to tool results are current "
            "type/language diagnostics to fix."
        )
        if messages and messages[0]["role"] == "system":
            messages[0]["content"] = f"{messages[0]['content']}\n\n{lsp_note}"
        else:
            messages.append({"role": "system", "content": lsp_note})

    for user_content in resolve_user_prompts(args.prompt, skills_root, cwd):
        messages.append({"role": "user", "content": user_content})

    try:
        final_output = run_agent_loop(
            client=client,
            model=model,
            messages=messages,
            tools=active_tools,
            skills_root=skills_root,
            cwd=cwd,
            lsp_state=lsp_state,
            allow_fork=True,
        )
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1
    finally:
        close_lsp_client(lsp_state.client)

    if final_output:
        sys.stdout.write(final_output)
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())