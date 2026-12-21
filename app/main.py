import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from openai import OpenAI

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

TOOLS = [READ_TOOL, WRITE_TOOL, BASH_TOOL, SKILL_TOOL]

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


def execute_tool(
    name: str,
    arguments: dict,
    client: OpenAI,
    model: str,
    skills_root: Path,
    cwd: Path,
    allow_fork: bool = True,
) -> str:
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
                skills_root=skills_root,
                cwd=cwd,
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
        parent = os.path.dirname(file_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)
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
    skills_root: Path,
    cwd: Path,
    allow_fork: bool = True,
) -> str:
    """Run the tool-calling loop over `messages` and return the final text."""
    max_turns = int(os.environ.get("MAX_AGENT_TURNS", "30"))
    for _ in range(max_turns):
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOLS,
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
                    skills_root=skills_root,
                    cwd=cwd,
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

    cwd = Path.cwd()
    skills_root = cwd / ".claude/skills"
    messages: list[dict] = []

    skills_prompt = build_skills_prompt(load_skills(skills_root))
    if skills_prompt:
        messages.append({"role": "system", "content": skills_prompt})

    for user_content in resolve_user_prompts(args.prompt, skills_root, cwd):
        messages.append({"role": "user", "content": user_content})

    try:
        final_output = run_agent_loop(
            client=client,
            model=model,
            messages=messages,
            skills_root=skills_root,
            cwd=cwd,
            allow_fork=True,
        )
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1

    if final_output:
        sys.stdout.write(final_output)
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())