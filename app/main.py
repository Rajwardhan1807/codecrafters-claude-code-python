import argparse
import json
import os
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

TOOLS = [READ_TOOL, WRITE_TOOL, BASH_TOOL]


def execute_tool(name: str, arguments: dict) -> str:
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
            prefix = f"Exit code {completed.returncode}"
            return f"{prefix}\n{combined}".strip()
        return combined

    raise ValueError(f"Unknown tool: {name}")


def serialize_assistant_message(message) -> dict:
    tool_calls = getattr(message, "tool_calls", None) or []
    entry = {
        "role": "assistant",
        "content": message.content,
    }
    if tool_calls:
        entry["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.function.name,
                    "arguments": call.function.arguments,
                },
            }
            for call in tool_calls
        ]
    return entry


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

    messages = [{"role": "user", "content": args.prompt}]

    while True:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOLS,
        )

        if not response.choices:
            return 0

        choice = response.choices[0]
        message = choice.message
        tool_calls = getattr(message, "tool_calls", None) or []

        messages.append(serialize_assistant_message(message))

        if not tool_calls or choice.finish_reason == "stop":
            if message.content is not None:
                sys.stdout.write(message.content)
                sys.stdout.flush()
            return 0

        for call in tool_calls:
            fn_name = call.function.name
            raw_args = call.function.arguments or "{}"
            params = json.loads(raw_args) if isinstance(raw_args, str) else raw_args

            try:
                result = execute_tool(fn_name, params)
            except Exception as exc:
                result = f"Error executing {fn_name}: {exc}"

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": result,
                }
            )


if __name__ == "__main__":
    sys.exit(main())