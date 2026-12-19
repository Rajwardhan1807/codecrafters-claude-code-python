import argparse
import json
import os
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

    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": args.prompt}],
        tools=[READ_TOOL],
    )

    if not response.choices:
        return 0

    message = response.choices[0].message
    tool_calls = getattr(message, "tool_calls", None) or []

    if tool_calls:
        call = tool_calls[0]
        fn_name = call.function.name
        raw_args = call.function.arguments or "{}"
        params = json.loads(raw_args) if isinstance(raw_args, str) else raw_args

        if fn_name == "Read":
            file_path = params["file_path"]
            with open(file_path, "r", encoding="utf-8") as f:
                sys.stdout.write(f.read())
            sys.stdout.flush()
        return 0

    if message.content is not None:
        sys.stdout.write(message.content)
        sys.stdout.flush()

    return 0


if __name__ == "__main__":
    sys.exit(main())