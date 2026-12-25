"""Hook PostToolUse (write_file|edit_file): biên dịch thử file .py trong Du_an/ và Thuc_hanh/, báo lỗi cú pháp ngay."""
import json
import os
import sys
from pathlib import Path


def find_target_path(data):
    tool_call = data.get("toolCall", {})
    args = tool_call.get("args", {})
    if "Path" in args:
        return args["Path"]
    if "path" in args:
        return args["path"]
    tin = data.get("tool_input", {})
    return tin.get("file_path")


def main():
    try:
        raw_input = sys.stdin.read()
        if not raw_input.strip():
            print("{}")
            return
        data = json.loads(raw_input)
    except Exception:
        print("{}")
        return

    workspace_paths = data.get("workspacePaths", [])
    if workspace_paths and Path(workspace_paths[0]).exists():
        root = Path(workspace_paths[0]).resolve()
    else:
        root_env = os.environ.get("GEMINI_PROJECT_DIR") or os.environ.get("CLAUDE_PROJECT_DIR")
        if root_env and Path(root_env).exists():
            root = Path(root_env).resolve()
        else:
            root = Path(__file__).resolve().parents[2]

    raw = find_target_path(data)
    if not raw or not raw.endswith(".py"):
        print("{}")
        return

    p = Path(raw).resolve()
    try:
        rel = p.relative_to(root)
    except ValueError:
        print("{}")
        return

    if rel.parts[0].lower() not in {"du_an", "thuc_hanh"} or not p.exists():
        print("{}")
        return

    try:
        # compile() trong bộ nhớ: không sinh __pycache__ trong dự án
        compile(p.read_text(encoding="utf-8"), str(rel), "exec")
        print("{}")
    except SyntaxError as e:
        msg = f"Lỗi cú pháp {rel}:{e.lineno}: {e.msg}"
        sys.stderr.write(msg + "\n")
        # Output context for both Antigravity and Claude
        print(json.dumps({
            "error": msg,
            "hookSpecificOutput": {
                "hookEventName": "PostToolUse",
                "additionalContext": msg
            }
        }, ensure_ascii=False))


if __name__ == "__main__":
    main()
