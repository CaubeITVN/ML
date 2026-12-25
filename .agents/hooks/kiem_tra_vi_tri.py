"""Hook PreToolUse (write_file|edit_file): giữ đúng quy ước thư mục của môn Học máy.

- Chặn tạo/sửa file nằm thẳng ở thư mục gốc (trừ các file cấu hình được phép: requirements.txt, .gitignore, README.md, GEMINI.md, AGENTS.md).
- Chặn ghi vào thư mục tự đặt ngoài quy ước (vd Nop/).
- Hỏi lại người dùng trước khi sửa bảng phân công / nhật ký đóng góp và tiêu chí chấm.
"""
import json
import os
import sys
from pathlib import Path

ROOT_FILES_OK = {"requirements.txt", ".gitignore", "readme.md", "gemini.md", "agents.md"}
TOP_DIRS_OK = {"du_an", "document", "thuc_hanh", ".agents", ".gemini", ".vscode", ".venv", ".claude"}
ASK_FILES = {
    "bang_phan_cong.md": "Bảng phân công/nhật ký đóng góp phải do người dùng điền đúng thực tế.",
    "tiêu chí chấm.md": "Tiêu chí chấm là tài liệu của giảng viên, thường không được sửa."
}


def decide(kind, reason=None):
    payload = {"decision": kind}
    if reason:
        payload["reason"] = reason
        # Claude backward compatibility
        payload["hookSpecificOutput"] = {
            "hookEventName": "PreToolUse",
            "permissionDecision": kind,
            "permissionDecisionReason": reason
        }
    print(json.dumps(payload, ensure_ascii=False))
    sys.exit(0)


def find_target_path(data):
    # Antigravity format
    tool_call = data.get("toolCall", {})
    args = tool_call.get("args", {})
    if "Path" in args:
        return args["Path"]
    if "path" in args:
        return args["path"]
    # Claude format
    tin = data.get("tool_input", {})
    return tin.get("file_path") or tin.get("notebook_path")


def main():
    try:
        raw_input = sys.stdin.read()
        if not raw_input.strip():
            decide("allow")
        data = json.loads(raw_input)
    except Exception:
        decide("allow")

    # Determine project root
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
    if not raw:
        decide("allow")

    p = Path(raw).resolve()
    try:
        rel = p.relative_to(root)
    except ValueError:
        # File ngoài dự án (scratchpad, thư mục tạm, artifacts,...) - không chặn
        decide("allow")

    parts = rel.parts
    if len(parts) == 1 and parts[0].lower() not in ROOT_FILES_OK:
        decide("deny", f"Không đặt file '{parts[0]}' ở thư mục gốc. Dự án → Du_an/, tài liệu → Document/, "
                       f"bài thực hành → Thuc_hanh/, file tạm → scratchpad.")

    if len(parts) > 1 and parts[0].lower() not in TOP_DIRS_OK:
        decide("deny", f"Thư mục '{parts[0]}/' không nằm trong quy ước (Du_an, Document, Thuc_hanh). "
                       f"Khi đóng gói nộp bài, dùng skill nop-bai (nén vào thư mục tạm).")

    if parts[-1].lower() in ASK_FILES:
        decide("ask", ASK_FILES[parts[-1].lower()])

    decide("allow")


if __name__ == "__main__":
    main()
