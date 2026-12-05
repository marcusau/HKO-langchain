#!/usr/bin/env bash
input=$(cat)
path=$(echo "$input" | jq -r '.tool_input.file_path // .tool_input.path // .tool_input.pattern // empty')

if echo "$path" | grep -qE '(^|/)\.env($|\.)|(^|/)secrets/|uv\.lock$|\.github/workflows/'; then
  echo "Blocked: access to protected file '$path'" >&2
  exit 2
fi
exit 0