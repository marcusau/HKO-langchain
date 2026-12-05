#!/usr/bin/env bash
cmd=$(jq -r '.tool_input.command // empty')

patterns=(
  '\.env'
  'secrets/'
  'rm -rf'
  '\bsudo\b'
  'git push'
  'git reset --hard'
  '(curl|wget).*\|\s*(sh|bash)'
  '\bprintenv\b'
  '^\s*env\s*$'
  'chmod 777'
)

for p in "${patterns[@]}"; do
  if echo "$cmd" | grep -qE "$p"; then
    echo "Blocked: command matches dangerous pattern '$p'" >&2
    exit 2
  fi
done
exit 0