#!/usr/bin/env bash
# Draws docs/agent-graph-dark.png and docs/agent-graph-light.png from
# agent-graph.mmd. Needs Node.js; Mermaid 10.9.1 keeps the curved layout.
#
#   bash docs/diagrams/agent_graph.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MMDC=(npx -y @mermaid-js/mermaid-cli@10.9.1)
for theme in dark light; do
  "${MMDC[@]}" -i "$HERE/agent-graph.mmd" -c "$HERE/agent-graph-$theme.json" \
    -o "$HERE/../agent-graph-$theme.png" -b transparent -s 2
done
