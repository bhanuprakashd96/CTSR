#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

START_SERVER=false
for arg in "$@"; do
  case "$arg" in
    --start) START_SERVER=true ;;
    -h|--help)
      cat <<'EOF'
Usage: ./setup.sh [--start]

Installs Python dependencies, Graphviz (dot), Postgres + pgvector (Docker),
local Ollama embeddings (nomic-embed-text:latest), and local config files.

Options:
  --start    Start the LangGraph dev server after setup completes
EOF
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 1
      ;;
  esac
done

echo "==> 1/5 Checking prerequisites and syncing Python dependencies..."
if ! command -v uv >/dev/null 2>&1; then
  echo "Error: 'uv' is required (https://docs.astral.sh/uv/)." >&2
  exit 1
fi
uv sync --locked --all-extras
if ! find "${HOME}/.cache/ms-playwright" -maxdepth 3 -name "chrome-headless-shell" 2>/dev/null | grep -q .; then
  "$ROOT_DIR/.venv/bin/playwright" install chromium
fi

echo "==> 2/5 Ensuring Graphviz (dot) is available..."
install_graphviz_userspace() {
  local gv_dir="$ROOT_DIR/.csa/graphviz"
  local tmp_debs
  tmp_debs="$(mktemp -d)"
  mkdir -p "$gv_dir"
  local pkgs=(graphviz libann0 libcdt5 libcgraph6 libgts-0.7-5t64 libgvc6 libgvpr2 liblab-gamut1 libpathplan4)
  (cd "$tmp_debs" && apt-get download "${pkgs[@]}")
  for deb in "$tmp_debs"/*.deb; do
    dpkg-deb -x "$deb" "$gv_dir"
  done
  rm -rf "$tmp_debs"

  cat > "$ROOT_DIR/.venv/bin/dot" <<EOF
#!/usr/bin/env bash
set -euo pipefail
GV_ROOT="$gv_dir/usr"
export LD_LIBRARY_PATH="\${GV_ROOT}/lib/x86_64-linux-gnu:\${LD_LIBRARY_PATH:-}"
export GVBINDIR="\${GV_ROOT}/lib/x86_64-linux-gnu/graphviz"
exec "\${GV_ROOT}/bin/dot" "\$@"
EOF
  chmod +x "$ROOT_DIR/.venv/bin/dot"
  "$ROOT_DIR/.venv/bin/dot" -c
}

if "$ROOT_DIR/.venv/bin/dot" -V >/dev/null 2>&1 || command -v dot >/dev/null 2>&1; then
  echo "Graphviz already available: $("$ROOT_DIR/.venv/bin/dot" -V 2>&1 || dot -V 2>&1)"
elif command -v apt-get >/dev/null 2>&1 && [[ "$(id -u)" -eq 0 ]]; then
  apt-get update && apt-get install -y graphviz
elif command -v apt-get >/dev/null 2>&1 && sudo -n true >/dev/null 2>&1; then
  sudo apt-get update && sudo apt-get install -y graphviz
elif command -v apt-get >/dev/null 2>&1 && command -v dpkg-deb >/dev/null 2>&1; then
  install_graphviz_userspace
  echo "Installed user-space Graphviz: $("$ROOT_DIR/.venv/bin/dot" -V 2>&1)"
elif command -v brew >/dev/null 2>&1; then
  brew install graphviz
else
  echo "Warning: Could not install Graphviz automatically; PNG/SVG rendering will be skipped." >&2
fi

echo "==> 3/5 Ensuring Postgres + pgvector (csa-pg on 127.0.0.1:5434) is running..."
PG_URI="postgresql://csa:csa@127.0.0.1:5434/csa"
if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
  if docker ps -a --format '{{.Names}}' | grep -qx 'csa-pg'; then
    if ! docker ps --format '{{.Names}}' | grep -qx 'csa-pg'; then
      docker start csa-pg >/dev/null
    fi
  else
    docker run -d --name csa-pg -p 127.0.0.1:5434:5432 \
      -e POSTGRES_USER=csa -e POSTGRES_PASSWORD=csa -e POSTGRES_DB=csa \
      pgvector/pgvector:pg16 >/dev/null
  fi
  for _ in $(seq 1 30); do
    if "$ROOT_DIR/.venv/bin/python" -c "import psycopg; psycopg.connect('$PG_URI', connect_timeout=2).close()" >/dev/null 2>&1; then
      break
    fi
    sleep 1
  done
  echo "Postgres + pgvector ready on 127.0.0.1:5434"
else
  echo "Warning: Docker daemon unavailable; Postgres container was not started." >&2
fi

echo "==> 4/5 Ensuring local Ollama embedding model (nomic-embed-text:latest) is ready..."
if command -v ollama >/dev/null 2>&1; then
  if ! curl -fsS http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
    nohup ollama serve >"$ROOT_DIR/.csa/ollama.log" 2>&1 &
    for _ in $(seq 1 15); do
      if curl -fsS http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
        break
      fi
      sleep 1
    done
  fi
  if curl -fsS http://127.0.0.1:11434/api/tags | grep -q 'nomic-embed-text'; then
    echo "Ollama model nomic-embed-text:latest already available."
  else
    ollama pull nomic-embed-text:latest
  fi
else
  echo "Warning: 'ollama' not found; skipping local embedding model pull." >&2
fi

echo "==> 5/5 Configuring .env and .csa/langgraph.json..."
mkdir -p "$ROOT_DIR/.csa"
if [[ ! -f "$ROOT_DIR/.env" ]]; then
  cat > "$ROOT_DIR/.env" <<EOF
# API secrets (fill in your key(s) before starting if blank)
DEEPRELAY_API_KEY=
DEEPRELAY_BASE_URL=https://api.deeprelay.ai/v1

# Models, resilience & local semantic embeddings
CSA__MODELS__REASONING=deeprelay/deepseek-v4.1-flash
CSA__MODELS__FAST=deeprelay/deepseek-v4.1-flash
CSA__MODELS__FALLBACKS__REASONING=[deeprelay/glm-5.3-flash]
CSA__MODELS__FALLBACKS__FAST=[deeprelay/glm-5.3-flash]
CSA__RESILIENCE__MODEL_TIMEOUT_S=240
CSA__RESILIENCE__ROLE_TIMEOUTS__FEASIBILITY=240
CSA__RESILIENCE__MAX_CONCURRENT_MODEL_CALLS=4
CSA__RESILIENCE__MAX_MODEL_RETRIES=1
CSA__RESILIENCE__MAX_TOOL_TURNS=8
CSA__GROUNDING__MAX_PAGE_CHARS=10000
LANGSMITH_TRACING=false
CSA__MODELS__EMBEDDING_MODEL=ollama:nomic-embed-text:latest
CSA__MODELS__EMBEDDING_DIMS=768

# Local Postgres + pgvector
CSA_POSTGRES_URI=$PG_URI
EOF
  echo "Created .env template; add your DEEPRELAY_API_KEY (or Google/Anthropic key) to .env."
else
  echo "Keeping existing .env file."
fi

cat > "$ROOT_DIR/.csa/langgraph.json" <<'EOF'
{
  "dependencies": ["."],
  "graphs": {
    "csa": "./src/csa/graph/build.py:make_graph"
  },
  "env": ".env",
  "store": {
    "index": {
      "embed": "./src/csa/memory/store.py:aembed_texts",
      "dims": 768
    }
  }
}
EOF

echo "Setup complete."
echo "Start the dev server and dedicated chatbot UI with:"
echo "  PATH=\"$ROOT_DIR/.venv/bin:\$PATH\" $ROOT_DIR/.venv/bin/langgraph dev --config $ROOT_DIR/.csa/langgraph.json --no-browser --no-reload --allow-blocking"
echo "  $ROOT_DIR/.venv/bin/csa ui --port 3000"
echo "UI endpoints once running:"
echo "  Chatbot UI: http://127.0.0.1:3000"
echo "  API:        http://127.0.0.1:2024"
echo "  Studio UI:  https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024"

if [[ "$START_SERVER" == true ]]; then
  export PATH="$ROOT_DIR/.venv/bin:$PATH"
  exec "$ROOT_DIR/.venv/bin/langgraph" dev --config "$ROOT_DIR/.csa/langgraph.json" --no-browser --no-reload --allow-blocking
fi
