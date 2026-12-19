#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-api}"

mkdir -p inbox results data domain_contracts

if [ ! -f .env ]; then
  if [ -f .env.example ]; then
    cp .env.example .env
  else
    touch .env
  fi

  if [ -t 0 ]; then
    echo ""
    echo "=== Configurazione iniziale Data Factory OS ==="
    read -r -p "Inserisci la License Key (oppure Invio per saltare): " LIC_KEY
    read -r -p "Inserisci la Gemini API Key (oppure Invio per Dry-Run / configurare dopo): " GEM_KEY

    if [ -n "$LIC_KEY" ]; then
      if grep -q "^DATA_FACTORY_LICENSE_KEY=" .env; then
        sed -i.bak "s|^DATA_FACTORY_LICENSE_KEY=.*|DATA_FACTORY_LICENSE_KEY=${LIC_KEY}|" .env && rm -f .env.bak
      else
        printf "\nDATA_FACTORY_LICENSE_KEY=%s\n" "$LIC_KEY" >> .env
      fi
    fi

    if [ -n "$GEM_KEY" ]; then
      if grep -q "^GEMINI_API_KEY=" .env; then
        sed -i.bak "s|^GEMINI_API_KEY=.*|GEMINI_API_KEY=${GEM_KEY}|" .env && rm -f .env.bak
      else
        printf "\nGEMINI_API_KEY=%s\n" "$GEM_KEY" >> .env
      fi
    fi
    echo "Configurazione salvata in .env."
  fi
fi

echo "Checking for Data Factory OS updates..."
export DF_PULL_POLICY="always"
if ! docker compose pull --quiet 2>/dev/null; then
  echo "Registry unreachable; starting with cached local image." >&2
  export DF_PULL_POLICY="missing"
fi

if [ "$MODE" = "batch" ]; then
  docker compose --profile batch run --rm batch-inbox
else
  docker compose up -d --remove-orphans
  docker compose ps
  echo "Data Factory OS Web UI: http://localhost:8000"
fi
