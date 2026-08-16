#!/bin/bash

set -e

echo "=========================================="
echo "Starting Hacker House Goa Voice RAG"
echo "=========================================="

echo "[1/3] Starting FAISS server..."

export PYTHONPATH="$(pwd)"

python3 backend/rag/retrieval/faiss_server.py > /tmp/faiss.log 2>&1 &
FAISS_PID=$!

echo "FAISS PID: $FAISS_PID"

echo "[2/3] Waiting for FAISS..."

READY=0

for i in $(seq 1 180); do

    if curl -fsS http://127.0.0.1:8765/health > /tmp/faiss-health.json 2>/dev/null; then
        echo ""
        echo "=========================================="
        echo "FAISS SERVER READY"
        echo "=========================================="

        cat /tmp/faiss-health.json
        echo ""

        READY=1
        break
    fi

    if ! kill -0 "$FAISS_PID" 2>/dev/null; then
        echo ""
        echo "=========================================="
        echo "FAISS SERVER CRASHED"
        echo "=========================================="

        echo "--- FAISS LOG ---"
        cat /tmp/faiss.log || true

        exit 1
    fi

    if [ $((i % 10)) -eq 0 ]; then
        echo "Still waiting for FAISS... ${i}s"
    fi

    sleep 1
done

if [ "$READY" -ne 1 ]; then

    echo ""
    echo "=========================================="
    echo "FAISS SERVER DID NOT START"
    echo "=========================================="

    echo "--- FAISS LOG ---"
    cat /tmp/faiss.log || true

    kill "$FAISS_PID" 2>/dev/null || true

    exit 1
fi

echo "[3/3] Starting Node server..."

exec node dist/server.cjs