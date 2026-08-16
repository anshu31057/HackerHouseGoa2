#!/bin/bash

set -e

echo "Starting FAISS server..."

PYTHONPATH="$(pwd)" python backend/rag/retrieval/faiss_server.py &
FAISS_PID=$!

echo "FAISS PID: $FAISS_PID"

echo "Waiting for FAISS server..."

for i in {1..120}; do
    if curl -s http://127.0.0.1:8765/health > /dev/null 2>&1; then
        echo "FAISS server is ready."
        break
    fi

    if ! kill -0 "$FAISS_PID" 2>/dev/null; then
        echo "FAISS server crashed."
        exit 1
    fi

    sleep 1
done

if ! curl -s http://127.0.0.1:8765/health > /dev/null 2>&1; then
    echo "FAISS server did not become ready."
    kill "$FAISS_PID" 2>/dev/null || true
    exit 1
fi

echo "Starting Node server..."

exec node dist/server.cjs