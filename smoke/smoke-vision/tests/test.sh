#!/bin/bash
# Runs in the separate verifier container; /app/answer.txt arrives as an artifact.
mkdir -p /logs/verifier
answer="$(tr -d '[:space:]' < /app/answer.txt 2>/dev/null | tr '[:lower:]' '[:upper:]')"
if [ "${answer}" = "PELICAN" ]; then
    echo '{"reward": 1}' > /logs/verifier/reward.json
else
    echo '{"reward": 0}' > /logs/verifier/reward.json
fi
