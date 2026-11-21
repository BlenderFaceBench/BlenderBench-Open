#!/bin/bash
# Runs in the separate verifier container; /app/hello.txt arrives as an artifact.
mkdir -p /logs/verifier
if [ "$(cat /app/hello.txt 2>/dev/null)" = "Hello, world!" ]; then
    echo '{"reward": 1}' > /logs/verifier/reward.json
else
    echo '{"reward": 0}' > /logs/verifier/reward.json
fi
