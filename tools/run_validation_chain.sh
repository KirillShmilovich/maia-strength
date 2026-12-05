#!/bin/bash
# wait for the user's games to finish scoring, then score + fit the validation set
cd "$(dirname "$0")/.."
. ../.venv/bin/activate
until grep -q "USER SCORING DONE" data/user_scoring.log; do sleep 20; done
python tools/user_ratings.py kunakunakuna kunakunakunakuna 100
python validate.py score && python validate.py fit && echo "VALIDATION CHAIN DONE"
