#!/usr/bin/env bash
# One proposer round for Box World: check + audit + step-2 refinement of answer_<op>.json in
# DIR, then the next round's prompt (feedback) in NEXT. Usage: round.sh DIR NEXT OP STATE.json
set -e
D=$1; N=$2; op=$3; S=$4
uv run python reprel/forge/proposer/propose.py check --domain boxworld --operator $op --features $S --answer $D/answer_$op.json --out $D/spec_$op.json > $D/check_$op.log 2>&1
uv run python reprel/forge/proposer/audit_feedback.py --operator $op --spec $D/spec_$op.json --passengers 2 --out $D/audit_$op.json > $D/audit_$op.log 2>&1
uv run python reprel/forge/proposer/refine_proposal.py --operator $op --spec $D/spec_$op.json --out $D/step2_$op.json > $D/step2_$op.log 2>&1
mkdir -p $N
python3 - "$D" "$N" "$op" <<'PY'
import json, sys
from pathlib import Path
sys.path.insert(0, 'reprel/forge/proposer')
from feedback import build
D, N, op = map(Path, sys.argv[1:3]) + [sys.argv[3]] if False else (Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
first = sorted(D.parent.glob('r1/prompt_' + op + '.txt'))[0].read_text()
a = json.loads((D / f'answer_{op}.json').read_text()); st = json.loads((D / f'step2_{op}.json').read_text()); au = json.loads((D / f'audit_{op}.json').read_text())
(N / f'prompt_{op}.txt').write_text(build(first, a, st, au))
print(op, 'abstract states', au.get('abstract states'), 'lost share', au.get('share'), 'held back added', st.get('held back added'))
PY
