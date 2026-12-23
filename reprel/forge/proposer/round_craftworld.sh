#!/usr/bin/env bash
# One proposer round for CraftWorld: check + Test (exact Q* at sampled states, with feedback)
# + step-2 refinement of answer_<op>.json in DIR, then the next round's prompt in NEXT.
# Usage (repo root): round_craftworld.sh DIR NEXT OP STATE.json QSTAR.pkl
set -e
D=$1; N=$2; op=$3; S=$4; QP=$5
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run python reprel/forge/proposer/propose.py check --domain craftworld --operator $op --features $S --answer $D/answer_$op.json --out $D/spec_$op.json > $D/check_$op.log 2>&1 || true
uv run python reprel/forge/craftworld_audit.py --operator $op --spec "proposal=$D/spec_$op.json" --feedback proposal --feedback-out $D/audit_$op.json --cache $QP --value-tol ${VALUE_TOL:-0.15} --out $D/audit_md > $D/audit_$op.log 2>&1
uv run python reprel/forge/proposer/refine_proposal.py --domain craftworld --operator $op --spec $D/spec_$op.json --out $D/step2_$op.json > $D/step2_$op.log 2>&1
mkdir -p $N
python3 - "$D" "$N" "$op" <<'PY'
import json, sys
from pathlib import Path
sys.path.insert(0, 'reprel/forge/proposer')
from feedback import build
D, N, op = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
first = (D.parent / 'r1' / f'prompt_{op}.txt').read_text()
a = json.loads((D / f'answer_{op}.json').read_text()); st = json.loads((D / f'step2_{op}.json').read_text()); au = json.loads((D / f'audit_{op}.json').read_text())
(N / f'prompt_{op}.txt').write_text(build(first, a, st, au))
left = {t: r.get('conflict groups left') for t, r in st['targets'].items()}
print(op, 'abstract states', au['abstract states'], 'lost share', au['share'], 'held back added', st.get('held back added'), 'conflicts left', left)
PY
