"""Build the next-round proposer prompt: original prompt + previous answer + feedback
(code errors, step-2 counterexamples, audit cases where the optimal action is lost)."""
import json, sys
from pathlib import Path

def fmt(v):
    return json.dumps(v, default=str)

def build(prompt, answer, step2, audit, errors_extra=(), n_ce=3, n_audit=3):
    lines = [prompt.rstrip(), "", "--- Feedback on your previous proposal ---", "",
             "Your previous answer:", json.dumps({k: answer[k] for k in ("keep", "new")}, indent=1), ""]
    errs = list(errors_extra) + [f"{k} (on {c} logged steps)" for k, c in step2.get("code errors", {}).items()]
    if errs:
        lines += ["1. Your code raised errors:"] + [f"   - {e}" for e in errs] + [""]
    ex = [e for e in step2.get("examples", []) if not e["target"].startswith(("at(", "direction(", "neighbor(Dir,Q"))] or step2.get("examples", [])
    if ex:
        lines += ["2. Your variables cannot predict their own next values. In each pair below, two logged steps had the same values of your variables and the same action, but the variable named under 'target' had different next values; the pair differed only in a variable you dropped ('needs'):"]
        for e in ex[:n_ce]:
            lines.append("   - " + fmt({k: e[k] for k in ("target", "action", "proposed values (same in both)", "target next value", "needs", "needed atom values")}))
        lines.append("")
    if audit.get("examples"):
        lines += [f"3. Your variables lose the optimal action in {audit['share']:.0%} of states ({audit['abstract states losing the optimal action']} of your {audit['abstract states']} abstract states). In each case below, your variables give the same values in states A and B, so the agent must take the same action in both, but the optimal actions differ (exact values by value iteration):"]
        for e in audit["examples"][:n_audit]:
            lines.append("   - " + fmt(e))
        lines.append("")
    if audit.get("value gap examples"):
        lines += [f"4. Your variables merge states that share an optimal action but whose optimal values differ by more than {audit.get('value tolerance')} (one step costs 0.1) in {audit['abstract states with a value gap']} of your abstract states. In each case below, states A and B get the same values of your variables, but B is further from finishing; give them different values:"]
        for e in audit["value gap examples"][:n_audit]:
            lines.append("   - " + fmt(e))
        lines.append("")
    lines += ["Revise your proposal so that it fixes these problems while still meeting criteria 1-3. Reply with one JSON object in the same format and nothing else."]
    return "\n".join(lines)

if __name__ == "__main__":
    op, rnd_in, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    base = Path(__file__).parent
    prompt = (base / f"example_prompt_boxworld_{op}.txt").read_text()
    answer = json.loads((rnd_in / f"answer_{op}.json").read_text())
    step2 = json.loads((rnd_in / f"step2_{op}.json").read_text())
    audit = json.loads((rnd_in / f"audit_{op}.json").read_text())
    extra = json.loads(sys.argv[4]) if len(sys.argv) > 4 else []
    out.write_text(build(prompt, answer, step2, audit, extra))
    print(out.read_text())
