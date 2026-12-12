from reprel.abstraction.nodes import build_node_sets
from reprel.largo.compress import abstract_model, drop_test
from reprel.largo.scope import conditioned_join_columns
from reprel.problems import make_problem
from reprel.scripts.largo_run import collect

F = "exists Q,Location. at(Q,Location) & at(taxi,Location) & not delivered(Q)"
for seed in range(5):
    p = make_problem("taxi", passengers=3)
    ns = build_node_sets(p.domain, p.planner.operator_specs)
    t = collect(p, 15000, seed)["pickup"]
    for c in conditioned_join_columns(ns["pickup"]):
        if c.name == F:
            t.add_column(c)
    kept = ["at(P,Location)", "at(taxi,Location)", F]
    m = abstract_model(t, kept)
    cov = len(m.step) / (len(m.key) * p.domain.n_actions)
    r = drop_test(t, kept, [F], p.gamma)
    print(
        seed, f"coverage {cov:.0%}", "merged", r.merged, "disagree", r.disagree,
        "untestable", r.untestable, "a*", r.a_star_irrelevant, r.examples[:1], flush=True,
    )
