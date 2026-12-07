"""Does the evaluation interval change training? Taxi, 1 passenger, D-FOCI abstraction,
seed [3000, 1000], 100,000 steps, evaluated every 5,000 vs every 20,000 steps: compare the
Q-tables at the end and the final evaluations."""
import sys
sys.path.insert(0, "scripts")
import numpy as np
from dynabs_problems import make_problem
from reprel.abstraction.abstraction import make_abstraction
from reprel.dynabs.actions import learner
from reprel.dynabs.loop import EVAL_OFFSET
from reprel.execution.evaluation import train

problem = make_problem("taxi", 1)
tables, finals = [], []
for every in (5_000, 20_000):
    made = make_abstraction("dfoci", signature=problem.domain.predicates, spec="taxi")
    executor, pool, _ = learner(problem, made)
    seed = [3000, 1000]
    history = list(train(executor, np.random.default_rng(seed), total_steps=100_000,
                         eval_every=every, eval_episodes=problem.eval_episodes,
                         eval_epsilon=problem.eval_epsilon, schedule=problem.schedule,
                         eval_rng=np.random.default_rng([*seed, EVAL_OFFSET])))
    tables.append({op: pool.get(op).state_dict()["q"] for op in problem.operators})
    finals.append((history[-1].env_steps, history[-1].eval.success_rate, len(history)))
    print(f"every {every}: evaluations {len(history)}, last at {history[-1].env_steps} steps, "
          f"success {history[-1].eval.success_rate}")
same = all(
    tables[0][op].keys() == tables[1][op].keys()
    and all(np.array_equal(tables[0][op][k], tables[1][op][k]) for k in tables[0][op])
    for op in problem.operators
)
print("identical Q-tables at the end:", same)
