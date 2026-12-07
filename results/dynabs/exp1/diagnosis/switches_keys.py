"""Switches: the key the learner sees in turn_on(s1) and turn_on(s2), and its greedy flip."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "scripts")
from dynabs_exp1 import FINAL_RUN, starting
from dynabs_problems import make_problem
from reprel.agents.agent_pool import AgentPool
from reprel.agents.q_learning import QLearningAgent
from reprel.dynabs.loop import EVAL_OFFSET
from reprel.dynabs.model import ModelSet
from reprel.dynabs.unroll import abstraction
from reprel.execution.evaluation import train
from reprel.execution.executor import RePReLExecutor

problem = make_problem("switches")
model = ModelSet({op: c[0] for op, c in starting(problem, "", "1a", Path("."), 3000).items()})
abst = abstraction(model)
dom = problem.domain
rng = np.random.default_rng(0)
state = dom.reset(rng)
plan = problem.planner.plan(state, dom.goal(state)) if hasattr(problem.planner, "plan") else None
print("plan:", plan)
for op in plan or []:
    print(op, "key:", sorted(map(str, abst.abstract(state, op))))
pool = AgentPool(lambda: QLearningAgent(dom.n_actions, problem.alpha, problem.gamma))
ex = RePReLExecutor(dom, problem.planner, abst, pool, problem.executor)
seed = [3000, FINAL_RUN]
h = train(ex, np.random.default_rng(seed), total_steps=10_000, eval_every=problem.eval_every,
          eval_episodes=problem.eval_episodes, eval_epsilon=problem.eval_epsilon,
          schedule=problem.schedule, eval_rng=np.random.default_rng([*seed, EVAL_OFFSET]))
print("final success", list(h)[-1].eval.success_rate)
agent = pool.get("turn_on")
for key in agent.q if hasattr(agent, "q") else []:
    q = agent.q[key]
    print(sorted(map(str, key)), "greedy:", dom.actions[int(np.argmax(q))], np.round(q, 1))
