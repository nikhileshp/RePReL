# The abstraction, formally (draft, December 31, 2026)

Asked for by Nick: "We need to formalize the abstraction". One operator at a time. Open choices are marked.

## 1. The relational problem
A relational MDP is $\mathcal R = (\mathcal T, \mathcal P, \mathcal A, T, R)$: object types, predicates, action schemas, lifted
transition and reward. An **instance** $M$ fixes a finite set of objects $O_M$; it is a finite goal MDP with ground states $S_M$
(sets of ground atoms), ground actions $A_M(s)$, transition function $T_M$. An operator $o(X)$ with arguments $X$ is bound to
objects $x$ of $M$; its goal states are $G_M^x$. We write a *situation* $u = (M, x, s)$.
$S^+$: situations from which $G_M^x$ can be reached with probability 1 by some policy. (Deterministic domains: can be reached.)

## 2. The abstraction
An abstraction is a pair $\alpha = (\phi, \psi)$ of finite tuples of **lifted features**:
- $\phi(u) = (\phi_1(u), \dots, \phi_m(u))$, the **abstract state**, each $\phi_i$ with finitely many values;
- $\psi(u, a) = (\mathrm{name}(a), \psi_1(u, a), \dots, \psi_k(u, a))$, the **abstract action** of the ground action $a$.

**Lifted** means that names of objects do not matter: for every renaming $\sigma$ of objects that keeps types,
$\phi(\sigma u) = \phi(u)$ and $\psi(\sigma u, \sigma a) = \psi(u, a)$. So $\alpha$ is defined on every instance of $\mathcal R$, of any size.

For a set of instances $\mathcal M$: $Z_{\mathcal M} = \{\phi(u)\}$ is the finite set of abstract states that occur, and
$B(z) = \bigcap_{u : \phi(u) = z} \{\psi(u, a) : a \in A(u)\}$ are the abstract actions that exist in all situations of $z$.

## 3. A policy on the abstraction
An **abstract policy** is $\pi : Z \to B$ with $\pi(z) \in B(z)$. In situation $u$ it draws uniformly one of the ground actions
$\{a \in A(u) : \psi(u, a) = \pi(\phi(u))\}$. So one $\pi$ acts in every instance.

## 4. Two properties, on a set of instances $\mathcal M$
- **$\pi^*$-irrelevant** (Li, Walsh, Littman 2006, here with abstract actions): for every $z \in Z_{\mathcal M}$ there is $b \in B(z)$ such that in
  every $u$ with $\phi(u) = z$ every ground action with $\psi(u, a) = b$ is optimal.
- **Goal-reaching:** there is ONE abstract policy $\pi$ that is proper on $\mathcal M$: from every $u \in S^+$ it reaches the goal with probability 1.

In deterministic domains in which every step costs, $\pi^*$-irrelevant implies goal-reaching; the reverse is false (detours).
Both are properties of $\alpha$ and $\mathcal M$. Goal-reaching on the training instances says nothing about others without a proof.

## 5. Splitting
A **question** is a lifted yes/no feature $q$. The **split** of the abstract state $z$ by $q$ is
$\phi'(u) = (z, q(u))$ if $\phi(u) = z$, and $\phi'(u) = \phi(u)$ otherwise. Every other abstract state stays as it is. A **refinement** of
$\phi$ is the result of finitely many splits, also of abstract states made by earlier splits.

**Problem (smallest goal-reaching refinement).** Given $\alpha_0 = (\phi_0, \psi)$, a finite set $Q$ of questions, and training instances
$\mathcal M$: find a refinement $\phi$ of $\phi_0$ with the fewest splits such that $(\phi, \psi)$ is goal-reaching on $\mathcal M$, or report that none exists.

Every split adds at most one abstract state, so few splits mean few abstract states. $\psi$ is fixed here: if no refinement works, the
actions are too coarse, or $Q$ lacks a question.

## 6. Relation to others
- **D2L** (Frances, Bonet, Geffner 2021): $\phi$ = the truth values of ALL selected features in every state; minimized is the size of the
  features, from an empty set. A feature splits every abstract state at once; our question splits one.
- **CAT+RL** (Dadvar et al. 2023): splits like ours, but by ranges of variables of one MDP, not lifted.
- **Sensor synthesis** (Chatterjee et al. 2018): $\phi$ is an observation function of one POMDP, labels per state, not lifted.
- **Heck et al. 2025**: a decision tree is a pair of $\phi$ (the leaves) and $\pi$; the environments share one set of states.

## 7. Open choices
1. Loops: allowed if left with probability 1 (as written), or forbidden as in D2L ("every run arrives").
2. One abstract action per abstract state, or a set of them, as our code allows for ties.
3. Fewest splits, or fewest abstract states. They differ if a split separates nothing that occurs in $\mathcal M$.

## 8. What is known and what is ours (December 31; sources marked * were not read themselves)
| Part | Status |
|---|---|
| relational MDP | known: Boutilier, Reiter, Price 2001* |
| $\phi$, state abstraction; $\pi^*$-irrelevance | known: Li, Walsh, Littman 2006; with abstract actions: our addition |
| $\psi$, abstract actions through changes of features; one $\pi$ from features to abstract actions that solves every instance | known: Bonet, Geffner, IJCAI 2018, arXiv 1801.10055, Def. 1 (summary read). Our sections 2 and 3 should build on it |
| logical abstract states and policies | Kersting, De Raedt 2004*: read before writing, may be close to sections 2 and 3 |
| proper policy | known: Bertsekas, Tsitsiklis 1991 |
| splitting single abstract states | known: U-Tree, CAT+RL and others; with lifted questions on many instances: not found |
| goal-reaching as a property of $(\phi, \psi)$ on $\mathcal M$ | not found, ours |
| smallest goal-reaching refinement of a given abstraction | not found, ours; closest: sensor synthesis 2018, D2L 2021 |

## 9. Goal-reaching is a property of $(\phi, \psi)$ on $\mathcal M$ (Nick, December 31, 00:16 UTC)
Not of the abstraction alone, and not of the policy in use: it says that a proper $\pi$ exists. "Goal-reachability" is a property of
a situation (membership in $S^+$) and is not used for the abstraction.

**Splitting keeps it.** Let $(\phi, \psi)$ be goal-reaching on $\mathcal M$ with $\pi$, and $\phi'$ a split of $z$ by $q$. Put $\pi'(z, \cdot) = \pi(z)$ and
$\pi' = \pi$ elsewhere. The situations of $(z, 0)$ and $(z, 1)$ are subsets of those of $z$, so $\pi(z) \in B(z, \cdot)$, and $\pi'$ draws from
the same ground actions as $\pi$ in every situation. So $\pi'$ is proper on $\mathcal M$. The same holds on every subset of $\mathcal M$: fewer
instances never destroy the property, more instances can.

## 10. Why not a property of the abstract MDP (Nick, December 31, 00:17 UTC)
The abstract MDP (Li, Walsh, Littman 2006) averages the ground transitions of an abstract state with weights $w(u) > 0$. Let $\pi$ be an
abstract policy, finite $\mathcal M$, every situation in $S^+$.

- **Necessary:** if $\pi$ is proper on $\mathcal M$, every $u$ has a path to the goal under $\pi$; its image is a path of positive probability in the
  abstract MDP from every $z \in Z_{\mathcal M}$, so $\pi$ is proper there.
- **Not sufficient:** let $z$ hold $u_1$, from which $\pi$ reaches the goal, and $u_2$, from which $\pi$ stays in $\{u_2, u_3\}$, $\phi(u_3) = z$. The
  average leaves $z$ with positive probability in every step, so $\pi$ is proper in the abstract MDP, but never arrives from $u_2$.
  This is CraftWorld's "far" with a free and with a blocked way.

So the property is evaluated on the ground MDPs, with policies that see only $\phi(u)$. Under model-irrelevance (bisimulation) the two agree.
