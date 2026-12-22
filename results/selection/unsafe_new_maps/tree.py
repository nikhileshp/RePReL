def errors(members: list, optimal: dict) -> int:
    c = Counter(a for s in members for a in optimal[s])
    return len(members) - (max(c.values()) if c else 0)


def spread(members: list, optimal: dict) -> float:
    c, n = Counter(frozenset(optimal[s]) for s in members), len(members)
    return -sum(v * math.log(v / n) for v in c.values())


def grow(members: list, feats: dict, optimal: dict) -> tuple | None:
    """None = leaf; else (feature index, value, yes subtree, no subtree)."""
    if errors(members, optimal) == 0:
        return None
    best = None
    for j in range(len(feats[members[0]])):
        for v in sorted({feats[s][j] for s in members}, key=repr):
            yes = [s for s in members if feats[s][j] == v]
            if len(yes) == len(members):
                continue
            no = [s for s in members if feats[s][j] != v]
            score = (errors(yes, optimal) + errors(no, optimal),
                     round(spread(yes, optimal) + spread(no, optimal), 9))
            if best is None or score < best[0]:
                best = (score, j, v, yes, no)
    if best is None:
        return None
    _, j, v, yes, no = best
    return (j, v, grow(yes, feats, optimal), grow(no, feats, optimal))


def leaf(tree: tuple | None, z: tuple) -> tuple:
    path = []
    while tree is not None:
        j, v, yes, no = tree
        hit = z[j] == v
        path.append((j, repr(v), hit))
        tree = yes if hit else no
    return tuple(path)


