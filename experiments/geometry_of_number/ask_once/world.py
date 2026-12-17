"""Private world generator. The assignment of possible laws is public, actual replies are not."""
from itertools import combinations
import numpy as np

from ..compatibility import world as source
from ..living.study import require
from .observer import TYPES

SEEDS = tuple(range(103101,103109))


def key(seed):
    base = source.make(seed)
    visible, _ = source.split(base,"ordinary3")
    ids = base["ids"]
    rng = np.random.default_rng([seed, 300])
    edges = rng.permutation(list(combinations(range(4),2)))
    laws = np.ones((13,4),bool)
    laws[7:] = False
    for i, pair in enumerate(edges):
        laws[7+i, pair] = True
    groups = [[] for _ in TYPES]
    for x,y in combinations(range(1,len(ids)+1),2):
        z = x ^ y
        if z > y:
            sizes = sorted([9-(x|y).bit_count(), (x & ~y).bit_count(),
                            (y & ~x).bit_count(), (x & y).bit_count()])
            code = int("".join(map(str,sizes)))
            groups[list(TYPES).index(code)].append(sorted(ids[[x-1,y-1,z-1]]))
    def sample(i):
        return groups[i][rng.integers(len(groups[i]))]
    trials = []
    for i in range(7,13):
        goal = sample(i)
        trials.append((goal,[-1]*3,i,-1))
        for j in range(7,13):
            if (laws[i] & laws[j]).sum() == 1:
                trials.append((goal,sample(j),i,j))
    rng.shuffle(trials)
    goals, clues, goal_type, clue_type = map(np.array, zip(*trials))
    return dict(ids=ids, visible=visible, laws=laws, goals=goals, clues=clues,
                goal_type=goal_type, clue_type=clue_type,
                all_groups=np.vstack(groups), kinds=np.repeat(np.arange(13),list(map(len,groups))))


def oracle(data, plan):
    """After choice, give one bit per counterfactual query and compatible law."""
    query = plan["menu"]
    table = {tuple(a):int(k) for a,k in zip(data["all_groups"],data["kinds"])}
    known = set(map(tuple,data["visible"]))
    require(all(table[t] < 7 for t in known), "noncommon positive")
    types = np.full(query.shape[:2],-1)
    truth = np.full((*query.shape[:2],4),-1)
    actual = np.zeros((len(query),4),bool)
    for i,(goal, clue) in enumerate(zip(data["goals"],data["clues"])):
        fixed = [goal] if clue[0] < 0 else [goal, clue]
        forbidden = set(np.concatenate(fixed))
        reserved = [table[tuple(t)] for t in fixed]
        require(all(tuple(t) not in known for t in fixed), "goal exposure")
        actual[i] = True if len(fixed)==1 else data["laws"][reserved[1]]
        require(reserved[0] == data["goal_type"][i] and
                (len(fixed)==1 or reserved[1] == data["clue_type"][i]), "key")
        for j,q in enumerate(query[i]):
            if q[0] < 0:
                continue
            k = table[tuple(q)]
            require(k == j and k not in reserved and not forbidden.intersection(q)
                    and tuple(q) not in known, "question exposure")
            types[i,j] = k
            truth[i,j,actual[i]] = data["laws"][k,actual[i]]
    return dict(replies=truth, compatible=actual, goal_truth=data["laws"][data["goal_type"]],
                question_type=types)


def recovered(data,view):
    ids = data["ids"]
    landmarks = ids[[2**j-1 for j in range(8)] + [len(ids)-1]]
    hubs = view["hubs"]
    if set(landmarks) != set(hubs):
        return False
    order = np.array([list(landmarks).index(i) for i in hubs])
    cuts = ((np.argsort(ids)[:,None]+1) >> order) & 1
    return np.array_equal(cuts ^ cuts[:,:1],view["marks"])
