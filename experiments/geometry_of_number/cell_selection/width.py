"""Independent integer certificate for the exact unit-row obstruction. No fitted directions."""
import numpy as np
from ..cell_reference.cell import vertices


def rank_mod_101(matrix):
    m = matrix.copy() % 101
    rank = 0
    for j in range(m.shape[1]):
        pivot = np.flatnonzero(m[rank:,j])
        if not len(pivot):
            continue
        k = int(pivot[0])+rank
        m[[rank,k]] = m[[k,rank]]
        m[rank] = m[rank]*pow(int(m[rank,j]), -1, 101) % 101
        lower = m[rank+1:]
        lower[:] = (lower-lower[:,j,None]*m[rank]) % 101
        rank += 1
    return rank


def check():
    x,y = vertices()
    z = np.column_stack((x,y))
    i,j = np.triu_indices(8)
    # Constant diagonal of both real frames. The coefficients of 1 and φ
    # in ‖X+φY‖² are exactly 4 and 0 at every vertex.
    norm = np.sum(x*x+y*y,axis=1)
    cross = np.sum(2*x*y+y*y,axis=1)
    r = rank_mod_101(z[:,i]*z[:,j])
    if not (np.all(norm==4) and np.all(cross==0) and r==35):
        raise ValueError("coordinate or rank certificate")
    return r


if __name__=="__main__":
    print("PASS. Rank at least",check(),"over the reals. Both radius-two frames have constant row norms.")
