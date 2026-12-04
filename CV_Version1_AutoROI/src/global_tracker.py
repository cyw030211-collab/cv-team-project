"""Conservative cross-camera association using synchronized overlap observations."""
from collections import defaultdict,Counter
import numpy as np
from scipy.optimize import linear_sum_assignment

def associate(frames,gate=1.2,min_votes=3):
    votes=Counter()
    for group in frames.values():
        w=[r for r in group if r['camera']=='wide']; z=[r for r in group if r['camera']=='zoom']
        if not w or not z: continue
        D=np.linalg.norm(np.array([[r['x'],r['y']] for r in w])[:,None,:]-np.array([[r['x'],r['y']] for r in z])[None,:,:],axis=2)
        for i,j in zip(*linear_sum_assignment(D)):
            d=D[i,j]
            if d>gate: continue
            # reject ambiguous nearest alternatives
            if any(D[i,k]<d+.35 for k in range(len(z)) if k!=j) or any(D[k,j]<d+.35 for k in range(len(w)) if k!=i): continue
            votes[w[i]['key'],z[j]['key']]+=1
    keys=sorted({r['key'] for g in frames.values() for r in g}); mapping={k:k for k in keys}; links=[]
    for (w,z),n in votes.most_common():
        if n<min_votes: continue
        # strict one-to-one across complete local tracks; ambiguous cases remain separate
        if any(v>=max(min_votes,n*.6) for (a,b),v in votes.items() if (a,b)!=(w,z) and (a==w or b==z)): continue
        if mapping[w]!=w or mapping[z]!=z: continue
        mapping[z]=w; links.append({'wide':w,'zoom':z,'votes':n})
    ids={k:i+1 for i,k in enumerate(sorted(set(mapping.values())))}
    return {k:ids[v] for k,v in mapping.items()},links
