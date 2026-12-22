# Shared input-side basis across experts of a layer vs per-expert low-rank, same bytes.
import numpy as np, sys
exec(open(__file__.replace('shared.py','offline.py')).read().split('res=[]')[0])
out=[]
for k in (0,2):
  for l in (0,10):
    keys=[l*E+e for e in range(0,E,4)]  # 16 experts
    Ms=[]; Et=0
    for key in keys:
        S=sx2[key,:H] if k<2 else sx2[key,H:]
        d=mat(key,k).astype(np.float64); M=d*np.sqrt(S)[None]; Ms.append(M); Et+=(M*M).sum()
    rows,cols=Ms[0].shape; n=len(Ms)
    for frac in (0.05,0.1):
        B=frac*rows*cols*2.5/8*n   # same total bytes for the group
        r_own=int(B/n/((rows+cols)*2))
        own=sum((np.linalg.svd(M,compute_uv=False)**2)[:r_own].sum() for M in Ms)
        # shared: basis V (cols x r) stored once, per expert U (rows x r)
        r_sh=int(B/((cols+n*rows)*2))
        C=sum(M.T@M for M in Ms); w,V=np.linalg.eigh(C); V=V[:,::-1][:,:r_sh]
        sh=sum(((M@V)**2).sum() for M in Ms)
        out.append((['gate','up','down'][k],l,frac,r_own,round(own/Et,3),r_sh,round(sh/Et,3)))
        print(out[-1],flush=True)
