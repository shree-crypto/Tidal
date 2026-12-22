# Offline error-per-byte of repair kinds on OLMoE gate/up/down matrices (activation-weighted).
import json, sys, numpy as np
P=sys.argv[1] if len(sys.argv)>1 else 'pack'  # pack directory
meta=json.load(open(P+'/tidal.json')); c=meta['config']
L,E,H,I=c['layers'],c['experts'],c['hidden'],c['inter']
brec,lrec,lpay=meta['base_rec'],meta['low_rec'],meta['low_payload']
base=np.memmap(P+'/base.bin',dtype=np.uint8,mode='r'); low=np.memmap(P+'/low.bin',dtype=np.uint8,mode='r')
sx2=np.fromfile('./sx2.f32',dtype=np.float32).reshape(L*E,H+I)
G=64
def unpack(p):  # p: [..., 16] bytes -> [..., 64] codes, interleaved layout
    p=p.astype(np.uint8)
    return np.concatenate([(p>>s)&3 for s in (0,2,4,6)],axis=-1)
def mat(key,k):
    rows,cols=(I,H) if k<2 else (H,I)
    ng=cols//G
    bsz=rows*ng*20; lsz=rows*ng*16
    bo=[0,I*(H//G)*20,2*I*(H//G)*20][k]; lo=[0,I*(H//G)*16,2*I*(H//G)*16][k]
    b=np.asarray(base[key*brec+bo:key*brec+bo+bsz]).reshape(rows,ng,20)
    l=np.asarray(low[key*lrec+lo:key*lrec+lo+lsz]).reshape(rows,ng,16)
    s=b[:,:,0:2].copy().view(np.float16).astype(np.float32)
    m=b[:,:,2:4].copy().view(np.float16).astype(np.float32)
    hi=unpack(b[:,:,4:20]).astype(np.float32); lo_=unpack(l).astype(np.float32)
    d=((lo_-1.5)*s).reshape(rows,cols)   # exact - base
    return d
res=[]
keys=[l*E+e for l in (0,5,10,15) for e in range(0,E,8)]
for k in (0,1,2):
  for key in keys:
    S=sx2[key,:H] if k<2 else sx2[key,H:]
    if S.sum()==0: continue
    d=mat(key,k).astype(np.float64); rows,cols=d.shape
    sc=d*d*S[None,:]; Et=sc.sum()
    out={'k':k,'key':key}
    base_bytes=rows*cols*2.5/8
    for frac in (0.01,0.05,0.1,0.25):
        B=frac*base_bytes
        n=int(B/6); top=np.partition(sc.ravel(),-n)[-n:].sum() if n>0 else 0
        out[f'sparse{frac}']=top/Et
        # random control at same count
        out[f'random{frac}']=n/(rows*cols)
        r=int(B/((rows+cols)*2)); 
        out[f'lr_r{frac}']=r
    # group offsets: 2 bytes per group, = 0.0625*... of base
    dg=d.reshape(rows,cols//G,G); Sg=S.reshape(cols//G,G)[None]
    num=(dg*Sg).sum(-1); den=Sg.sum(-1)
    out['offset_frac_bytes']=rows*(cols//G)*2/base_bytes
    out['offset']=(num**2/np.maximum(den,1e-30)).sum()/Et
    num=(d*S[None]).sum(-1); out['rowconst']=(num**2/S.sum()).sum()/Et
    M=d*np.sqrt(S)[None]; sv=np.linalg.svd(M,compute_uv=False)**2
    for frac in (0.01,0.05,0.1,0.25):
        r=out[f'lr_r{frac}']; out[f'lowrank{frac}']=sv[:r].sum()/Et
    res.append(out); print(json.dumps(out),flush=True)
json.dump(res,open('./offline.json','w'))
