#!/usr/bin/env python3
"""sum.py FILE...: medians (lowest-highest) per memory cap and engine. Cold = first request after start, warm = the others."""
import json,sys,statistics as st
g={};err={}
for f in sys.argv[1:]:
    for l in open(f):
        r=json.loads(l); k=(r["cap_gb"],r["name"],r.get("plen"))
        if "error" in r: err[(r["cap_gb"],r["name"])]=r["error"]; continue
        g.setdefault(k,{}).setdefault(r["state"],[]).append(r)
def m(rs,k): 
    v=[r[k] for r in rs]; return f"{st.median(v):.1f} ({min(v):.1f}-{max(v):.1f})"
print("| cap GB | engine | prompt | n warm | write tok/s warm | write cold | read tok/s warm | first token s warm / cold | SSD MB per written token | SSD MB per prompt token | cores busy writing | private GB | peak GB |\n|--:|---|--:|--:|---|---|---|---|---|---|--:|--:|--:|")
for k in sorted(g,key=lambda k:(k[0] or 99,str(k[2]),k[1]),reverse=True):
    w,c=g[k].get("warm",[]),g[k].get("cold",[])
    print("|",k[0] or "all (16.9)","|",k[1],"|",k[2],"|",len(w),"|",m(w,"write_tok_s"),"|",m(c,"write_tok_s"),"|",m(w,"read_tok_s"),"|",f"{st.median(r['first_token_s'] for r in w):.1f} / {st.median(r['first_token_s'] for r in c):.1f}","|",m(w,"ssd_mb_per_token"),"|",m(w,"ssd_mb_per_prompt_token"),"|",f"{st.median(r['cpu_cores_write'] for r in w):.1f}","|",max(r["peak_private_gb"] for r in w+c),"|",max(r["peak_gb"] for r in w+c),"|")
for k,e in err.items(): print("error",k,e)
