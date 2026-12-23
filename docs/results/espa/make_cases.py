import json,random
from tokenizers import Tokenizer
tk=Tokenizer.from_file('/home/user/models/olmoe/tokenizer.json')
enc=lambda s: tk.encode(s,add_special_tokens=False).ids
R=random.Random(5)
HEAD='''You are an assistant that keeps the access list of an office building. Follow these rules.
1. Read every record before you answer. Each record has a number and an access code.
2. Answer with the code only. Never guess: a wrong code locks the door for an hour.
3. If two records look alike, compare the whole number, not only its first digits.
4. Visitors ask for one record at a time. Do not mention any other record in your answer.
5. Records arrive during the day in the order in which people registered at the desk, and the oldest ones are removed when the list becomes too long.

The desk is open from 8 in the morning until 6 in the evening. Requests outside these hours are written down and answered the next day. Ask the security team if a door stays locked.

Below is the list of records.

'''

out='/home/user/data/'
ids=enc(open(out+'wt/wikitext-2-raw/wiki.test.raw').read())
def text(name,n,steps,win,drop):
    W=128+win+drop*steps+128; st=(len(ids)-W)//n
    with open(out+name,'w') as f:
        for i in range(n):
            w=ids[i*st:i*st+W]; b=w[128:-128]
            P=[w[:128]+b[:win]]+[w[:128]+b[drop*(s+1):win+drop*s] + b[win+drop*s:win+drop*(s+1)] for s in range(steps)]
            f.write(json.dumps(dict(id=f't{i}',steps=P,answer=w[-128:]))+'\n')
text('text1.jsonl',12,1,2000,1000)
text('text4.jsonl',12,4,1200,400)
def lookup(name,n,steps,keep,drop,head=1):
    with open(out+name,'w') as f:
        for i in range(n):
            N=keep+drop*steps; keys=R.sample(range(10000,99999),N); vals=[R.randint(100000,999999) for _ in keys]
            k=R.randrange(drop*steps, N-drop) if steps>1 else R.randrange(drop,N)
            H=enc(HEAD if head else "Below is a list of records.\n\n")
            T=[enc(f"Record {a}: access code {b}.\n") for a,b in zip(keys,vals)]
            q=enc(f"\nQuestion: What is the access code of record {keys[k]}?\nAnswer: The access code is")
            if steps==1: P=[H+sum(T,[]), H+sum(T[drop:],[])]
            else: P=[H+sum(T[s*drop:s*drop+keep],[]) for s in range(steps+1)]
            P[-1]+=q
            f.write(json.dumps(dict(id=f'r{i}',steps=P,answer=enc(f" {vals[k]}")))+'\n')
lookup('look1.jsonl',48,1,42,30)
lookup('look4.jsonl',48,4,60,12)
lookup('look4-short.jsonl',48,4,60,12,0)
