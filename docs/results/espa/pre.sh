# prefix cache_mb rounds windows
P=$1; C=$2; for r in $(seq $3); do for a in off on; do
./tidal-new ppl --pack /home/user/packs/olmoe --text w60k.txt --prefix $P --ctx $((P+8)) --max-tokens $(( (P+8)*$4 )) --mode tidal --cache-mb $C --threads 4 --prefill-ahead $a 2>/dev/null | python3 -c "
import json,sys
j=json.loads(sys.stdin.read()); print(json.dumps(dict(prefix=$P,cache=$C,ahead='$a',prefill_tok_s=round(j['prefill_tok_s'],2),ppl=j.get('ppl'),read_mb=round(j['prefill_ssd_mb']))))"
done; done
