for r in 1 2 3; do for k in 0 6 5 4; do
./tidal-new ppl --pack /home/user/packs/olmoe --text w60k.txt --prefix 64 --ctx 256 --max-tokens 1280 --mode full --cache-mb 1700 --threads 4 --max-experts $k 2>/dev/null | python3 -c "
import json,sys
j=json.loads(sys.stdin.read()); print(json.dumps(dict(max_experts=$k,tokens=j['tokens_scored'],ppl=round(j['ppl'],3),decode_tok_s=round(j['decode_tok_s'],1))))"
done; done
