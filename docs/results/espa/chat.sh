# chat.sh NAME BIN WHO PAUSE TURNS SERVER_ARGS...
name=$1 bin=$2 who=$3 pause=$4 turns=$5; shift 5
cd /home/user/exp
$bin serve --pack /home/user/packs/olmoe --port 8099 --slots ${SLOTS:-1} --ctx 2048 --max-tokens 64 --threads 4 --chat-template chat.jinja --spill-dir /home/user/exp/spill "$@" 2> srv.$name.log & pid=$!
for i in $(seq 60); do curl -s localhost:8099/health >/dev/null && break; sleep 0.5; done
python3 -I /home/user/src/tidal/tools/bench/long_chat.py http://localhost:8099 /home/user/data/wt/wikitext-2-raw/wiki.test.raw --who $who --pause $pause --turns $turns --agents ${SLOTS:-1} > chat.$name.jsonl
kill $pid; wait $pid 2>/dev/null
tail -1 chat.$name.jsonl
