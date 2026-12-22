#!/usr/bin/env python3
# Run a command and print its JSON output with the child's peak resident set size added.
import resource, subprocess, sys, json
p = subprocess.run(sys.argv[1:], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
kib = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
out = json.loads(p.stdout.strip().splitlines()[-1])
out["peak_rss_mb"] = kib * 1024 / 1e6
print(json.dumps(out))
