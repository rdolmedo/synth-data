import csv, json, subprocess, sys
IN, OUT = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(IN)))
out = []
for i in range(0, len(rows), 80):
    chunk = rows[i:i+80]
    parts = []
    for j, r in enumerate(chunk):
        o, n = r["repo"].split("/", 1)
        parts.append(f'r{j}: repository(owner:{json.dumps(o)}, name:{json.dumps(n)}) {{ description primaryLanguage {{ name }} pullRequests(states:MERGED) {{ totalCount }} }}')
    q = "query {" + "\n".join(parts) + "}"
    res = subprocess.run(["gh", "api", "graphql", "-f", f"query={q}"], capture_output=True, text=True)
    data = json.loads(res.stdout).get("data", {}) if res.stdout else {}
    for j, r in enumerate(chunk):
        d = data.get(f"r{j}") or {}
        r["description"] = (d.get("description") or "").replace("\n", " ")[:300]
        r["merged_prs"] = (d.get("pullRequests") or {}).get("totalCount", "")
        out.append(r)
with open(OUT, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
print(len(out), sum(1 for r in out if r["description"]))
