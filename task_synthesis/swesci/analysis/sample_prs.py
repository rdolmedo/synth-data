"""Count merged fix PRs since 2023 per repo and sample a few with files + linked issue.
usage: python -I sample_prs.py REPOS.txt OUT.jsonl COUNTS.csv [per_repo]"""
import json, random, re, subprocess, sys, time, csv
REPOS, OUT, COUNTS = sys.argv[1], sys.argv[2], sys.argv[3]
PER = int(sys.argv[4]) if len(sys.argv) > 4 else 8
random.seed(0)

def gh(args, tries=4):
    for a in range(tries):
        r = subprocess.run(["gh", "api"] + args, capture_output=True, text=True)
        if r.returncode == 0:
            return json.loads(r.stdout)
        if "rate limit" in r.stderr.lower() or "secondary" in r.stderr.lower():
            time.sleep(60)
        else:
            time.sleep(3)
    return None

repos = [l.strip() for l in open(REPOS) if l.strip()]
cw = csv.writer(open(COUNTS, "w", newline="")); cw.writerow(["repo", "fix_title_prs_since_2023"])
with open(OUT, "w") as fh:
    for repo in repos:
        q = f"repo:{repo} is:pr is:merged merged:>=2023-01-01 fix in:title"
        s = gh(["-X", "GET", "search/issues", "-f", f"q={q}", "-f", "per_page=100"])
        time.sleep(2.2)
        if not s:
            continue
        cw.writerow([repo, s["total_count"]])
        items = s["items"]
        for it in random.sample(items, min(PER, len(items))):
            n = it["number"]
            files = gh([f"repos/{repo}/pulls/{n}/files?per_page=100"]) or []
            body = it.get("body") or ""
            issue = None
            m = re.search(r"(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?)\s*:?\s*#(\d+)", body, re.I)
            if m:
                iss = gh([f"repos/{repo}/issues/{m.group(1)}"])
                if iss:
                    issue = {"title": iss.get("title"), "body": (iss.get("body") or "")[:4000]}
            rec = {"repo": repo, "number": n, "title": it["title"], "body": body[:4000],
                   "merged_at": (it.get("pull_request") or {}).get("merged_at"),
                   "files": [{"f": f["filename"], "a": f["additions"], "d": f["deletions"]} for f in files][:60],
                   "n_files": len(files), "issue": issue}
            fh.write(json.dumps(rec) + "\n"); fh.flush()
print("done")
