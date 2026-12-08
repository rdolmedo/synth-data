"""Classify sampled fix PRs for SWE-bench-Science-style task fit. usage: python -I classify_prs.py IN.jsonl OUT.jsonl URL [conc]"""
import json, re, sys, urllib.request, concurrent.futures as cf, time
IN, OUT, URL = sys.argv[1], sys.argv[2], sys.argv[3].rstrip("/")
CONC = int(sys.argv[4]) if len(sys.argv) > 4 else 32

TARGET = """Target task style (what we want to build training tasks from): a bug in a scientific library's own code that makes a
scientific workflow produce a wrong or inconsistent result. Typical cases: the same physical system or data expressed in an
equivalent form (different cell, ordering, frame, padding, orientation, units) gives a different answer; unit, sign or
convention errors; broken physical invariants or implausible magnitudes; wrong handling of periodic boundaries, grid edges,
degenerate or sparse inputs; scientific file formats misparsed or not round-tripped; numerical instability in difficult
regimes; a documented method branch that is missing or stubbed. Most such bugs are SILENT (no crash). A good task needs the
bug to be reproducible offline on a CPU (2 cores, 8 GB) with small bundled or synthetic data, and correct behavior that a
domain-aware engineer can establish from the method/documentation, so hidden tests can check that a fix generalizes."""

SCHEMA = """Return ONLY JSON with keys:
"genuine_bug_fix": true if the PR fixes incorrect behavior of existing library code (false for features, docs, CI,
  packaging, typing, refactors, test-only changes, deprecations, dependency bumps),
"bug_area": one of ["scientific_computation", "scientific_io_or_data_model", "api_or_input_handling",
  "infrastructure_or_packaging", "plotting_or_ui", "performance", "not_a_bug"],
"silent_wrong_result": true/false (the bug produced wrong output without an error),
"contract": list (0-3) from ["representation_invariance", "units_and_conventions", "physical_invariant",
  "numerical_stability", "boundary_or_edge_regime", "file_format_or_data_model", "statistical_or_inference",
  "missing_algorithmic_capability"],
"offline_cpu_reproducible": true/false (reproducible offline on CPU with small data; false if it needs a GPU, network
  services, cloud data, huge datasets or special hardware),
"fix_size": one of ["tiny", "small", "medium", "large"] (<10, 10-50, 50-200, >200 changed library lines; estimate),
"task_fit": one of ["strong", "plausible", "weak", "none"] for the target task style,
"reason": "<= 25 words"."""

def fmt(p):
    files = "\n".join(f"  {f['f']} (+{f['a']}/-{f['d']})" for f in p["files"][:40])
    iss = f"\nLinked issue: {p['issue']['title']}\n{p['issue']['body'][:2500]}" if p.get("issue") else ""
    return (f"{TARGET}\n\nRepository: {p['repo']}\nPR #{p['number']}: {p['title']}\n\nPR description:\n{p['body'][:2500]}\n"
            f"{iss}\n\nChanged files ({p['n_files']}):\n{files}\n\n{SCHEMA}")

def one(p):
    body = {"model": "deepseek-v41-flash-1017", "temperature": 0.3, "max_tokens": 16000,
            "messages": [{"role": "user", "content": fmt(p)}],
            "chat_template_kwargs": {"thinking": True, "reasoning_effort": "high"}}
    err = ""
    for a in range(4):
        try:
            req = urllib.request.Request(URL + "/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=1200) as resp:
                txt = json.load(resp)["choices"][0]["message"]["content"]
            lab = json.loads(re.search(r"\{.*\}", txt, re.S).group(0))
            return {"repo": p["repo"], "number": p["number"], "title": p["title"], "n_files": p["n_files"], **lab}
        except Exception as e:
            err = repr(e)[:200]; time.sleep(3 * (a + 1))
    return {"repo": p["repo"], "number": p["number"], "error": err}

prs = [json.loads(l) for l in open(IN)]
with open(OUT, "w") as fh, cf.ThreadPoolExecutor(CONC) as ex:
    for res in ex.map(one, prs):
        fh.write(json.dumps(res) + "\n"); fh.flush()
print(len(prs))
