"""Keep only scientific-domain libraries (DeepSeek, no thinking). usage: python -I classify_repos.py IN.csv OUT.jsonl URL [conc]"""
import csv, json, re, sys, os, urllib.request, concurrent.futures as cf, time
IN, OUT, URL = sys.argv[1], sys.argv[2], sys.argv[3].rstrip("/")
CONC = int(sys.argv[4]) if len(sys.argv) > 4 else 32
rows = [r for r in csv.DictReader(open(IN)) if r["merged_prs"] and int(r["merged_prs"]) >= 50 and r["pushed"] >= "2024-06"]
PROMPT = """Classify this GitHub repository.

Repository: {repo}
Stars: {stars}
Topics: {topics}
Description: {description}

KEEP it only if it is a reusable software library or package that implements domain-science or engineering computations
(physics, chemistry, materials, biology/genomics, neuroscience, medical imaging, earth/climate/ocean, astronomy, energy,
structural/mechanical engineering, numerical methods for science), such that a bug could silently produce a scientifically
wrong result (wrong units, broken invariants, wrong physics, misparsed scientific file formats).
DROP: applications/GUIs/dashboards/web services, general ML or deep-learning frameworks and model zoos, generic data or
plotting tooling, tutorials/courses/awesome lists/agent skills, home automation, finance/trading, generic utilities.

Return ONLY JSON: {{"keep": true|false, "field": "<short field name or none>"}}"""

def one(r):
    body = {"model": "deepseek-v41-flash-1017", "temperature": 0.0, "max_tokens": 200,
            "messages": [{"role": "user", "content": PROMPT.format(**r)}],
            "chat_template_kwargs": {"thinking": False}}
    for a in range(4):
        try:
            req = urllib.request.Request(URL + "/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as resp:
                txt = json.load(resp)["choices"][0]["message"]["content"]
            lab = json.loads(re.search(r"\{.*\}", txt, re.S).group(0))
            return {**r, **lab}
        except Exception as e:
            err = repr(e)[:200]; time.sleep(3 * (a + 1))
    return {**r, "error": err}

with open(OUT, "w") as fh, cf.ThreadPoolExecutor(CONC) as ex:
    for res in ex.map(one, rows):
        fh.write(json.dumps(res) + "\n")
print(len(rows))
