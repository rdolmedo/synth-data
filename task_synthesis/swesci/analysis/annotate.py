"""Label SWE-bench Science task instructions with DeepSeek (analysis only; never feed labels to generators).

usage: python -I annotate.py RAW_DIR OUT_JSONL ENDPOINT_URL [concurrency]
"""
import json, os, sys, re, concurrent.futures as cf, urllib.request, time

RAW, OUT, URL = sys.argv[1], sys.argv[2], sys.argv[3].rstrip('/')
CONC = int(sys.argv[4]) if len(sys.argv) > 4 else 12

SCHEMA = """Return ONLY a JSON object with these keys:
"task_kind": one of ["repair", "complete_missing_capability", "investigate_then_repair", "reproduce_and_extend"],
"symptom": list (1-3) from ["crash_or_exception", "silent_wrong_value", "non_finite_or_implausible", "inconsistent_across_equivalent_inputs", "incomplete_or_missing_output", "wrong_metadata_or_format", "nondeterminism_or_instability"],
"contract": list (1-3) of the scientific contract being violated, from ["representation_invariance" (same physics/data in an equivalent form must give the same result: cell choice, ordering, coordinate frame, padding, orientation), "units_and_conventions" (units, sign/polarity, reference frames, index or axis conventions), "physical_invariant" (conservation, equilibrium, symmetry, positivity, physically plausible magnitudes), "numerical_stability" (conditioning, precision, convergence, stiff or difficult regimes), "boundary_or_edge_regime" (periodic boundaries, grid edges or faces, sparse data, epoch or time boundaries, degenerate configurations), "file_format_or_data_model" (I/O round trip, parser semantics, format conformance, metadata preservation), "statistical_or_inference" (estimators, sampling, model specification), "missing_algorithmic_capability" (a feature or method branch is absent or stubbed)],
"scientific_field": short phrase (e.g. "computational chemistry", "astronomy", "genomics"),
"artifacts_mentioned": list from ["reproduce_script", "method_or_paper_material", "scientific_fixture_data", "historical_snapshot_framing", "public_report_or_observation_json"],
"localization": one of ["none" (only a symptom), "module_or_feature" (names a subsystem/workflow), "function_or_file" (names specific functions/files)],
"science_knowledge": one of ["low", "medium", "high"] — how much domain science is needed to know what correct behavior is,
"spec_explicitness": one of ["vague" (correct behavior must be inferred), "moderate", "explicit" (exact expected behavior stated)],
"framing": one of ["researcher_or_group_workflow", "plain_software_bug", "migration_or_feature_slice"],
"anti_hardcoding_clause": true/false,
"summary": one sentence (<= 30 words) describing the underlying scientific issue abstractly, without copying phrases from the instruction."""

def call(msgs):
    body = {"model": "deepseek-v41-flash-1017", "messages": msgs, "temperature": 0.3, "max_tokens": 20000,
            "chat_template_kwargs": {"thinking": True, "reasoning_effort": "high"}}
    req = urllib.request.Request(URL + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.load(r)

def one(tid):
    meta = json.load(open(f"{RAW}/t{tid}/metadata.json"))
    instr = open(f"{RAW}/t{tid}/instruction.md").read()
    prompt = (f"You are annotating a benchmark task for a dataset analysis.\n\nRepository: {meta['source_repository']}\n"
              f"Language: {meta['language']}\nDomain label: {meta['domain']}\nTitle: {meta['title']}\n\n"
              f"Instruction given to the coding agent:\n<<<\n{instr}\n>>>\n\n{SCHEMA}")
    for attempt in range(4):
        try:
            r = call([{"role": "user", "content": prompt}])
            txt = r["choices"][0]["message"]["content"]
            m = re.search(r"\{.*\}", txt, re.S)
            lab = json.loads(m.group(0))
            return {"task_id": tid, "repo": meta["source_repository"].split("github.com/")[1], "language": meta["language"],
                    "domain": meta["domain"], "ablation": meta["science_knowledge_ablation"], "title": meta["title"],
                    "words": len(instr.split()), "labels": lab, "usage": r.get("usage")}
        except Exception as e:
            err = repr(e)[:200]; time.sleep(5 * (attempt + 1))
    return {"task_id": tid, "error": err}

ids = sorted(d[1:] for d in os.listdir(RAW) if re.fullmatch(r"t\d{3}", d))
done = set()
if os.path.exists(OUT):
    done = {json.loads(l)["task_id"] for l in open(OUT) if '"error"' not in l}
todo = [i for i in ids if i not in done]
print(f"{len(ids)} tasks, {len(todo)} to do", flush=True)
with open(OUT, "a") as fh, cf.ThreadPoolExecutor(CONC) as ex:
    for res in ex.map(one, todo):
        fh.write(json.dumps(res) + "\n"); fh.flush()
        print(res["task_id"], "ERR" if "error" in res else "ok", flush=True)
