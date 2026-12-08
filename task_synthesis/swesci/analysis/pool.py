"""Candidate scientific repo pool via GitHub topic search (excludes SWE-bench Science repos + lineage)."""
import json, subprocess, sys, csv, time
OUT = sys.argv[1]; TASKS = sys.argv[2]
TOPICS = ["computational-chemistry","quantum-chemistry","chemistry","cheminformatics","materials-science","molecular-dynamics",
 "physics","computational-physics","plasma-physics","astronomy","astrophysics","astropy","bioinformatics","genomics","proteomics",
 "single-cell","neuroscience","neuroimaging","medical-imaging","geophysics","geoscience","climate","meteorology","oceanography",
 "hydrology","remote-sensing","gis","seismology","spectroscopy","crystallography","finite-element","cfd","computational-fluid-dynamics",
 "numerical-methods","scientific-computing","ode","pde","signal-processing","electrochemistry","battery","energy-systems","power-systems",
 "structural-engineering","optics","microscopy","mass-spectrometry","nmr","population-genetics","phylogenetics","epidemiology",
 "ecology","particle-physics","nuclear-physics","quantum-computing","solar-physics","space-physics","robotics-kinematics","acoustics",
 "statistics","bayesian-inference","thermodynamics","fluid-dynamics","electromagnetics","dft","density-functional-theory","machine-learning-potentials"]
excl = {r['repository_url'].rstrip('/').split('github.com/')[1].lower() for r in csv.DictReader(open(TASKS))}
excl |= {"materialsproject/pymatgen-core","materialsproject/pymatgen","poliastro/poliastro","pleiades-astro/hapsira","marrink-lab/polyply"}
seen = {}
for t in TOPICS:
    q = f"topic:{t} language:Python stars:>=100 archived:false fork:false"
    for attempt in range(3):
        r = subprocess.run(["gh","api","-X","GET","search/repositories","-f",f"q={q}","-f","sort=stars","-f","per_page=100",
                            "--jq",".items[] | [.full_name,.stargazers_count,(.license.spdx_id // \"\"),.pushed_at,.open_issues_count] | @tsv"],
                           capture_output=True, text=True)
        if r.returncode == 0: break
        time.sleep(30)
    for line in r.stdout.splitlines():
        name, stars, lic, pushed, oi = line.split("\t")
        if name.lower() in excl: continue
        seen.setdefault(name, dict(repo=name, stars=int(stars), license=lic, pushed=pushed, open_issues=int(oi), topics=set()))["topics"].add(t)
    time.sleep(2.2)
rows = sorted(seen.values(), key=lambda x: -x["stars"])
with open(OUT, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["repo","stars","license","pushed","open_issues","topics"]); w.writeheader()
    for x in rows: x["topics"] = "|".join(sorted(x["topics"])); w.writerow(x)
print(len(rows))
