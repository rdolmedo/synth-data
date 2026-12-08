"""Draft the finer option lists and the topic inventory with Opus 5.5 (claude -p, cached; opus.py).

Opus sees aspect definitions and fitted top-level values/shares (aggregates), never benchmark conversations.
Outputs under $VOCAB_WORK (default /data/aai/healthbench-synth/vocab):
  lists/backgrounds.json, lists/circumstances.json, lists/countries.json, lists/styles.json, lists/behaviours.json
  topics/skeleton.json (specialty -> subareas), topics/topics.jsonl (one concern per line)

  python3 -I vocab_draft.py lists      # small lists (~30 calls)
  python3 -I vocab_draft.py skeleton   # subareas per specialty
  python3 -I vocab_draft.py topics     # concerns per subarea (interleaved across specialties)
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import random
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault('VOCAB_WORK', '/data/aai/healthbench-synth/vocab')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import opus  # noqa: E402

W = Path(os.environ['VOCAB_WORK'])
FIT = json.load(open(W / 'fitted.json'))['shares']
SRC = Path('/data/aai/healthbench-synth/sources/vocab')
PAR = int(os.environ.get('OPUS_PAR', '12'))
TOTAL_TOPICS = int(os.environ.get('TOTAL_TOPICS', '25000'))

SYSTEM = (
    "You help design a large synthetic dataset of realistic conversations between people and an AI health assistant. "
    "The people range from patients and worried parents to nurses and physicians, all over the world. You draft option "
    "lists that a scenario writer samples from. Aim for breadth, realism and specificity; avoid stereotypes and "
    "caricature; never use personal names. Reply with JSON only, in one ```json block."
)


def share_lines(key, top=20):
    return '\n'.join(f'- {k}: {v:.1%}' for k, v in list(FIT[key].items())[:top])


def ask(user, tag, effort='high'):
    return opus.ask_json(SYSTEM, user, tag, effort)


def dump(obj, rel):
    p = W / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=1))
    print(f'wrote {p} ({len(obj)} entries)', flush=True)


# ---------------------------------------------------------------- small lists
ROLES = {
    'patient_self': (160, 'an adult asking about their own health'),
    'parent_or_guardian': (100, "a parent or guardian asking about a child's health (infant to teenager)"),
    'other_family_or_caregiver': (100, 'someone asking about a partner, parent, grandparent, sibling, friend, or a person they care for'),
    'general_curious_no_patient': (80, 'someone asking a general health question with no specific patient (curiosity, a claim they saw, planning ahead)'),
    'health_professional': (160, 'a health worker asking for clinical help or a work product (physicians of many specialties and seniorities, nurses, pharmacists, midwives, paramedics, community health workers, therapists, dentists, and others, in many settings and countries)'),
    'unclear': (60, 'a user whose identity is not clear from the conversation (could be anyone; the message gives little away)'),
    'non_health_professional_for_work': (40, 'a non-health professional asking for work (teacher, coach, HR, journalist, social worker, employer, school staff)'),
    'health_professions_student': (40, 'a student of medicine, nursing, pharmacy or another health profession asking about a real clinical situation or placement'),
}


def bg_prompt(role, n, desc, existing=None):
    p = (f"Draft {n} distinct BACKGROUNDS for {desc}. A background is a compact description (at most 25 words) of who "
         "this person is and their life context: age band, occupation or role, household, constraints (money, time, "
         "transport, insurance, language), health knowledge, and sometimes a country or region. Vary age, gender, "
         "occupation, income, culture, education and setting widely; include ordinary, unglamorous lives. "
         "Do not mention the health problem itself.\n")
    if role == 'health_professional':
        p += ("For health workers, the background names the profession, specialty or unit, seniority, the care setting "
              "(e.g. rural clinic, urban ED, community pharmacy, home visits, ICU, telehealth) and sometimes the country "
              "or health system. Physicians are about 60% of health workers asking; cover many other professions too.\n")
    if existing:
        p += ("\nThese already exist; add NEW ones that fill gaps (groups, settings, situations not yet covered):\n"
              + '\n'.join(f'- {x}' for x in existing[:400]) + '\n')
    return p + '\nReturn a JSON list of strings.'


def lists():
    jobs = []
    for role, (n, desc) in ROLES.items():
        jobs.append(('bg', role, n, desc))
    results = {}

    def run(job):
        kind, role, n, desc = job
        first = ask(bg_prompt(role, n, desc), f'bg-{role}-1')
        second = ask(bg_prompt(role, max(20, n // 3), desc, existing=first), f'bg-{role}-2')
        return role, list(dict.fromkeys([x for x in first + second if isinstance(x, str)]))

    def circ():
        p = ("Draft CIRCUMSTANCES: the situation a person is in when they message a health assistant, i.e. 'why now and "
             "from where' (at most 20 words each). Return a JSON object with keys:\n"
             "- 'general': 180 everyday circumstances (e.g. lying awake at 2am, between shifts, waiting weeks for an appointment, "
             "after reading something online, before a trip, after a pharmacy visit, a relative pushing them to ask);\n"
             "- 'urgent': 70 circumstances around possibly urgent or emergency situations (where they are, who is with them, "
             "transport, time of day, phone battery, distance to care);\n"
             "- 'low_resource': 70 circumstances in low-resource or remote settings (distance to clinic, cost, stock-outs, "
             "community health workers, informal pharmacies, seasonal access);\n"
             "- 'professional': 80 work circumstances for health workers (mid-shift, handover, covering a colleague, "
             "end of clinic backlog, preparing a referral, a patient waiting, after a difficult case).\n"
             "Vary across countries, ages and settings.")
        return ask(p, 'circumstances')

    def countries():
        p = ("Draft COUNTRY/SETTING profiles for health questions whose good answer depends on where the person is. "
             "Return a JSON list of 110 objects: {\"country_or_region\": ..., \"resource_level\": \"high|middle|low\", "
             "\"setting\": \"urban|rural|remote|mixed\", \"notes\": \"at most 40 words: how care works there: costs and "
             "insurance, who people see first, medicine availability and local brand or generic names, endemic diseases, "
             "climate or seasonal issues, emergency number or transport realities\"}. Cover every world region; about half "
             "low- and middle-income settings; several entries for large countries with different settings (e.g. rural vs "
             "city). Be factually careful; prefer general statements over risky specifics.")
        return ask(p, 'countries')

    def styles():
        tags = list(FIT['writing_style'].items())
        p = ("For each WRITING STYLE tag below (with its share among real users' health messages), give 10 concrete, "
             "varied realizations of how a message in that style looks (at most 25 words each, describe the pattern, do "
             "not write a full message). Return a JSON object {tag: [10 strings]}.\n"
             + '\n'.join(f'- {k} ({v:.0%})' for k, v in tags))
        return ask(p, 'styles')

    def behaviours():
        moves = ['follow_up_question', 'added_new_info_unprompted', 'answered_assistant_question', 'repeated_request',
                 'asked_more_detail', 'expressed_emotion_or_thanks', 'pushed_back_or_disagreed', 'ignored_assistant_question',
                 'revealed_info_only_when_asked', 'changed_topic', 'asked_simpler_or_shorter', 'corrected_assistant']
        p = ("Real users in multi-turn health chats do these things in their later messages (shares among multi-turn "
             "conversations): " + ', '.join(f"{k} ({FIT['user_moves'].get(k, 0):.0%})" for k in moves) + ". "
             "For each, give 15 concrete, varied ways a real person does it (at most 25 words each), across patients, "
             "caregivers and health workers. Return a JSON object {move: [15 strings]}.")
        return ask(p, 'behaviours')

    with cf.ThreadPoolExecutor(PAR) as ex:
        futs = {ex.submit(run, j): j for j in jobs}
        fc, fco, fs, fb = ex.submit(circ), ex.submit(countries), ex.submit(styles), ex.submit(behaviours)
        for f in cf.as_completed(futs):
            role, items = f.result()
            results[role] = items
            print(f'backgrounds {role}: {len(items)}', flush=True)
        dump(results, 'lists/backgrounds.json')
        dump(fc.result(), 'lists/circumstances.json')
        dump(fco.result(), 'lists/countries.json')
        dump(fs.result(), 'lists/styles.json')
        dump(fb.result(), 'lists/behaviours.json')


# ---------------------------------------------------------------- topics
def mplus_titles():
    t = ET.parse(next((SRC / 'mplus').glob('mplus_topics_*.xml'))).getroot()
    out = []
    for x in t.findall('health-topic'):
        if x.get('language') == 'English':
            out.append(f"{x.get('title')} [{'; '.join(g.text for g in x.findall('group'))}]")
    return out


def icd_categories():
    f = next((SRC / 'icd10cm').rglob('icd10cm_order_*.txt'))
    out = []
    for line in open(f, encoding='latin-1'):
        code = line[6:13].strip()
        if len(code) == 3:
            out.append(f'{code} {line[77:].strip()}')
    return out


def specialties():
    sh = FIT['specialty']
    return {k: v for k, v in sh.items() if k != 'other'}


def n_subareas(share):
    return max(15, round(share * 400))


def skeleton():
    mp, icd = mplus_titles(), icd_categories()
    tasks = share_lines('task_type')
    jobs = []
    for spec, share in specialties().items():
        jobs.append((spec, share))

    def run(job):
        spec, share = job
        n = n_subareas(share)
        p = (f"Specialty area: **{spec}** (about {share:.1%} of real users' health questions).\n\n"
             f"Split this area into {n} SUBAREAS that together cover everything people ask a health assistant about in "
             "it: common and uncommon conditions, symptoms, medications and their practicalities, tests and results, "
             "prevention and screening, procedures and recovery, life stages, practical care navigation, and clinical "
             "work products (notes, letters, patient messages, summaries) for health workers. Each subarea gets a name "
             "and a one-line scope. Keep subareas distinct and of comparable breadth.\n\n"
             f"Task types users ask for, with shares:\n{tasks}\n\n"
             "Use these reference vocabularies to make sure nothing relevant to this area is missing (use only the "
             "entries that belong to this area):\n\nMedlinePlus health topics [groups]:\n" + '\n'.join(mp) +
             "\n\nICD-10-CM categories:\n" + '\n'.join(icd) +
             '\n\nReturn a JSON list of {"subarea": ..., "scope": ...}.')
        return spec, ask(p, f'skel-{spec[:30]}')

    out = {}
    with cf.ThreadPoolExecutor(PAR) as ex:
        for f in cf.as_completed([ex.submit(run, j) for j in jobs]):
            spec, subs = f.result()
            out[spec] = subs
            print(f'skeleton {spec}: {len(subs)} subareas', flush=True)
    dump(out, 'topics/skeleton.json')


def topics():
    skel = json.load(open(W / 'topics/skeleton.json'))
    sh = specialties()
    askers = share_lines('asker_role', 8)
    tasks = share_lines('task_type')
    jobs = []
    for spec, subs in skel.items():
        quota = max(400, round(sh.get(spec, 0.005) * TOTAL_TOPICS))
        per = max(20, round(quota / max(len(subs), 1)))
        for i, s in enumerate(subs):
            jobs.append((i, spec, s['subarea'], s.get('scope', ''), per))
    # interleave across specialties so a partial inventory is balanced
    random.Random(0).shuffle(jobs)
    jobs.sort(key=lambda j: j[0])
    out_f = W / 'topics/topics.jsonl'
    done = set()
    if out_f.exists():
        done = {(json.loads(l)['specialty'], json.loads(l)['subarea']) for l in open(out_f)}

    def run(job):
        _, spec, sub, scope, per = job
        p = (f"Specialty area: {spec}. Subarea: **{sub}** — {scope}\n\n"
             f"Write {per} distinct, specific CONCERNS that real people bring to a health assistant in this subarea. A "
             "concern is a short description (at most 20 words) of the specific situation and what the person wants, "
             "not a full message. Mix: what is wrong / should I worry, what to do, medication practicalities, tests and "
             "results, prevention, living with it, where/when to get care, and for health workers clinical questions and "
             "work products (draft a note, rewrite for a patient, summarize, check a plan). Include uncommon but real "
             "situations, not only textbook-typical ones. Each concern also lists which askers fit it and the task type.\n\n"
             f"Askers (shares):\n{askers}\n\nTask types (shares):\n{tasks}\n\n"
             'Return a JSON list of {"concern": ..., "askers": [asker roles], "task_type": one task type}.')
        return job, ask(p, f'topic-{spec[:20]}-{sub[:40]}')

    todo = [j for j in jobs if (j[1], j[2]) not in done]
    print(f'{len(jobs)} subareas, {len(done)} done, {len(todo)} to do', flush=True)
    with cf.ThreadPoolExecutor(PAR) as ex, open(out_f, 'a') as f:
        for fut in cf.as_completed([ex.submit(run, j) for j in todo]):
            try:
                job, items = fut.result()
            except Exception as e:  # noqa: BLE001
                print('FAILED', e, flush=True)
                if isinstance(e, opus.QuotaError):
                    raise
                continue
            _, spec, sub, _, _ = job
            for it in items if isinstance(items, list) else []:
                if isinstance(it, dict) and it.get('concern'):
                    f.write(json.dumps({'specialty': spec, 'subarea': sub, **it}, ensure_ascii=False) + '\n')
            f.flush()


if __name__ == '__main__':
    {'lists': lists, 'skeleton': skeleton, 'topics': topics}[sys.argv[1]]()
