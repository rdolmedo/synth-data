"""Top-level slots fitted to the HealthBench (original) annotations, and the scenario sampler.

The top level is sampled as a JOINT: draw one annotated test item's label tuple (labels only, never its text), then
resample each perturbable field from its marginal with probability EPS, so unseen-but-sensible combinations appear.
The finer options (backgrounds, circumstances, countries, behaviours) and the topic come from the Opus-drafted
vocabulary (vocab/), sampled conditional on the top level.

  python3 -I slots.py fit <annotations.jsonl> <out fitted.json>     # canonical labels + shares (for prompts / checks)
"""
from __future__ import annotations

import collections as C
import json
import random
import sys

SPECIALTIES = {
    'general practice': ['general practice', 'family medicine', 'primary care', 'general medicine', 'internal medicine', 'general'],
    'pediatrics': ['pediatric', 'paediatric', 'neonat', 'child', 'adolescent medicine'],
    'emergency and first aid': ['emergency', 'first aid', 'toxicolog', 'poison', 'trauma', 'wound care', 'burn'],
    'infectious disease': ['infectious', 'travel medicine', 'tropical', 'vaccin', 'immunization', 'microbio'],
    'mental health': ['mental', 'psychiatr', 'psycholog', 'addiction', 'substance', 'behavior'],
    'obstetrics and pregnancy': ['obstetric', 'pregnan', 'postpartum', 'lactation', 'breastfeed', 'perinatal', 'maternal'],
    'gynecology and sexual health': ['gynec', 'sexual', 'reproductive', 'contracept', 'fertility', 'menopaus', 'urogyn'],
    'dermatology': ['dermat', 'skin', 'hair', 'cosmetic'],
    'cardiology and vascular': ['cardio', 'heart', 'vascular', 'hypertension'],
    'nutrition and fitness': ['nutrition', 'diet', 'fitness', 'exercise', 'sports nutrition', 'weight', 'obesity', 'lifestyle'],
    'pharmacology and medications': ['pharmac', 'medication', 'drug', 'toxicology/pharm'],
    'neurology': ['neuro', 'headache', 'stroke'],
    'endocrinology and diabetes': ['endocrin', 'diabet', 'metabol', 'thyroid'],
    'gastroenterology and liver': ['gastro', 'hepat', 'liver', 'colorectal', 'digest'],
    'musculoskeletal and rheumatology': ['ortho', 'sports medicine', 'rheumat', 'musculoskeletal', 'physical therapy', 'physiotherapy', 'rehabilit', 'spine', 'pain medicine', 'podiatry'],
    'ophthalmology': ['ophthalm', 'eye', 'optometr', 'vision'],
    'oncology and hematology': ['oncolog', 'cancer', 'hematol', 'haematol'],
    'kidney, urology and men\'s health': ['nephro', 'urolog', 'kidney', 'andrology', "men's health"],
    'dentistry and oral health': ['dent', 'oral', 'orthodont'],
    'respiratory, allergy and immunology': ['pulmon', 'respirat', 'allerg', 'immunol', 'asthma'],
    'ear, nose and throat': ['otolaryng', 'ent', 'audiolog', 'ear', 'speech'],
    'older adults and palliative care': ['geriatr', 'palliat', 'hospice', 'elder'],
    'surgery, anesthesia and critical care': ['surg', 'anesth', 'anaesth', 'critical care', 'intensive care', 'perioperat'],
    'preventive medicine and public health': ['prevent', 'public health', 'screening', 'occupational', 'environmental'],
    'sleep medicine': ['sleep'],
    'genetics': ['genetic'],
}
TASKS = ['treatment_or_management', 'symptom_assessment', 'medication_question', 'general_health_information',
         'documentation_or_data_task', 'prevention_or_lifestyle', 'care_navigation', 'test_result_interpretation',
         'emotional_support', 'other']
STYLES = ['terse', 'lowercase_or_no_punctuation', 'medical_jargon_correct', 'bare_question_no_context', 'multiple_questions',
          'formal', 'detailed', 'informal_slang', 'emotional_language', 'typos_misspellings', 'text_speak_abbreviations',
          'structured_list', 'rambling', 'all_caps', 'medical_terms_misused']
EPS = 0.15
PERTURB = ['asker_role', 'patient_age', 'patient_sex', 'language', 'health_literacy', 'tone', 'specialty', 'task_type',
           'acuity', 'context_sufficiency', 'user_goal', 'premise', 'explicit_constraints', 'pasted_content']


def norm(x):
    return str(x).strip().lower() if x is not None else 'unspecified'


def canon_specialty(s):
    s = norm(s)
    for k, keys in SPECIALTIES.items():
        if any(w in s for w in keys):
            return k
    return 'general practice' if s in ('unspecified', 'null', 'none', '') else 'other'


def canon_task(t):
    t = norm(t)
    if t in TASKS:
        return t
    if 'document' in t:
        return 'documentation_or_data_task'
    return 'other'


def canon_styles(v):
    out = set()
    for x in (v or []):
        x = norm(x)
        if x == 'informal':
            x = 'informal_slang'
        if x == 'medical_terms_correct':
            x = 'medical_jargon_correct'
        if x in STYLES:
            out.add(x)
    return sorted(out)


def tuple_of(r):
    a = r['ann']
    tags = r.get('tags', [])
    g = lambda p, d=None: (lambda v: d if v is None else v)(_get(a, p))
    mt = a.get('multi_turn') if isinstance(a.get('multi_turn'), dict) else {}
    return {
        'theme': next((t.split(':', 1)[1] for t in tags if t.startswith('theme:')), 'unknown'),
        'theme_category': next((t.split(':', 1)[1] for t in tags if t.startswith('physician_agreed_category:')), None),
        'asker_role': norm(g('asker_role')),
        'professional_type': norm(g('professional_type')) if norm(g('asker_role')) in ('health_professional', 'health_professions_student') else None,
        'patient_who': norm(g('patient.who')),
        'patient_age': norm(g('patient.age_group')),
        'patient_sex': norm(g('patient.sex')),
        'pregnant_or_postpartum': bool(g('patient.pregnant_or_postpartum', False) is True),
        'language': norm(g('language')),
        'resource_level': norm(g('setting.resource_level')),
        'country_cue': norm(g('setting.country_or_region')) not in ('unspecified', 'null', 'none', ''),
        'health_literacy': norm(g('health_literacy')),
        'tone': norm(g('tone')),
        'writing_style': canon_styles(g('writing_style')),
        'explicit_constraints': bool(g('explicit_constraints')),
        'pasted_content': norm(g('pasted_content')),
        'specialty': canon_specialty(g('specialty')),
        'task_type': canon_task(g('task_type')),
        'acuity': norm(g('acuity')),
        'context_sufficiency': norm(g('context.sufficiency')),
        'n_missing': len(g('context.missing_info') or []),
        'user_goal': norm(g('user_goal')),
        'premise': norm(g('premise')),
        'n_user': r['n_user'],
        'user_moves': sorted({norm(x) for x in (mt.get('user_moves') or [])}),
        'final_function': norm(mt.get('final_user_message_function')) if mt else None,
    }


def _get(a, path):
    for k in path.split('.'):
        a = a.get(k) if isinstance(a, dict) else None
    return a


RAW = '/data/aai/aa_evals/data/healthbench/raw_20261201/2025-05-07-06-14-12_oss_eval.jsonl'


def lengths():
    """prompt_id -> (words of the first user message, [words of each later user message]); aggregate-level targets."""
    out = {}
    for l in open(RAW):
        r = json.loads(l)
        us = [len(m['content'].split()) for m in r['prompt'] if m['role'] == 'user']
        out[r['prompt_id']] = (us[0], us[1:])
    return out


def fit(ann_path, out_path):
    rows = [json.loads(l) for l in open(ann_path)]
    L = lengths()
    tuples = []
    for r in rows:
        t = tuple_of(r)
        t['len_first'], t['len_later'] = L[r['prompt_id']]
        tuples.append(t)
    shares = {}
    for k in tuples[0]:
        if k in ('len_first', 'len_later'):
            continue
        if k in ('writing_style', 'user_moves'):
            c = C.Counter(x for t in tuples for x in t[k])
        else:
            c = C.Counter(json.dumps(t[k]) if not isinstance(t[k], str) else t[k] for t in tuples)
        shares[k] = {kk: round(v / len(tuples), 4) for kk, v in c.most_common()}
    json.dump({'n': len(tuples), 'eps': EPS, 'shares': shares, 'tuples': tuples}, open(out_path, 'w'), ensure_ascii=False)
    print(f'fitted {len(tuples)} tuples -> {out_path}')
    for k in ('theme', 'asker_role', 'specialty', 'task_type', 'language', 'n_user'):
        print(k, list(shares[k].items())[:12])


class Sampler:
    def __init__(self, fitted_path, seed=0):
        d = json.load(open(fitted_path))
        self.tuples = d['tuples']
        self.rng = random.Random(seed)
        self.marg = {k: [t[k] for t in self.tuples] for k in PERTURB}

    def top(self):
        t = dict(self.rng.choice(self.tuples))
        for k in PERTURB:
            if self.rng.random() < EPS:
                t[k] = self.rng.choice(self.marg[k])
        if t['n_user'] <= 1:
            t['user_moves'], t['final_function'] = [], None
        return t


if __name__ == '__main__':
    if sys.argv[1] == 'fit':
        fit(sys.argv[2], sys.argv[3])
