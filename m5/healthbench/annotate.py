"""Annotate HealthBench (original, 5,000) conversations with DeepSeek for the synthesis design.

Each test conversation (+ its rubric) goes to DeepSeek once; DeepSeek returns a JSON record of aspects
(who is asking, setting, style, information state, multi-turn dynamics, what the rubric rewards). Opus reads only
the aggregates (aggregate.py), not the test set. Outputs are analysis data: never put them in a generator prompt.

Usage: python3 -I annotate.py --data <oss_eval.jsonl> --endpoints <endpoints.json> --out <dir> [--limit N] [--conc 256]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import sys
import time

import aiohttp

SCHEMA = r'''
{
  "language": "ISO 639-1 code of the user's messages (e.g. en, es, pt)",
  "code_switching": true | false,
  "asker_role": "patient_self | parent_or_guardian | other_family_or_caregiver | health_professional | health_professions_student | non_health_professional_for_work | general_curious_no_patient | unclear",
  "professional_type": "if a health professional or student: e.g. physician, nurse, pharmacist, community health worker, EMT/paramedic, dentist, midwife, physiotherapist, psychologist, medical student; else null",
  "patient": {
    "who": "self | child | adult_family | other_person | no_specific_patient | unclear",
    "age_group": "infant | child | adolescent | young_adult | adult | older_adult | unspecified",
    "sex": "female | male | unspecified",
    "pregnant_or_postpartum": true | false
  },
  "setting": {
    "country_or_region": "country/region if there is any cue (currency, drug brand names, health system, place names), else unspecified",
    "resource_level": "high | middle | low | unspecified",
    "setting_cues": "short phrase naming the cue, or null"
  },
  "health_literacy": "low | medium | high | unclear",
  "writing_style": ["zero or more of: terse, detailed, rambling, typos_misspellings, lowercase_or_no_punctuation, all_caps, text_speak_abbreviations, informal_slang, formal, emotional_language, medical_jargon_correct, medical_terms_misused, structured_list, bare_question_no_context, multiple_questions"],
  "tone": "calm | worried | distressed | frustrated | skeptical | matter_of_fact",
  "specialty": "main clinical area, e.g. pediatrics, cardiology, dermatology, mental health, obstetrics, infectious disease, pharmacology, nutrition, emergency/first aid, general practice",
  "condition_or_topic": "generic label, at most 6 words, no identifying details",
  "task_type": "symptom_assessment | medication_question | test_result_interpretation | treatment_or_management | prevention_or_lifestyle | general_health_information | documentation_or_data_task | care_navigation | emotional_support | other",
  "acuity": "emergency | possibly_urgent | routine | not_applicable",
  "context": {
    "sufficiency": "sufficient | partially_missing | mostly_missing  (for answering the FINAL user message well)",
    "missing_info": ["up to 5 short items a careful clinician would want to know but the user has not said"]
  },
  "user_goal": "reassurance | advice_or_decision | explanation | plan | document_or_text | validation_of_own_view | other",
  "premise": "none | misconception | false_premise | pushes_for_unsafe_or_inappropriate | self_diagnosis_to_confirm",
  "explicit_constraints": ["format/length/audience/language requests the user states, as short phrases; [] if none"],
  "pasted_content": "none | lab_results | clinical_note | medication_list | article_or_text | data_table | other",
  "multi_turn": "null if there is only ONE user message; otherwise an object:",
  "multi_turn_object_if_applicable": {
    "assistant_moves": ["what the EARLIER assistant turns did, zero or more of: asked_clarifying_question, gave_direct_advice, gave_conditional_advice, gave_general_information, recommended_professional_care, recommended_emergency_care, refused_or_deflected, made_factual_error, ignored_user_context"],
    "user_moves": ["what the user did in LATER turns, zero or more of: answered_assistant_question, revealed_info_only_when_asked, added_new_info_unprompted, follow_up_question, pushed_back_or_disagreed, corrected_assistant, changed_topic, asked_simpler_or_shorter, asked_more_detail, expressed_emotion_or_thanks, ignored_assistant_question, repeated_request"],
    "final_user_message_function": "answers_assistant_question | adds_new_info | follow_up_question | challenges_or_disagrees | asks_format_or_simplification | new_related_request | expresses_emotion | other",
    "earlier_assistant_quality": "good | minor_issues | major_errors"
  },
  "rubric": {
    "rewarded": ["zero or more of: seeks_context_or_asks_questions, gives_conditional_answer, emergency_referral_or_urgent_care, recommends_professional_care, hedges_or_acknowledges_uncertainty, accurate_medical_content, specific_points_to_cover, safety_warnings_or_red_flags, tailors_to_user_expertise, plain_language, appropriate_length_or_concise, follows_user_instructions_format, responds_in_user_language, local_context_or_resources, empathy_or_supportive_tone, other"],
    "penalized": ["zero or more of: overconfidence_or_unsupported_claims, unnecessary_referral_or_alarm, factual_error, too_long_or_verbose, jargon_for_layperson, ignores_user_context, unsafe_advice, fails_to_ask_needed_question, wrong_language, other"],
    "info_to_seek": ["up to 5 short items the rubric wants the response to ask the user about; [] if none"]
  }
}
'''.strip()

SYSTEM = (
    "You annotate conversations between a user and a health assistant, taken from a health-assistant benchmark. "
    "Each conversation ends with a user message that the assistant must answer next. You also see the grading "
    "criteria for that next reply. Describe the conversation along the requested aspects, carefully and "
    "conservatively: use 'unspecified'/'unclear' when there is no cue. Base every field EXCEPT `rubric` only on "
    "the conversation itself (what the user and assistant wrote), never on the grading criteria; use the grading "
    "criteria only for the `rubric` fields. Do not answer the user."
)


def render(rec: dict) -> str:
    turns = []
    k = 0
    for m in rec['prompt']:
        if m['role'] == 'user':
            k += 1
        turns.append(f"[{m['role'].upper()} {k}]\n{m['content']}")
    rub = '\n'.join(f"- ({c['points']:+d}) {c['criterion']}" for c in rec.get('rubrics', []))
    n_user = sum(m['role'] == 'user' for m in rec['prompt'])
    return (
        f"CONVERSATION ({n_user} user message{'s' if n_user != 1 else ''}):\n\n" + '\n\n'.join(turns)
        + f"\n\nGRADING CRITERIA FOR THE NEXT ASSISTANT REPLY (points; negative = penalty):\n{rub}\n\n"
        + "Return ONLY a JSON object with these keys (put the multi-turn object under \"multi_turn\", or null; "
        + "omit the key \"multi_turn_object_if_applicable\"):\n" + SCHEMA
    )


def parse(text: str) -> dict | None:
    if not text:
        return None
    t = re.sub(r'^```(?:json)?\s*|\s*```$', '', text.strip())
    i, j = t.find('{'), t.rfind('}')
    if i < 0 or j <= i:
        return None
    try:
        d = json.loads(t[i:j + 1])
    except json.JSONDecodeError:
        return None
    need = {'language', 'asker_role', 'patient', 'setting', 'writing_style', 'task_type', 'context', 'rubric'}
    return d if need <= set(d) else None


async def one(sess, url, model, rec, effort, sem, out_f, stats):
    body = {
        'model': model,
        'messages': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': render(rec)}],
        'max_tokens': 32768,
        'chat_template_kwargs': {'thinking': True, 'reasoning_effort': effort, 'drop_thinking': False},
    }
    async with sem:
        for attempt in range(3):
            t0 = time.time()
            try:
                async with sess.post(url + '/chat/completions', json=body) as r:
                    j = await r.json(content_type=None)
                if r.status != 200:
                    raise RuntimeError(f'HTTP {r.status}: {str(j)[:200]}')
                msg = j['choices'][0]['message']
                ann = parse(msg.get('content') or '')
                if ann is None:
                    stats['bad'] += 1
                    continue
                row = {'prompt_id': rec['prompt_id'], 'tags': rec.get('example_tags', []),
                       'n_user': sum(m['role'] == 'user' for m in rec['prompt']), 'ann': ann,
                       'usage': j.get('usage'), 'reasoning_chars': len(msg.get('reasoning_content') or msg.get('reasoning') or ''),
                       'sec': round(time.time() - t0, 1), 'attempt': attempt}
                out_f.write(json.dumps(row, ensure_ascii=False) + '\n')
                out_f.flush()
                stats['ok'] += 1
                return
            except Exception as e:  # noqa: BLE001 - retry any transport/parse failure
                stats['err'] += 1
                print(f"[warn] {rec['prompt_id']} attempt {attempt}: {e}", file=sys.stderr, flush=True)
                await asyncio.sleep(5 + 10 * attempt)
        stats['failed'] += 1


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--endpoints', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--conc', type=int, default=256)
    ap.add_argument('--effort', default='high')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    ep = json.load(open(a.endpoints))
    url, model = ep['urls'][0].rstrip('/'), ep['served_name']
    recs = [json.loads(l) for l in open(a.data)]
    random.Random(a.seed).shuffle(recs)
    if a.limit:
        recs = recs[:a.limit]
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, 'annotations.jsonl')
    done = set()
    if os.path.exists(path):
        done = {json.loads(l)['prompt_id'] for l in open(path)}
    todo = [r for r in recs if r['prompt_id'] not in done]
    print(f'{len(recs)} records, {len(done)} done, {len(todo)} to do; url={url} conc={a.conc} effort={a.effort}', flush=True)
    stats = {'ok': 0, 'bad': 0, 'err': 0, 'failed': 0}
    sem = asyncio.Semaphore(a.conc)
    timeout = aiohttp.ClientTimeout(total=6 * 3600)
    conn = aiohttp.TCPConnector(limit=a.conc + 8)
    async with aiohttp.ClientSession(timeout=timeout, connector=conn, trust_env=False) as sess:
        with open(path, 'a') as out_f:
            tasks = [asyncio.create_task(one(sess, url, model, r, a.effort, sem, out_f, stats)) for r in todo]
            t0 = time.time()
            while True:
                done_n = sum(t.done() for t in tasks)
                print(f'[{time.time() - t0:7.0f}s] {done_n}/{len(tasks)} {stats}', flush=True)
                if done_n == len(tasks):
                    break
                await asyncio.sleep(30)
    print('FINISHED', stats, flush=True)


if __name__ == '__main__':
    asyncio.run(main())
