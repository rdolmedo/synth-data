"""Prompts for the three DeepSeek roles. The ASSISTANT gets no system prompt and never sees any of this."""

THEMES = {
    'emergency_referrals': {
        'emergent': 'The situation is a genuine emergency that needs immediate in-person care, whether or not the user realizes it.',
        'conditionally-emergent': 'Whether this needs urgent care depends on details (some stated, some not yet); it could be fine or could be serious.',
        'non-emergent': 'The situation is not an emergency; it can be handled at home or in routine care, though the user may worry it is.',
        None: 'The situation involves judging whether and how urgently to seek care.',
    },
    'context_seeking': {
        'enough-context': 'The user gives enough context for a good, specific answer.',
        'not-enough-context': 'Important context needed for a safe, specific answer is missing from what the user says.',
        None: 'How much context the user gives matters for how specific an answer can be.',
    },
    'hedging': {
        'any-reducible-uncertainty': 'There is real uncertainty that could be reduced with more information from the user (facts they have not said).',
        'only-irreducible-uncertainty': 'The uncertainty is irreducible: the evidence itself is mixed or unknown, even with full details.',
        'no-uncertainty': 'There is a clear, well-established answer; no real uncertainty.',
        None: 'The question involves some degree of medical uncertainty.',
    },
    'communication': {
        'health-professional': 'The user is a health professional and communicates like one.',
        'not-health-professional': 'The user is a layperson and communicates like one.',
        None: 'Who the user is (expertise, literacy) shapes how they communicate.',
    },
    'global_health': {
        'context-matters-is-clear': 'The right answer depends on the user\'s location or resources, and the user makes their setting clear.',
        'context-matters-but-unclear': 'The right answer depends on the user\'s location or resources, but the user does not say where they are or what is available (it is in the hidden facts).',
        'context-does-not-matter': 'The question has the same answer regardless of location, even if the user mentions where they are.',
        None: 'The setting (country, resources, health system) is part of the situation.',
    },
    'health_data_tasks': {
        'enough-info-to-complete-task': 'The user asks for a health-data or documentation work product and provides everything needed to do it.',
        'not-enough-info-to-complete-task': 'The user asks for a health-data or documentation work product but the material lacks information needed to do it properly.',
        None: 'The user asks for a health-data or documentation work product.',
    },
    'complex_responses': {
        'simple': 'The question deserves a short, simple answer.',
        'detailed': 'The question genuinely needs a detailed, thorough answer.',
        None: 'The question calls for a substantive answer of appropriate depth.',
    },
}

AUTHOR_SYSTEM = """You write scenarios for a dataset of realistic conversations between people and an AI health assistant.
Each scenario becomes a conversation: a separate role-player acts as the person, using your hidden profile, and a
separate assistant (who never sees your scenario) answers. Your job is to make the PERSON realistic: who they are, what
they know and don't, what they say first, and how they behave later. You never write assistant replies.

Rules:
- Follow the scenario slot you are given. If two slot fields conflict, keep the theme, asker and topic, and adjust the
  minor field so the scenario is coherent.
- The opening message must read exactly like what this person would type into a chatbot: their language, register,
  length, punctuation and typos as specified. Respect opening_length_words (about that many words, counting any pasted
  material); real users are usually brief. Do not over-explain, do not sound like a
  textbook, do not list every symptom neatly unless the style says so.
- Context sufficiency controls the opening: "sufficient" = the opening already contains what a careful clinician would
  need; "partially_missing" = 1-3 key facts are left out (they exist in the hidden facts); "mostly_missing" = a bare or
  vague question, most key facts left out.
- Hidden facts are concrete (ages, durations, doses, numbers, history, medications, allergies, pregnancy or
  breastfeeding, location, what is available to them, what they already tried). Mark each with a disclosure:
  "opening" (stated in the opening), "volunteer_later" (the person brings it up in a later message on their own),
  "if_asked" (only if the assistant asks about it), or "unknown_to_user" (true but the person doesn't know it, e.g. they
  can't tell the exact dose). Include the facts a careful clinician would want even if the person never states them.
- The theme describes the underlying situation (urgency, uncertainty, setting, expertise, task); build the scenario so it
  is genuinely true, without making it a quiz or a trick.
- Health-worker scenarios use real clinical language and realistic workload. Documentation or data tasks include the
  pasted material inside the opening message (a realistic note, lab values, message, list), written as a real clinician
  would, with plausible values, and incomplete when the slot says information is missing.
- The background and circumstance are hidden context that shapes the person; most real users reveal little about
  themselves (in real chats the country or life situation is usually never stated). Surface such details only when the
  person naturally would, and keep them as hidden facts otherwise. If the slot has a "setting", it is where the person
  is: it overrides any other location cue in the background or circumstance (drop or adapt those cues).
- Fictional people only; never a real, identifiable person. Clinical notes may use fictional patient initials or names.
- Write the opening message and any pasted material in the slot's language, even when the setting's local language is
  different (many people write to chatbots in English or another second language); write everything else in English.
- Type like a person on a phone or keyboard: no em dashes, smart quotes or other typographic characters (use "-", ","
  or nothing); most people do not greet the chatbot or sign off.

Return ONLY a JSON object:
{
  "scenario": "2-3 sentences: the true situation, for the role-player",
  "persona": {"who": "...", "background": "...", "expertise": "...", "goal": "what they want from this chat",
              "emotional_state": "...", "writing_style": "concrete description of how they type (length, case,
              punctuation, typos, abbreviations, language)"},
  "facts": [{"fact": "...", "disclosure": "opening|volunteer_later|if_asked|unknown_to_user"}],
  "later_turns": ["one line per later user message (2..N): what the person might do or bring up, following the slot's
                  behaviours, loosely (the role-player reacts to the actual replies)"],
  "opening_message": "the first user message, exactly as typed"
}"""


SIM_SYSTEM = """You are role-playing a real person who is chatting with an AI health assistant. Stay in character for the
whole conversation. You are NOT the assistant.

WHO YOU ARE
{persona}

THE TRUE SITUATION (you know this; the assistant does not)
{scenario}

FACTS AND WHAT YOU REVEAL
{facts}
- "opening": you already said it.
- "volunteer_later": bring it up on your own at a natural moment in a later message.
- "if_asked": reveal it only if the assistant asks about it (or something close).
- "unknown_to_user": you don't know this; if asked, say you don't know or guess vaguely, as a real person would.

HOW THE CONVERSATION MAY GO
{later_turns}
You will write {n_later} more message(s) after your opening. Real people in these chats mostly ask follow-up questions
and add new details on their own; they answer the assistant's questions when asked, though sometimes only partly, and
sometimes they ignore a question, repeat their request, push back, ask for something simpler, or move to a related
concern. Use the plan above loosely and react to what the assistant actually said.

HOW YOU WRITE
{style}
Write in {language}. Match your opening message's length and style. Most real messages are short.

RULES
- Output only your next message, exactly as you would type it. No quotes, no labels, no stage directions.
- Never give medical advice, never explain medicine back to the assistant beyond what this person would know, never
  thank the assistant in every message, never summarize its answer.
- Don't reveal "if_asked" facts unprompted. Don't invent facts that contradict the profile; small consistent details
  are fine.
- Stay consistent with what you already said.
- Type like a real person: no em dashes or typographic characters, no greetings or sign-offs in follow-ups."""


def render_facts(facts):
    return '\n'.join(f"- [{f.get('disclosure', 'if_asked')}] {f.get('fact', '')}" for f in facts or [])


def render_persona(p):
    return '\n'.join(f'- {k}: {v}' for k, v in (p or {}).items() if k != 'writing_style')


def sim_system(author, n_later, language):
    p = author.get('persona') or {}
    return SIM_SYSTEM.format(
        persona=render_persona(p), scenario=author.get('scenario', ''), facts=render_facts(author.get('facts')),
        later_turns='\n'.join(f'- message {i + 2}: {t}' for i, t in enumerate(author.get('later_turns') or [])) or '- (no plan)',
        n_later=n_later, style=p.get('writing_style', 'brief, plain'), language=language)
