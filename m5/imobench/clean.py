"""Clean a NuminaMath problem statement into a bare problem, as IMO-Bench presents its items: drop numbering, source
tags and competition codes (which would cue recall), point values, author credits, AoPS markup and trailing
solution/translation sections. The mathematics is never edited.
"""
import re

LEAD = [
    r'^\s*#+\s*(problem|task|exercise|question|zadatak|aufgabe)?\s*[\w.\-/]*\s*[:.)]?\s*\n',   # markdown header line
    r'^\s*(problem|task|exercise|question|example|aufgabe|zadatak|задача)\s*[\w.\-/]*\s*[:.)]\s*',
    r'^\s*(the\s+)?\d+(st|nd|rd|th)\s+problem\s*[:.]\s*',
    r'^\s*\(?\d+(\.\d+)*[.)]\s+(?=\S)',          # 10.  / 6.3.  / 3)
    r'^\s*[IVX]+[/.]\d+[.)]?\s+',                  # I/1.
    r'^\s*№\s*\d+\.?\s*',
    r'^\s*[ABCGN]\d{1,2}\s*\([A-Z]{3}\s*\d*\)\s*',  # B4 (BRA 1)  (IMO longlist/shortlist codes)
    r'^\s*\([A-Z]{3}\s*\d*\)\s*',
    r'^\s*[ABCGN]\d{1,2}[.)]\s+',                  # A3.  / G2)
]
TAGS = [
    r'\(\s*\d+\s*(points?|pts?|marks?|балл\w*)\s*\)', r'\[\s*\d+\s*(points?|pts?|marks?)\s*\]',
    r'\[i\]\s*proposed by[^\[]*\[/i\]', r'^\s*proposed by .*$', r'\(\s*proposed by [^)]*\)',
    r'\((IMO|ISL|IMOSL|USAMO|USAJMO|APMO|EGMO|RMM|BMO|JBMO|TST|USA TST|China|Iran|Russia|All-Russian)[^)]{0,40}\d{4}[^)]{0,20}\)',
    r'\[(IMO|ISL|USAMO|APMO|EGMO|RMM)[^\]]{0,40}\]',
    r'\[/?(i|b|u|color[^\]]*|size[^\]]*|quote[^\]]*|center|list|\*|url[^\]]*)\]',
]
TAIL = r'\n\s*(#+\s*)?(solutions?|translation|answer|hint|remark|note)\b\s*[:.]?\s*(\n|$).*'


def clean(p: str) -> str:
    s = p.replace('\r\n', '\n')
    s = re.sub(TAIL, '', s, flags=re.I | re.S)
    for _ in range(3):
        for pat in LEAD:
            s = re.sub(pat, '', s, count=1, flags=re.I)
    for pat in TAGS:
        s = re.sub(pat, '', s, flags=re.I | re.M)
    s = re.sub(r'\[hide[^\]]*\].*?\[/hide\]', '', s, flags=re.I | re.S)
    s = re.sub(r'[ \t]+\n', '\n', s)
    s = re.sub(r'\n{3,}', '\n\n', s)
    return s.strip()


if __name__ == '__main__':
    import json
    import random
    import sys
    rows = [json.loads(l) for l in open(sys.argv[1])]
    random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 0).shuffle(rows)
    n = 0
    for r in rows:
        c = clean(r['problem'])
        if c != r['problem'].strip():
            n += 1
            if n <= 25:
                print('=' * 80, r['source']); print(r['problem'][:300]); print('  ->'); print(c[:300])
    print('changed', n, 'of', len(rows))
