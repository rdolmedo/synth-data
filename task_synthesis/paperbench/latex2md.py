"""arXiv LaTeX source -> paper.md in the style of PaperBench's papers.

PaperBench's paper.md files are PDF conversions with LaTeX-flavoured markdown: \\title{...}, \\author{...},
\\begin{abstract}, numbered \\section*{3. Method} headers, $...$ math, LaTeX tabulars, figure placeholders with a
"Figure N:" caption, resolved citations and a reference list. We build the same shape from the source:

  flatten (latexpand, comments stripped) -> expand the authors' macros -> number sections, figures, tables, equations
  and theorem-like blocks, resolve \\ref/\\eqref/\\cref -> resolve citations from the .bbl (author-year or numeric)
  -> figure placeholders -> drop layout commands -> header + body + references.

Usage: python -m task_synthesis.paperbench.latex2md <source_dir> <out.md>
"""
import re
import subprocess
import sys
from pathlib import Path

LATEXPAND = '/home/user/texlive/2024/bin/x86_64-linux/latexpand'
MACRO_DEF = re.compile(r'\\(?:re)?newcommand\*?|\\providecommand\*?|\\DeclareRobustCommand\*?|\\def(?=\\)|'
                       r'\\DeclareMathOperator\*?')


# ----------------------------------------------------------------------------------------------- brace utilities
def read_group(s, i, open_='{', close='}'):
    """s[i] must be open_. Return (content, index after the closing brace)."""
    depth, j = 0, i
    while j < len(s):
        c = s[j]
        if c == '\\':
            j += 2
            continue
        if c == open_:
            depth += 1
        elif c == close:
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
        j += 1
    raise ValueError('unbalanced')


def skip_ws(s, i):
    while i < len(s) and s[i] in ' \t\n':
        i += 1
    return i


def find_cmd_arg(s, name):
    m = re.search(r'\\' + name + r'\s*(\[[^\]]*\])?\s*\{', s)
    if not m:
        return None
    try:
        return read_group(s, m.end() - 1)[0]
    except ValueError:
        return None


def replace_cmd(s, name, fn, nargs=1, optional=False):
    """Replace \\name[opt]{a1}..{an} by fn(opt, args). Unparseable occurrences are left alone."""
    out, i = [], 0
    pat = re.compile(r'\\' + name + r'(?![a-zA-Z@])\*?')
    while True:
        m = pat.search(s, i)
        if not m:
            out.append(s[i:])
            return ''.join(out)
        out.append(s[i:m.start()])
        j, opt, args = m.end(), None, []
        try:
            j2 = skip_ws(s, j)
            if optional and j2 < len(s) and s[j2] == '[':
                opt, j = read_group(s, j2, '[', ']')
            for _ in range(nargs):
                j = skip_ws(s, j)
                if j >= len(s) or s[j] != '{':
                    raise ValueError
                a, j = read_group(s, j)
                args.append(a)
        except ValueError:
            out.append(m.group(0))
            i = m.end()
            continue
        out.append(fn(opt, args))
        i = j


# ----------------------------------------------------------------------------------------------- source handling
NOT_MAIN = re.compile(r'region|response|rebuttal|template|example|backup|sample|workshop|cover|reply|(^|[/_-])old', re.I)


def find_main(src: Path):
    """The paper's root .tex. arXiv names the .bbl after the root file, so a candidate whose stem matches a .bbl wins;
    then names that are not the paper (AUCTeX _region_, author responses, venue templates, backups, workshop copies)
    lose; then the larger flattened document. (Raw length alone picked _region_.tex for FlashAttention-2.)"""
    cands = []
    for p in src.rglob('*.tex'):
        try:
            t = p.read_text(errors='replace')
        except OSError:
            continue
        if '\\documentclass' in t and '\\begin{document}' in t:
            cands.append(p)
    if not cands:
        return None
    if len(cands) == 1:
        return cands[0]
    bbl = {p.stem for p in src.rglob('*.bbl')}

    def score(p):
        rel = str(p.relative_to(src))
        return ((p.stem in bbl) * 4 + (not NOT_MAIN.search(rel)) * 2 + (p.parent == src),
                len(flatten(p)), -len(rel))
    return max(cands, key=score)


def flatten(main: Path):
    try:
        r = subprocess.run([LATEXPAND, '--empty-comments', main.name], cwd=main.parent, capture_output=True,
                           timeout=60, text=True, errors='replace')
        if r.returncode == 0 and '\\begin{document}' in r.stdout:
            return re.sub(r'(?<!\\)%[^\n]*', '', r.stdout)
    except subprocess.TimeoutExpired:
        pass
    return re.sub(r'(?<!\\)%.*', '', main.read_text(errors='replace'))


def collect_macros(tex):
    macros = {}
    for m in MACRO_DEF.finditer(tex):
        kind, j = m.group(0), m.end()
        try:
            j = skip_ws(tex, j)
            if kind.startswith('\\def'):
                nm = re.match(r'\\([a-zA-Z@]+)', tex[j:])
                j += nm.end()
                if tex[j] != '{':      # delimited parameters (\def\x#1.{...}): too clever, skip
                    continue
                body, _ = read_group(tex, j)
                macros[nm.group(1)] = (0, None, body)
                continue
            if tex[j] == '{':
                name, j = read_group(tex, j)
            else:
                nm = re.match(r'\\[a-zA-Z@]+', tex[j:])
                name, j = nm.group(0), j + nm.end()
            name = name.strip().lstrip('\\')
            if not re.fullmatch(r'[a-zA-Z@]+', name):
                continue
            if kind.startswith('\\DeclareMathOperator'):
                j = skip_ws(tex, j)
                body, _ = read_group(tex, j)
                macros[name] = (0, None, r'\operatorname{' + body + '}')
                continue
            j = skip_ws(tex, j)
            n, default = 0, None
            if tex[j] == '[':
                n_s, j = read_group(tex, j, '[', ']')
                n = int(n_s.strip() or 0)
                j = skip_ws(tex, j)
                if tex[j] == '[':
                    default, j = read_group(tex, j, '[', ']')
            j = skip_ws(tex, j)
            body, _ = read_group(tex, j)
            if name not in macros or not kind.startswith('\\providecommand'):
                macros[name] = (n, default, body)
        except (ValueError, IndexError, AttributeError):
            continue
    return macros


def expand_macros(body, macros, rounds=6):
    # Never expand macros that redefine core commands we rely on later.
    protected = {'section', 'subsection', 'subsubsection', 'paragraph', 'cite', 'citep', 'citet', 'ref', 'eqref',
                 'label', 'caption', 'begin', 'end', 'item', 'emph', 'textbf', 'textit', 'url', 'href'}
    names = sorted((n for n in macros if n not in protected), key=len, reverse=True)
    if not names:
        return body
    pat = re.compile(r'\\(' + '|'.join(map(re.escape, names)) + r')(?![a-zA-Z@])')
    for _ in range(rounds):
        out, i, changed = [], 0, False
        while True:
            m = pat.search(body, i)
            if not m:
                out.append(body[i:])
                break
            n, default, repl = macros[m.group(1)]
            out.append(body[i:m.start()])
            j, args = m.end(), []
            try:
                if default is not None:
                    j2 = skip_ws(body, j)
                    if j2 < len(body) and body[j2] == '[':
                        a, j = read_group(body, j2, '[', ']')
                        args.append(a)
                    else:
                        args.append(default)
                while len(args) < n:
                    j = skip_ws(body, j)
                    if j < len(body) and body[j] == '{':
                        a, j = read_group(body, j)
                    elif j < len(body) and body[j] == '\\':
                        t = re.match(r'\\[a-zA-Z@]+|\\.', body[j:])
                        a, j = t.group(0), j + t.end()
                    else:
                        a, j = body[j], j + 1
                    args.append(a)
            except (ValueError, IndexError, AttributeError):
                out.append(m.group(0))
                i = m.end()
                continue
            r = repl
            for k, a in enumerate(args, 1):
                r = r.replace('#' + str(k), a)
            # Keep a space between an expanded control word and a following letter.
            if re.search(r'\\[a-zA-Z]+$', r) and j < len(body) and body[j].isalpha():
                r += ' '
            out.append(r)
            i, changed = j, True
        body = ''.join(out)
        if not changed:
            break
    return body


# ----------------------------------------------------------------------------------------------- bibliography
def clean_inline(s):
    s = re.sub(r'\\(?:newblock|bibinfo\{[^}]*\}|bibfield\{[^}]*\}|BibitemOpen|BibitemShut\{[^}]*\}|natexlab|'
               r'protect|penalty\d*|relax)', ' ', s)
    s = replace_cmd(s, 'urlprefix', lambda o, a: '', 0)
    for c in ('emph', 'textit', 'textbf', 'textsc', 'textrm', 'texttt', 'textsf', 'mbox', 'url', 'path', 'em',
              'bf', 'it', 'sc', 'showarticletitle', 'showeprint', 'doi'):
        s = replace_cmd(s, c, lambda o, a: a[0])
    s = replace_cmd(s, 'href', lambda o, a: a[1], 2)
    s = s.replace('~', ' ').replace('\\&', '&').replace("\\'", '').replace('\\"', '')
    s = re.sub(r'\\[a-zA-Z]+\s*', '', s)
    s = re.sub(r'[{}]', '', s)
    return re.sub(r'\s+', ' ', s).strip()


def parse_bbl(src: Path, flat: str):
    bbl = '\n'.join(p.read_text(errors='replace') for p in src.rglob('*.bbl'))
    m = re.search(r'\\begin\{thebibliography\}.*?\\end\{thebibliography\}', flat, re.S)
    if m:
        bbl += '\n' + m.group(0)
    items, order = {}, []
    for it in re.finditer(r'\\bibitem\s*(\[(?:[^\[\]]|\[[^\]]*\])*\])?\s*\{([^}]*)\}(.*?)(?=\\bibitem|\\end\{thebibliography\}|$)',
                          bbl, re.S):
        label, key, text = it.group(1), it.group(2).strip(), it.group(3)
        if key in items:
            continue
        short = year = None
        if label:
            lab = clean_inline(label[1:-1])
            mm = re.match(r'(.*?)\s*\((\d{4}[a-z]?)\)', lab)
            if mm:
                short, year = mm.group(1).strip(), mm.group(2)
        order.append(key)
        txt = clean_inline(text)
        if not year:
            my = re.search(r'\b(19|20)\d{2}[a-z]?\b', txt)
            first = re.match(r'\s*([A-Z][^\s,.]+)', txt)
            if my and first:
                n_auth = len(re.findall(r'\band\b|,', txt.split('.')[0]))
                short = first.group(1) + (' et al.' if n_auth >= 2 else '')
                year = my.group(0)
                items_from_text = True
        items[key] = {'short': short, 'year': year, 'text': txt, 'num': len(order)}
    author_year = sum(1 for v in items.values() if v['year']) > 0.5 * max(1, len(items))
    return items, author_year


def cite_fn(items, author_year):
    def one(key, paren):
        it = items.get(key)
        if not it:
            return None
        if author_year and it['year']:
            return f"{it['short']}, {it['year']}" if paren else f"{it['short']} ({it['year']})"
        return str(it['num'])

    def fn(kind, opt, args):
        keys = [k.strip() for k in args[-1].split(',') if k.strip()]
        paren = kind in ('citep', 'cite', 'parencite', 'citealp') if author_year else True
        if kind in ('citeauthor',):
            return '; '.join(filter(None, ((items.get(k) or {}).get('short') for k in keys))) or '[?]'
        if kind in ('citeyear', 'citeyearpar'):
            return ', '.join(filter(None, ((items.get(k) or {}).get('year') for k in keys))) or '[?]'
        parts = [one(k, paren) for k in keys]
        parts = [p for p in parts if p] or ['?']
        if author_year and paren:
            return '(' + '; '.join(parts) + ')' if kind != 'citealp' else '; '.join(parts)
        if author_year:
            return ', '.join(parts)
        return '[' + ', '.join(parts) + ']'
    return fn


# ----------------------------------------------------------------------------------------------- numbering
EQ_ENVS = ('equation', 'align', 'gather', 'multline', 'eqnarray', 'flalign', 'alignat')
FIG_ENVS = ('figure', 'figure*', 'wrapfigure', 'SCfigure')
TAB_ENVS = ('table', 'table*', 'wraptable')
ALG_ENVS = ('algorithm', 'algorithm*')
THM_RE = re.compile(r'\\newtheorem\*?\{(\w+)\}(?:\[(\w+)\])?\{([^}]*)\}(?:\[(\w+)\])?')


def number_labels(body, tex):
    """Walk the body once; give every \\label the number of its enclosing counter."""
    thm_names, thm_shared = {}, {}
    for m in THM_RE.finditer(tex):
        env, shared, title = m.group(1), m.group(2), m.group(3)
        thm_names[env] = title
        thm_shared[env] = shared or env
    labels, kinds = {}, {}
    sec = [0, 0, 0]
    appendix = False
    counters = {'figure': 0, 'table': 0, 'equation': 0, 'algorithm': 0}
    thm_counts = {}
    env_stack = []
    tok = re.compile(r'\\(section|subsection|subsubsection)\*?\s*(?:\[[^\]]*\])?\s*\{|\\appendix\b|'
                     r'\\begin\{([^}]+)\}|\\end\{([^}]+)\}|\\label\{([^}]+)\}|\\\\|\\(?:nonumber|notag)\b')
    eq_line_numbered = True
    for m in tok.finditer(body):
        g = m.group(0)
        if m.group(1):
            if '*' in g:
                continue
            lvl = ('section', 'subsection', 'subsubsection').index(m.group(1))
            sec[lvl] += 1
            for k in range(lvl + 1, 3):
                sec[k] = 0
            env_stack.append(('__sec__', lvl))
            env_stack.pop()
            cur_sec = sec_label(sec, lvl, appendix)
            labels['__cur_sec__'] = cur_sec
            kinds['__cur_sec__'] = 'Section'
        elif g.startswith('\\appendix'):
            appendix, sec = True, [0, 0, 0]
        elif m.group(2):
            env = m.group(2)
            base = env.rstrip('*')
            if env in FIG_ENVS:
                counters['figure'] += 1
                env_stack.append(('figure', str(counters['figure'])))
            elif env in TAB_ENVS:
                counters['table'] += 1
                env_stack.append(('table', str(counters['table'])))
            elif env in ALG_ENVS:
                counters['algorithm'] += 1
                env_stack.append(('algorithm', str(counters['algorithm'])))
            elif base in EQ_ENVS and not env.endswith('*'):
                counters['equation'] += 1
                eq_line_numbered = True
                env_stack.append(('equation', str(counters['equation'])))
            elif base in thm_names and not env.endswith('*'):
                key = thm_shared[base]
                thm_counts[key] = thm_counts.get(key, 0) + 1
                env_stack.append((thm_names[base], str(thm_counts[key])))
            else:
                env_stack.append((None, None))
        elif m.group(3):
            if env_stack:
                env_stack.pop()
        elif g == '\\\\':
            # A new numbered line inside align/eqnarray.
            if env_stack and env_stack[-1][0] == 'equation' and any(
                    e in body[max(0, m.start() - 4000):m.start()].rsplit('\\begin{', 1)[-1][:12]
                    for e in ('align', 'eqnarray', 'gather', 'flalign')):
                if eq_line_numbered:
                    pass
                counters['equation'] += 1
                env_stack[-1] = ('equation', str(counters['equation']))
                eq_line_numbered = True
        elif g.startswith('\\nonumber') or g.startswith('\\notag'):
            eq_line_numbered = False
        elif m.group(4):
            lab = m.group(4).strip()
            kind, num = None, None
            for k, n in reversed(env_stack):
                if k:
                    kind, num = k, n
                    break
            if kind is None:
                kind, num = 'Section', labels.get('__cur_sec__', '?')
            labels[lab], kinds[lab] = num, {'figure': 'Figure', 'table': 'Table', 'equation': 'Equation',
                                           'algorithm': 'Algorithm'}.get(kind, kind)
    return labels, kinds


def sec_label(sec, lvl, appendix):
    parts = [chr(ord('A') + sec[0] - 1) if appendix and sec[0] > 0 else str(sec[0])] + [str(x) for x in sec[1:lvl + 1]]
    return '.'.join(parts)


def resolve_refs(body, labels, kinds):
    def ref(opt, args):
        return ', '.join(labels.get(k.strip(), '??') for k in args[0].split(','))

    def eqref(opt, args):
        return '(' + labels.get(args[0].strip(), '??') + ')'

    def cref(cap):
        def fn(opt, args):
            keys = [k.strip() for k in args[0].split(',')]
            out = []
            for k in keys:
                kind, num = kinds.get(k, ''), labels.get(k, '??')
                out.append(f'{kind} ({num})' if kind == 'Equation' else f'{kind} {num}'.strip())
            s = ', '.join(out)
            return s if cap else s[:1].lower() + s[1:] if s and not s.startswith(('Figure', 'Table', 'Section')) else s
        return fn
    body = replace_cmd(body, 'eqref', eqref)
    for c in ('Cref', 'Autoref'):
        body = replace_cmd(body, c, cref(True))
    for c in ('cref', 'autoref', 'Fref', 'fref', 'Sref'):
        body = replace_cmd(body, c, cref(True))
    for c in ('ref', 'pageref', 'nameref', 'subref'):
        body = replace_cmd(body, c, ref)
    return body


# ----------------------------------------------------------------------------------------------- body cleanup
DROP_CMDS_0 = ['maketitle', 'centering', 'raggedright', 'raggedleft', 'noindent', 'clearpage', 'newpage', 'pagebreak',
               'linebreak', 'small', 'footnotesize', 'scriptsize', 'tiny', 'large', 'Large', 'LARGE', 'normalsize',
               'medskip', 'bigskip', 'smallskip', 'vfill', 'hfill', 'tableofcontents', 'printbibliography',
               'onecolumn', 'twocolumn', 'balance', 'FloatBarrier', 'xspace', 'allowdisplaybreaks', 'sloppy',
               'normalfont', 'appendixpage', 'addappheadtotoc', 'printAffiliationsAndNotice', 'icmlEqualContribution']
DROP_CMDS_1 = ['vspace', 'hspace', 'label', 'bibliographystyle', 'bibliography', 'addbibresource', 'thispagestyle',
               'pagestyle', 'setlength', 'icmlkeywords', 'icmlcorrespondingauthor', 'icmlaffiliation',
               'addtocontents', 'setcounter', 'addtocounter', 'renewcommand', 'graphicspath', 'input', 'include',
               'phantomsection', 'iclrfinalcopy', 'usetikzlibrary', 'pgfplotsset', 'newcolumntype']


def figures(body):
    out, n = [], [0]

    def fig(m):
        n[0] += 1
        content = m.group(2)
        cap = find_cmd_arg(content, 'caption') or ''
        cap = re.sub(r'\s+', ' ', cap).strip()
        while cap.startswith('{') and cap.endswith('}'):
            cap = cap[1:-1].strip()
        cap = cap.lstrip('{')
        return f'\n\n![](assets/figure_{n[0]}.png)\n\nFigure {n[0]}: {cap}\n\n'
    body = re.sub(r'\\begin\{(figure\*?|wrapfigure|SCfigure)\}(.*?)\\end\{\1\}', fig, body, flags=re.S)
    return body


def tables(body):
    n = [0]

    def tab(m):
        n[0] += 1
        content = m.group(2)
        cap = re.sub(r'\s+', ' ', find_cmd_arg(content, 'caption') or '').strip()
        content = replace_cmd(content, 'caption', lambda o, a: '', 1, optional=True)
        tabular = re.findall(r'\\begin\{(tabular\*?|tabularx|longtable|tabulary)\}.*?\\end\{\1\}', content, re.S)
        blocks = re.findall(r'(\\begin\{(?:tabular\*?|tabularx|longtable|tabulary)\}.*?\\end\{(?:tabular\*?|tabularx|longtable|tabulary)\})',
                            content, re.S)
        body_t = '\n'.join(blocks) if blocks else content.strip()
        return f'\n\nTable {n[0]}: {cap}\n\n{body_t}\n\n'
    return re.sub(r'\\begin\{(table\*?|wraptable)\}(.*?)\\end\{\1\}', tab, body, flags=re.S)


def sections(body, labels):
    sec = [0, 0, 0]
    appendix = [False]
    out, i = [], 0
    pat = re.compile(r'\\(section|subsection|subsubsection|paragraph)(\*?)\s*(?:\[[^\]]*\])?\s*\{|\\appendix\b')
    while True:
        m = pat.search(body, i)
        if not m:
            out.append(body[i:])
            break
        out.append(body[i:m.start()])
        if m.group(0).startswith('\\appendix'):
            appendix[0], sec = True, [0, 0, 0]
            i = m.end()
            continue
        try:
            title, j = read_group(body, m.end() - 1)
        except ValueError:
            out.append(m.group(0))
            i = m.end()
            continue
        title = re.sub(r'\s+', ' ', title).strip()
        kind, star = m.group(1), m.group(2)
        if kind == 'paragraph':
            out.append(f'\n\n{title}. ' if not title.endswith('.') else f'\n\n{title} ')
        else:
            lvl = ('section', 'subsection', 'subsubsection').index(kind)
            if star:
                out.append(f'\n\n\\{kind}*{{{title}}}\n\n')
            else:
                sec[lvl] += 1
                for k in range(lvl + 1, 3):
                    sec[k] = 0
                num = sec_label(sec, lvl, appendix[0])
                out.append(f'\n\n\\{kind}*{{{num}. {title}}}\n\n')
        i = j
    return ''.join(out)


def cleanup(body):
    body = re.sub(r'\\begin\{(comment|tikzpicture|pgfpicture)\}.*?\\end\{\1\}', '', body, flags=re.S)
    for c in DROP_CMDS_1:
        body = replace_cmd(body, c, lambda o, a: '', 1, optional=True)
    body = re.sub(r'\\(' + '|'.join(DROP_CMDS_0) + r')(?![a-zA-Z@])\s*', '', body)
    body = replace_cmd(body, 'includegraphics', lambda o, a: '', 1, optional=True)
    body = replace_cmd(body, 'footnote', lambda o, a: f' (Footnote: {a[0].strip()})', 1, optional=True)
    body = replace_cmd(body, 'href', lambda o, a: f'{a[1]} ({a[0]})', 2)
    body = replace_cmd(body, 'url', lambda o, a: a[0])
    body = re.sub(r'\\(begin|end)\{(center|flushleft|flushright|minipage|adjustbox|small|footnotesize|'
                  r'subfigure|resizebox)\}(\{[^}]*\})?(\[[^\]]*\])?', '', body)
    body = body.replace('~', ' ')
    body = re.sub(r'[ \t]+\n', '\n', body)
    body = re.sub(r'\n{3,}', '\n\n', body)
    return body.strip()


def header(flat):
    pre = flat.split('\\begin{document}', 1)
    head = flat if len(pre) == 1 else pre[0] + pre[1][:20000]
    title = find_cmd_arg(head, 'title') or find_cmd_arg(head, 'icmltitle') or ''
    title = re.sub(r'\\\\|\s+', ' ', clean_inline(title)).strip()
    authors = []
    for m in re.finditer(r'\\(?:author|icmlauthor)\s*(?:\[[^\]]*\])?\s*\{', head):
        try:
            a, _ = read_group(head, m.end() - 1)
        except ValueError:
            continue
        a = re.sub(r'\\(thanks|footnote|icmlaffiliation|affiliation|email|AND|And|and)\b(\{[^}]*\})?', ',', a)
        a = re.sub(r'\\\\.*?(?=,|$)', '', a, flags=re.S)
        a = clean_inline(a)
        authors += [x.strip() for x in re.split(r'[,;]|\band\b', a) if 2 < len(x.strip()) < 60]
    return title, ', '.join(dict.fromkeys(authors))


def convert(src: Path):
    main = find_main(src)
    if not main:
        raise ValueError('no main .tex')
    flat = flatten(main)
    if '\\begin{document}' not in flat:
        raise ValueError('no document body')
    pre, body = flat.split('\\begin{document}', 1)
    body = body.split('\\end{document}', 1)[0]
    macros = collect_macros(pre + body)
    head_src = pre + '\\begin{document}' + body[:20000]
    title, authors = header(expand_macros(head_src, macros))
    abstract = ''
    m = re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}', body, re.S)
    if m:
        abstract = m.group(1).strip()
        body = body[:m.start()] + body[m.end():]
    body = re.sub(r'\\begin\{thebibliography\}.*?\\end\{thebibliography\}', '', body, flags=re.S)
    # Body parts before the first section are title-block material (author lists, affiliations).
    first = re.search(r'\\section\*?\s*\{', body)
    if first:
        body = body[first.start():]
    body = re.sub(r'\\(?:re)?newcommand\*?\s*\{?\\[a-zA-Z@]+\}?(\[\d\])?(\[[^\]]*\])?\s*\{', r'\\XXDEF{', body)
    body = replace_cmd(body, 'XXDEF', lambda o, a: '', 1)
    body = expand_macros(body, macros)
    abstract = expand_macros(abstract, macros)
    labels, kinds = number_labels(body, flat)
    body = resolve_refs(body, labels, kinds)
    items, author_year = parse_bbl(src, flat)
    cf = cite_fn(items, author_year)
    for c in ('citep', 'citet', 'citealp', 'citealt', 'citeauthor', 'citeyear', 'citeyearpar', 'parencite',
              'textcite', 'cite'):
        body = replace_cmd(body, c, lambda o, a, c=c: cf(c, o, a), 1, optional=True)
        abstract = replace_cmd(abstract, c, lambda o, a, c=c: cf(c, o, a), 1, optional=True)
    body = figures(body)
    body = tables(body)
    body = sections(body, labels)
    body = cleanup(body)
    abstract = cleanup(abstract)
    refs = ''
    if items:
        lines = []
        for k, v in sorted(items.items(), key=lambda kv: kv[1]['num']):
            lines.append(v['text'] if author_year else f"[{v['num']}] {v['text']}")
        refs = '\n\n\\section*{References}\n\n' + '\n\n'.join(lines)
    md = f'\\title{{\n{title}\n}}\n\n\\author{{\n{authors}\n}}\n\n\\begin{{abstract}}\n{abstract}\n\\end{{abstract}}\n\n{body}{refs}\n'
    stats = {'title': title, 'chars': len(md), 'n_macros': len(macros), 'n_bib': len(items), 'author_year': author_year,
             'unresolved_refs': md.count('??'), 'unresolved_cites': md.count('[?]') + md.count('(?)'),
             'main_tex': str(main.relative_to(src))}
    return md, stats


if __name__ == '__main__':
    md, stats = convert(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(md)
    print(stats)
