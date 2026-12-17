"""Run python3 build.py in this directory to typeset MANUSCRIPT.md as main.pdf.

Reference build uses Pandoc 3.6.2, XeLaTeX (TeX Live 2024), Georgia and Arial.
The PDF includes the full Markdown body and three additional vector illustrations.
"""
import hashlib
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
PREAMBLE = r"""
\RequirePackage{fix-cm}
\documentclass[11pt]{article}
\usepackage[paperwidth=612bp,paperheight=850bp,hmargin=62bp,top=68bp,bottom=66bp,
            headheight=16pt,headsep=17pt,footskip=31pt]{geometry}
\usepackage{fontspec,amsmath,amssymb,booktabs,fancyhdr}
\usepackage[table]{xcolor}
\usepackage{tikz,hyperref}
\setmainfont{Georgia}
\setsansfont{Arial}
\definecolor{ink}{HTML}{162F42}
\definecolor{sea}{HTML}{00756F}
\definecolor{rust}{HTML}{A44925}
\definecolor{quiet}{HTML}{4D6470}
\definecolor{faint}{HTML}{F1F6F6}
\definecolor{rulecolor}{HTML}{BBCED2}
\hypersetup{colorlinks=true,urlcolor=sea,linkcolor=sea,pdftitle={When Numbers Are Words},
            pdfauthor={Project 89},pdfsubject={Geometry of Number program · Working draft}}
\pagestyle{fancy}\fancyhf{}
\newcommand{\smalllabel}{\sffamily\bfseries\fontsize{8.7}{11}\selectfont}
\fancyhead[L]{{\smalllabel\color{sea} PROJECT 89\quad\color{quiet} / \quad GEOMETRY OF NUMBER}}
\fancyhead[R]{{\smalllabel\color{quiet} WORKING DRAFT}}
\fancyfoot[L]{{\sffamily\small\color{quiet} When Numbers Are Words}}
\fancyfoot[R]{{\smalllabel\color{quiet}DECEMBER 2026 \quad / \quad\color{ink}\thepage}}
\renewcommand{\headrule}{{\color{sea}\hrule height 1pt}}
\renewcommand{\footrule}{{\color{rulecolor}\hrule height .5pt}}
\setlength\parindent{0pt}
\setlength\parskip{7pt}
\raggedbottom
\emergencystretch=2em
\finalhyphendemerits=1000000
\newcommand{\heading}[1]{\par\addvspace{14pt}{\bfseries\fontsize{16}{20}\selectfont #1\par}\nobreak}
\newcommand{\subhead}[1]{\par\addvspace{12pt}{\sffamily\bfseries\color{sea}\fontsize{14}{17}\selectfont #1\par}\nobreak}
\newcommand{\tagline}[1]{{\sffamily\bfseries\color{sea}\fontsize{9}{11}\selectfont #1}}
\newcommand{\tabcaption}[1]{{\sffamily\color{quiet}\fontsize{9.8}{12.3}\selectfont #1\par}\nobreak}
\newcommand{\pagefont}[2]{\fontsize{#1}{#2}\selectfont
  \abovedisplayskip=6pt\belowdisplayskip=6pt
  \abovedisplayshortskip=4pt\belowdisplayshortskip=5pt}
\tikzset{every picture/.style={x=1pt,y=1pt,font=\sffamily\small,text=ink},
         shared/.style={sea,line width=1.85pt},
         coprime/.style={rust,dash pattern=on 4pt off 2pt,line width=1.65pt},
         gap/.style={fill=faint,text=quiet,inner sep=1.6pt,font=\sffamily\small\bfseries}}
\begin{document}
\color{ink}
\pagefont{11.4}{16.4}
"""

RING = r"""
\begin{tikzpicture}
\fill[faint] (0,0) rectangle (488,178);
\draw[rulecolor] (238,19)--(238,159);
\foreach \n/\x/\y in {119/74/148,140/164/148,103/208/89,206/164/30,185/74/30,222/30/89}{
  \coordinate (n\n) at (\x,\y);
}
\foreach \a/\b/\d/\kind in {119/140/21/shared,140/103/37/coprime,103/206/103/shared,
                              206/185/21/coprime,185/222/37/shared,222/119/103/coprime}{
  \draw[\kind] (n\a) -- node[midway,gap] {\d} (n\b);
}
\foreach \n in {119,140,103,206,185,222}{
  \node[circle,fill=ink,text=white,minimum size=32pt,font=\sffamily\bfseries\small] at (n\n) {\n};
}
\node[anchor=west,font=\smalllabel,text=sea] at (255,150) {TABLE 1 \quad / \quad MATCHED PAIRS};
\node[anchor=west,font=\bfseries\large] at (255,126) {Two ways to pair six numbers};
\draw[shared] (259,100)--(287,100);
\node[anchor=west] at (294,100) {Shared factor};
\draw[coprime] (259,79)--(287,79);
\node[anchor=west] at (294,79) {Coprime};
\node[anchor=west,text=quiet,align=left] at (255,39)
 {Each line shows the gap between its\\ endpoints. Each pairing uses the same\\ six numbers and the same three gaps.};
\end{tikzpicture}\par
"""

BOUNDARY = r"""
\begin{tikzpicture}
\fill[faint] (0,0) rectangle (488,154);
\foreach \y/\a/\b/\c/\title in {98/179/199/209/Crossing,37/139/159/169/Inside}{
  \node[anchor=west,font=\sffamily\bfseries] at (14,\y) {\title};
  \draw[quiet] (102,\y)--(464,\y);
  \draw[sea,line width=1.6pt] (332,\y)--(435,\y);
  \foreach \x/\val/\col in {126/\a/quiet,332/\b/ink,435/\c/sea}{
    \fill[\col] (\x,\y) circle(4pt);
    \node[text=\col,below=6pt,font=\sffamily\bfseries] at (\x,\y) {\val};
  }
  \node[above,text=quiet] at (229,\y) {20};
  \node[above,text=sea] at (384,\y) {10};
}
\draw[rust,dashed] (342.3,90)--(342.3,123);
\node[anchor=west,text=rust] at (345,72) {Boundary at 200};
\foreach \x/\title in {126/FARTHER,332/ANCHOR,435/NEARER}{
  \node[text=quiet,font=\smalllabel] at (\x,134) {\title};
}
\end{tikzpicture}\par
"""

ORDER = r"""
\begin{tikzpicture}
\fill[faint] (0,0) rectangle (488,103);
\foreach \x in {232,329}{\draw[rulecolor] (\x,80)--(\x,23);}
\draw[sea,line width=1.35pt] (135,80)--(426,23);
\draw[rust,line width=1.35pt] (426,80)--(135,23);
\foreach \y/\num/\first/\last/\fcol/\lcol in {80/123/one/three/sea/rust,23/321/three/one/rust/sea}{
  \node[font=\bfseries\large] at (46,\y) {\num};
  \foreach \x/\word/\col in {135/\first/\fcol,232/hundred/quiet,329/twenty/quiet,426/\last/\lcol}{
    \node[fill=white,draw=rulecolor,text=\col,minimum height=24pt,minimum width=82pt,
          font=\sffamily\bfseries] at (\x,\y) {\word};
  }
}
\end{tikzpicture}\par
"""


def table(block, index):
    """Retain all original cells, aligning counts and signed decimals on the right."""
    rows = [line.strip('|').split('|') for line in block.splitlines()]
    if index == 0:
        # The illustration labels the first ring, including each gap and pairing.
        values = [119, 140, 103, 206, 185, 222]
        for i, (a, b) in enumerate(zip(values, values[1:] + values[:1])):
            row, = [r for r in rows[2:] if int(r[0]) == abs(a - b)]
            pair = row[1 if i % 2 == 0 else 4].strip()
            if pair != f'{a} and {b}' or math.gcd(a, b) != (int(row[2]) if i % 2 == 0 else 1):
                raise ValueError('Recheck the worked example against Table 1')
    alignment = ['rlrrlr', 'lrrrr', 'lrrrr'][index]
    height = ['1.7', '1.25', '1.55'][index]
    result = [r'{\sffamily\fontsize{9.5}{11.6}\selectfont\setlength{\tabcolsep}{4pt}',
              r'\renewcommand{\arraystretch}{' + height + '}',
              r'\arrayrulecolor{sea}\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}'
              + alignment + r'@{}}\toprule']
    for n, row in enumerate(rows):
        if n == 1:
            result.append(r'\midrule')
            continue
        if n > 2:
            result.append(r'\arrayrulecolor{rulecolor}\specialrule{0.25pt}{0pt}{0pt}')
        prefix = r'\bfseries\color{ink} ' if n == 0 else ''
        result.append(' & '.join(prefix + col.strip().replace('%', r'\%') for col in row) + r' \\')
    result.append(r'\arrayrulecolor{sea}\bottomrule\end{tabular*}\par}')
    return '\n'.join(result)


def typeset(source):
    tables = []
    def extract(match):
        tables.append(table(match[0], len(tables)))
        return f'PAPERTABLE{len(tables)}'
    md = re.sub(r'^\|.*(?:\n\|.*)*', extract, source, flags=re.M)
    tex = subprocess.run(['pandoc', '--from=markdown+tex_math_single_backslash',
                          '--to=latex', '--wrap=none'], input=md, check=True,
                         text=True, capture_output=True).stdout
    for i, content in enumerate(tables, 1):
        tex = tex.replace(f'PAPERTABLE{i}', content)
    title, subtitle, credit, body = tex.split('\n\n', 3)
    title = re.fullmatch(r'\\section\{(.+?)\}\\label\{.+\}', title).group(1)
    front = (r'{\bfseries\fontsize{29}{34}\selectfont ' + title + r'\par}' + '\n'
             r'{\color{sea}\fontsize{15.4}{20}\selectfont\raggedright ' + subtitle.replace('numbers with', r'numbers\\with') + r'\par}' + '\n'
             r'{\sffamily\small\color{quiet} ' + credit + r'\par}')
    pages = {'1.': (11.4, 17), '2.1': (11.4, 17), '2.3': (11.4, 17),
             '3.': (10.6, 13.4), '4.': (11.4, 17), '4.2': (11.4, 16), '5.': (10.7, 13.9)}
    def heading(match):
        level, text, label = match.groups()
        key = text.split()[0]
        lead = ''
        if key in pages:
            size, leading = pages[key]
            lead = rf'\newpage\pagefont{{{size}}}{{{leading}}}'
            lead += r'\setlength\parskip{5pt}' if key in {'3.', '5.'} else r'\setlength\parskip{7pt}'
        if key == 'Technical':
            lead += RING
        command = r'\heading' if level == 'subsection' else r'\subhead'
        return lead + rf'\pdfbookmark[{int(level=="subsubsection")}]{{{text}}}{{{label}}}' + command + '{' + text + '}'
    body = re.sub(r'\\(sub(?:sub)?section)\{(.+?)\}\\label\{(.+?)\}', heading, body)
    body = re.sub(r'\\textbf\{((?:PRELIMINARY|PROVEN|ALGEBRAIC|HYPOTHESIS)[^}]+)\}',
                  r'\\tagline{\1}', body)
    body = re.sub(r'^\\textbf\{Table .*', lambda m: r'\tabcaption{' + m[0] + '}', body, flags=re.M)
    for marker, figure in [('We repeated this comparison', BOUNDARY), ('The phrases ', ORDER)]:
        if body.count(marker) != 1:
            raise ValueError('Recheck figure placement near ' + marker)
        body = body.replace(marker, figure + '\n' + marker)
    return PREAMBLE + front + '\n\n' + body + '\n' + r'\end{document}'


def main():
    tex = typeset((HERE / 'MANUSCRIPT.md').read_text(encoding='utf8'))
    env = dict(os.environ, SOURCE_DATE_EPOCH='1797379200', FORCE_SOURCE_DATE='1', TZ='UTC')
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path / 'main.tex').write_text(tex, encoding='utf8')
        for _ in range(2):
            run = subprocess.run(['xelatex', '-no-shell-escape', '-interaction=nonstopmode',
                                  '-halt-on-error', 'main.tex'], cwd=path, env=env,
                                 text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if run.returncode:
                raise RuntimeError(run.stdout[-2600:])
        if 'Missing character' in run.stdout or 'Overfull' in run.stdout:
            raise RuntimeError(run.stdout[-1200:])
        for line in run.stdout.splitlines():
            if any(term in line for term in ('Output written', 'Warning:')):
                print(line)
        data = (path / 'main.pdf').read_bytes()
        (HERE / 'main.pdf').write_bytes(data)
        print(hashlib.sha256(data).hexdigest(), ' main.pdf')


if __name__ == '__main__':
    main()
