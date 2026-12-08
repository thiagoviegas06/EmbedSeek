#!/bin/bash
# Build paper/preview/main_preview.pdf with a stand-in for the ACM class (acmart is not installed on HPC).
# Same page size, margins and two columns as ACM sigconf, Times font. The real PDF comes from Overleaf.
set -euo pipefail
cd "$(dirname "$0")"
B=preview/build; rm -rf "$B"; mkdir -p "$B"
cp -r refs.bib figures "$B"/
PRE='\\documentclass[9pt,twocolumn]{extarticle}\\usepackage[letterpaper,textwidth=7in,textheight=9.25in,columnsep=0.33in,top=0.85in]{geometry}\\usepackage{mathptmx,graphicx,amsmath,url,xcolor,caption}\\captionsetup{font=small,labelfont=bf}\\newcommand{\\affiliation}[1]{}\\newcommand{\\institution}[1]{}\\newcommand{\\country}[1]{}\\newcommand{\\settopmatter}[1]{}\\newcommand{\\footnotetextcopyrightpermission}[1]{}'
sed -e "s/\\\\documentclass\[sigconf,nonacm\]{acmart}/$PRE/" \
    -e 's/\\bibliographystyle{ACM-Reference-Format}/\\bibliographystyle{abbrv}/' \
    -e 's/\\author{\(.*\)}/\\author{Thiago Viegas, Deep Paghdal, Prashanth Sreenivasan \\\\ New York University}/' main.tex \
  | awk '/\\author\{/{if(seen++)next}1' > "$B/main.tex"
# acmart puts the abstract before \maketitle; article needs it after
python3 - "$B/main.tex" <<'PY'
import sys, re
p = sys.argv[1]; t = open(p).read()
m = re.search(r"\\begin\{abstract\}.*?\\end\{abstract\}\n", t, re.S)
t = t.replace(m.group(0), "").replace("\\maketitle", "\\maketitle\n" + m.group(0), 1)
open(p, "w").write(t)
PY
cd "$B"
for step in 1 2 3; do pdflatex -interaction=nonstopmode main >/dev/null 2>&1 || true; [ $step = 1 ] && bibtex main >/dev/null 2>&1 || true; done
grep -E "^!" main.log && exit 1
cp main.pdf ../main_preview.pdf
echo "wrote paper/preview/main_preview.pdf ($(grep -o 'Output written.*' main.log))"
