#!/bin/sh
set -eu
cd "$(dirname "$0")"
export SOURCE_DATE_EPOCH=1797379200 TZ=UTC
mkdir -p .build
for pass in 1 2; do
  pdflatex -no-shell-escape -halt-on-error -interaction=nonstopmode \
    -output-directory=.build main.tex > ".build/pass$pass.txt" || {
      tail -30 ".build/pass$pass.txt" >&2
      exit 1
    }
done
cp .build/main.pdf main.pdf
