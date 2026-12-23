PY      := .venv/bin/python
TOYS    := $(filter-out toys/style.py toys/materials.py,$(wildcard toys/*.py))
STAMPS  := $(patsubst toys/%.py,figures/generated/.%.done,$(TOYS))
COVER   := cover/cover-9-schematic-stack.pdf

all: book
book: figures $(COVER) figures/claude-logo.pdf
	latexmk -lualatex -interaction=nonstopmode -halt-on-error main.tex
figures: $(STAMPS)
figures/claude-logo.pdf: logo.svg
	rsvg-convert -f pdf -o $@ $<
cover/%.pdf: cover/%.tex cover/cover-style.tex
	cd cover && lualatex -interaction=nonstopmode -halt-on-error $*.tex && rm -f $*.aux $*.log
figures/generated/.%.done: toys/%.py toys/style.py toys/materials.py | .venv
	mkdir -p figures/generated && cd toys && ../$(PY) $*.py && touch ../$@
.venv:
	python3 -m venv .venv && .venv/bin/pip install -r toys/requirements.txt
clean:
	latexmk -C main.tex
	rm -rf figures/generated main.bbl main.run.xml chapters/*.aux appendices/*.aux
.PHONY: all book figures clean
