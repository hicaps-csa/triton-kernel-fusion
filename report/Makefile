TEX=final_report.tex
PDF=$(TEX:.tex=.pdf)

.PHONY: all pdf clean submit

all: pdf clean
	@echo "✓ Report built and cleaned: $(PDF)"

pdf:
	latexmk -pdf $(TEX)

clean:
	latexmk -c $(TEX)
	rm -f *.bbl *.blg

submit: all
