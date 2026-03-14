# Final Report Build Guide

This directory contains the LaTeX report source.

## Prerequisites

- `latexmk`
- `pdflatex`
- `bibtex` (used automatically by `latexmk` when bibliography is present)

On Ubuntu/Debian, you can install a common setup with:

```bash
sudo apt update
sudo apt install -y latexmk texlive-latex-extra texlive-pictures texlive-science texlive-fonts-recommended
```




## Build 

```bash
cd report
make
```

Builds `final_report.pdf`

