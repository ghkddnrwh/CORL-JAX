"""Render the theory excerpt directly from current_paper.tex with standard LaTeX."""
import argparse
from pathlib import Path
import shutil
import subprocess

PAPER = Path(__file__).resolve().parents[1]
PREAMBLE = r"""\documentclass[10pt,twocolumn]{article}
\usepackage[letterpaper,textwidth=6.75in,textheight=9.0in,columnsep=.25in]{geometry}
\usepackage{newtxtext,microtype,graphicx,amsmath,amssymb,amsthm,booktabs}
\usepackage[authoryear,round]{natbib}
\usepackage[colorlinks=true,linkcolor=blue!50!black,citecolor=blue!50!black,urlcolor=blue!50!black]{hyperref}
\usepackage{xcolor}
\newtheorem{theorem}{Theorem}[section]
\hypersetup{pdftitle={FEQ | Expectile Regression Residuals and Learning Instability}}
\setlength{\parindent}{0pt}
\setlength{\parskip}{4pt}
\raggedbottom
\begin{document}
\setcounter{section}{3}
\setcounter{equation}{2}
\noindent\textsc{Flow Expectile Q}\quad\textit{Theory excerpt}\par
\smallskip
For reference, the two population regressions use the IQL value loss and target below.
\begin{align}
\mathcal L_V(\psi)&=\mathbb E\big[\ell_\tau(Q(S,A)-V_\psi(S))\big],\label{eq:iql_value_loss}\\
y_{\mathrm{IQL}}&=r+\gamma b V_\psi(S').\label{eq:iql_target}
\end{align}
Here $\ell_\tau(u)=|\tau-\mathbb I\{u<0\}|u^2$. The analysis uses $b=1$ and the sampling law $\mu$ defined below.
"""

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    out = parser.parse_args().output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    text = (PAPER/"current_paper.tex").read_text()
    start = text.index(r"\section{Expectile Regression Residuals and Learning Instability}")
    end = text.index(r"\section{Flow Expectile Q}", start)
    proof = text.index(r"\section{Proof of Theorem~\ref{thm:sharp_expectile}}")
    begin = text.rindex(r"\appendix", 0, proof)
    tex = PREAMBLE + text[start:end] + text[begin:] + r"""
\bibliographystyle{plainnat}
\bibliography{residual_refs}
\end{document}
"""
    stem = "FEQ_residual_theory"
    build = out/"build"
    build.mkdir(exist_ok=True)
    (build/f"{stem}.tex").write_text(tex)
    shutil.copyfile(PAPER/"residual_refs.bib", build/"residual_refs.bib")
    if (out/"decision_gap.pdf").is_file():
        shutil.copyfile(out/"decision_gap.pdf", build/"decision_gap.pdf")
    else:
        (build/"decision_gap.pdf").unlink(missing_ok=True)
    pdflatex = ["pdflatex", "-halt-on-error", "-interaction=nonstopmode", f"{stem}.tex"]
    with (build/"latex_run.log").open("w") as f:
        for cmd in [pdflatex, ["bibtex", stem], pdflatex, pdflatex]:
            subprocess.run(cmd, check=True, cwd=build, stdout=f, stderr=subprocess.STDOUT)
    shutil.copyfile(build/f"{stem}.pdf", out/f"{stem}.pdf")
    for line in (build/f"{stem}.log").read_text(errors="replace").splitlines():
        if any(s in line for s in ("Warning:", "Overfull", "Output written")):
            print(line)


if __name__ == "__main__":
    main()
