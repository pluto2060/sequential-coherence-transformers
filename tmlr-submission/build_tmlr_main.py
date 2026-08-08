"""End-to-end build script: paper.md -> main.tex (TMLR-format, anonymized,
double-numbering fixed).

Full pipeline (run from this directory):
  1. pandoc converts ../docs/paper.md to LaTeX, shifting heading levels by
     -1 so markdown's `#`/`##`/`###` become LaTeX's (nothing)/section/subsection.
  2. Section/subsection titles that already contain a manual number
     (e.g. "## 3. Method" in the source markdown) have that numeric prefix
     stripped, since LaTeX's own \\section/\\subsection auto-numbers on top
     of it -- without this step the compiled PDF shows doubled numbers
     ("3 3. Method"), a bug caught and fixed after an initial submission
     draft rendered incorrectly.
  3. The Appendix A/B/C headers get \\appendix + letter-based renumbering
     instead of literal "Appendix X." text (redundant with LaTeX's own
     appendix lettering).
  4. Abstract section is split out into TMLR's \\begin{abstract}...\\end{abstract}
     environment; everything else becomes the document body.
  5. Assembled into the official tmlr.sty shell, author block omitted
     (double-blind requirement -- non-anonymous submissions are rejected
     without review).
  6. Non-ASCII math symbols (approx, minus, sigma, times, arrow, neq,
     plusminus) substituted with proper LaTeX commands, and any run of
     Unicode superscript digits/minus (e.g. "10⁻²⁹", "10⁻²², a new exponent
     added in a later revision) generically converted to \\(^{...}\\) via
     regex -- plain pdfLaTeX with only inputenc cannot render them directly,
     and a hardcoded per-string substitution list silently misses any new
     exponent string added later (caught only by this build's own non-ASCII
     sanity check in v6; fixed at the class level, not by adding one more
     hardcoded case).
  7. Pandoc's \\tightlist macro (used by compact markdown lists) is
     undefined outside pandoc's own template; a standard definition is
     added to the preamble.

Run: `python3 build_tmlr_main.py` from this directory, then
`pdflatex -interaction=nonstopmode main.tex` (run twice, for
cross-references) to produce main.pdf.
"""
import re
import subprocess
from pathlib import Path

SRC_PAPER = "../docs/paper.md"


def strip_heading_number_prefix(match):
    cmd, title = match.group(1), match.group(2)
    title = re.sub(r'^\d+(\.\d+)*\.?\s+', '', title)
    return f'\\{cmd}{{{title}}}'


def main():
    # Step 1: pandoc conversion
    subprocess.run(
        ["pandoc", SRC_PAPER, "-o", "paper_raw.tex",
         "--from", "markdown", "--to", "latex", "--wrap=preserve",
         "--shift-heading-level-by=-1"],
        check=True,
    )
    text = Path("paper_raw.tex").read_text()

    # Step 2: strip manual numeric prefixes from section/subsection titles
    text = re.sub(r'\\(section|subsection)\{([^}]*)\}', strip_heading_number_prefix, text)

    # Step 3: fix appendix headers to use LaTeX's own lettered numbering
    text = text.replace(
        r'\section{Appendix A. Corpus Construction Iteration History}',
        r'\appendix\section{Corpus Construction Iteration History}')
    text = text.replace(
        r'\section{Appendix B. Revision Log (v1 → v2 content; v2 → v3 formatting)}',
        r'\section{Revision Log (v1 to v2 content; v2 to v3 formatting)}')
    text = text.replace(
        r'\section{Appendix C. Reproducibility Notes}',
        r'\section{Reproducibility Notes}')

    # Step 4: split abstract from body
    m = re.search(
        r'\\hypertarget\{abstract\}\{%\n\\section\{Abstract\}\\label\{abstract\}\}\n\n(.*?)\n\n\\hypertarget\{introduction\}',
        text, re.DOTALL)
    abstract = m.group(1)
    body = text[m.end() - len('\\hypertarget{introduction}'):]

    # Step 6 substitutions (applied to both abstract and body)
    # General fix (v6): earlier versions only substituted specific hardcoded
    # superscript runs ("⁻²⁹", "⁻⁹"), which silently missed any new exponent
    # string added later (e.g. "10⁻²²", "10⁻⁴¹" from the v6 held-out-perplexity
    # section) -- caught only by this build's own non-ASCII sanity check, not
    # by design. Fixed at the class level: any run of Unicode superscript
    # digits/minus is now substituted generically via regex, not enumerated
    # case by case, so a future new exponent needs no build-script edit.
    SUPERSCRIPT_MAP = {
        "⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4", "⁵": "5",
        "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9", "⁻": "-",
    }
    SUPERSCRIPT_RUN_RE = re.compile("[" + "".join(SUPERSCRIPT_MAP.keys()) + "]+")

    def _superscript_to_latex(match):
        run = match.group(0)
        ascii_run = "".join(SUPERSCRIPT_MAP[c] for c in run)
        return f"$^{{{ascii_run}}}$"

    replacements = [
        ("≈", r"$\approx$"), ("−", "-"), ("×", r"$\times$"),
        ("σ", r"$\sigma$"), ("→", r"$\rightarrow$"), ("≠", r"$\neq$"),
        ("±", r"$\pm$"),
    ]
    for old, new in replacements:
        abstract = abstract.replace(old, new)
        body = body.replace(old, new)
    # Superscript runs substituted last, via regex, after the single-char
    # replacements above (order doesn't matter here since no overlap, but
    # kept last for readability: "all literal symbols, then all exponents").
    abstract = SUPERSCRIPT_RUN_RE.sub(_superscript_to_latex, abstract)
    body = SUPERSCRIPT_RUN_RE.sub(_superscript_to_latex, body)

    TITLE = r"Sequential Coherence, Not Temporal Direction: A Controlled Replication and Extension of Order-Sensitivity Effects in From-Scratch Transformers"

    doc = f"""\\documentclass[10pt]{{article}} % For LaTeX2e
\\usepackage[utf8]{{inputenc}}
\\usepackage{{tmlr}}
% ANONYMOUS SUBMISSION: do not add [accepted] or [preprint] here until
% acceptance / preprint posting -- TMLR requires double-blind initial review.

\\usepackage{{hyperref}}
\\usepackage{{url}}
\\usepackage{{amsmath}}
\\usepackage{{amssymb}}
\\usepackage{{booktabs}}
\\usepackage{{longtable}}

% Step 7: pandoc's compact-list macro, undefined outside pandoc's own template
\\providecommand{{\\tightlist}}{{%
  \\setlength{{\\itemsep}}{{0pt}}\\setlength{{\\parskip}}{{0pt}}}}

\\title{{{TITLE}}}

% Authors intentionally omitted for double-blind review, per TMLR policy
% ("Authors must not appear in the submitted version... Non-anonymous
% submissions will be rejected without review.") Restore via \\author{{...}}
% only when using the [accepted] or [preprint] tmlr package option.

\\begin{{document}}

\\maketitle

\\begin{{abstract}}
{abstract}
\\end{{abstract}}

{body}

\\end{{document}}
"""

    Path("main.tex").write_text(doc)
    Path("paper_raw.tex").unlink()
    print("wrote main.tex,", len(doc), "chars")

    # Sanity check: no leftover non-ASCII, no doubled section numbers
    non_ascii = sorted(set(c for c in doc if ord(c) > 127))
    if non_ascii:
        print("WARNING: non-ASCII characters remain:", non_ascii)
    dupes = re.findall(r'\\(?:sub)?section\{(\d+(?:\.\d+)?)\s+\1\b', doc)
    if dupes:
        print("WARNING: possible doubled section numbers:", dupes)


if __name__ == "__main__":
    main()
