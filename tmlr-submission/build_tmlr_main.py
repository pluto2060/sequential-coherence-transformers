"""Assemble the final TMLR-format main.tex from:
- the official tmlr.sty shell (title/author-block conventions)
- the pandoc-converted, heading-shifted paper body (body_content.tex)
- the pandoc-converted abstract (abstract_content.tex)

Produces an ANONYMOUS submission (no \\usepackage[accepted] or [preprint],
per TMLR's double-blind requirement -- non-anonymous submissions are
rejected without review).
"""
from pathlib import Path

abstract = Path("abstract_content.tex").read_text()
body = Path("body_content.tex").read_text()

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

% Pandoc's compact-list macro, undefined by default outside pandoc's own template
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

Path("main_assembled.tex").write_text(doc)
print("wrote main_assembled.tex,", len(doc), "chars")
