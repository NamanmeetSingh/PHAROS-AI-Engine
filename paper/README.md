# PHAROS research paper

`PHAROS_paper.pdf` is the built paper (5 pages); `main.tex`, `refs.bib` and `etal.bib` are its source. `evaluate.py` and `results.txt` are its numbers.

## Target: IEEE CSR 2027, regular research paper

IEEE International Conference on Cyber Security and Resilience, Valletta, Malta, 27-29 July 2027 ([site](https://www.ieee-csr.org/), checked 27 December 2026).

| Item | Rule |
|---|---|
| Paper deadline | 9 March 2027 (notification 6 April, camera-ready and author registration 4 May) |
| Length | 6 pages including references and appendices; up to 2 more at EUR 100 each |
| Format | IEEE two-column, US letter, 10 pt, PDF |
| Review | single-blind, so author names and repository links stay in |
| Presentation | in person only; a paper that is not presented is left out of IEEE Xplore |
| Fee | each paper needs one full-rate author registration: EUR 900 (IEEE member) or 1100 (non-member) before 29 June 2027 |
| AI-generated content | IEEE policy asks for it to be disclosed in the acknowledgments |

## Build

Overleaf: upload `main.tex`, `refs.bib` and `etal.bib` (New Project, Upload Project takes them as a zip), compiler pdfLaTeX, main file `main.tex`.
`etal.bib` only tells the IEEE bibliography style to write "et al." for papers with more than six authors.
Locally: `tectonic main.tex`.

## Reproduce the numbers

    python paper/evaluate.py      # from the repository root; writes paper/results.txt

Needs numpy, scipy, scikit-learn and joblib (the versions pinned in `pharos-engine/requirements-server.txt`); about 15 minutes on an 8-core laptop the first time. It regenerates the detection
tables, the ablations, the call-timeline figure and the noisy-transcript test. The recogniser, latency, voice-detector and
"did not help" numbers come from GPU runs recorded in `pharos-engine/ENGINE.md`; their scripts are in `pharos-engine/`.

Its cross-validation predictions are the same as those of `pharos-engine/train/train_intent.py`. With thresholds tuned on all dialogues it gives the
figures in `ENGINE.md` and the capstone report (104/110 scam calls alerted, 45/50 before compliance, 23/136 benign warned). The paper reports
thresholds chosen on four folds and scored on the fifth, which warns on one more benign call.

## Before submitting

* All authors, including the mentor, approve the text and the author order; add institutional e-mail addresses if wanted.
* Add the AI-content disclosure IEEE requires.
* Have a native speaker read some of the Hindi and Punjabi dialogues, or keep the paper's statement that none has.
* Read the role-played calls' transcripts in `Recordings/transcripts/`, which are public: the card digits and CVV spoken in `r18` must be made up.
* Submit the PDF only after Overleaf's pdfLaTeX build still shows 6 pages or fewer (the committed PDF was built with Tectonic).
