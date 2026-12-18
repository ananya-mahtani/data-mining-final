# AI usage

I used Claude (Anthropic's Claude Code, model Claude Opus 5.5) as a coding and writing assistant throughout this project. Commits where it wrote code are marked `Co-Authored-By: Claude` in the git history.

## What I used it for

- **Data collection code:** writing the scripts that match songs to Deezer and Last.fm, check release years on MusicBrainz and download previews (`scripts/`), including rate limiting and resuming.
- **Modeling code:** writing the code for spectrograms, CNN14 feature extraction, the two models, the hidden-layer version and the metadata comparison (`src/`).
- **Figures:** writing the plotting code in `src/make_figures.py` and `src/make_target_figure.py`.
- **Reproducibility:** writing `reproduce.sh`, `data/README.md` and the "Reproducing the results" section of the README, and testing that the script reproduces my results.
- **Feedback on my writing:** suggesting an outline for the results section, checking the numbers in my draft against the results files, and pointing out errors and typos.

## What I did myself

- Chose the question, the data sources, the 2015 to 2022 filter, the targets (listeners and plays) and what to compare.
- Spot-checked the data, for example finding that Deezer's release dates were often wrong.
- Decided to change the metadata model's final layer to a fully connected hidden layer, and decided which results to report.
- Wrote the Problem statement and Dataset sections of the README. Claude suggested edits to my Algorithms section and drafted parts of the Results section from my notes, which I then revised.

## How I checked its work

I reviewed the code and the results, checked the numbers in the README against the files in `results/`, and ran `reproduce.sh` to confirm it gives the same results.
