# AI usage

I used Claude (Anthropic), mainly through Claude Code, throughout this project. It wrote most of the code. I chose the question and directed the analysis.

## What Claude did

- **Data collection:** wrote the scripts that match songs to Deezer and Last.fm, flag non-songs, check release years on MusicBrainz and download previews (`scripts/`).
- **Modeling:** wrote the code for the spectrograms, the CNN14 features, the train/validation/test split, the models and the evaluation (`src/`). It suggested using CNN14 as the pretrained model.
- **Figures and tables:** wrote the plotting code and made the top 10 tables.
- **Explanations and planning:** explained methods and results, estimated run times and discussed options with me.
- **Presentation:** drafted notes for my slides.
- **README feedback:** suggested an outline and draft text for the Results section from my notes, suggested edits to my Algorithms section, checked my numbers against the results files, and pointed out errors and typos. I revised the text myself.
- **Reproducibility:** wrote `reproduce.sh`, `data/README.md` and the "Reproducing the results" section of the README. It also ran `reproduce.sh` on my laptop with the data already collected, and the scores matched the saved ones.
- **This file:** drafted this summary from the project's chat and commit history.

## What I decided

- The research question, and limiting the data to songs released from 2015 to 2022 (the streaming era).
- Starting from a pretrained audio model and replacing its last layer to predict a continuous value, instead of training a CNN from scratch.
- Comparing a model that uses only spectrograms with one that also uses metadata.
- Predicting plays as well as listeners.
- Switching to relative error and adding a hidden layer to the metadata model, both after feedback on my presentation and from my professor.
- Which results and figures to report.
