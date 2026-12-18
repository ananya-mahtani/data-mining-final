## Problem statement

*What is the problem you sought to solve? Why does it interest you?*

I sought to investigate whether the acoustic characteristics of a song could be predictive of its popularity. Commercial success in the music industry has historically been influenced by access to promotional resources and distribution channels, often facilitated by record labels. A song’s success can depend on its marketing, an artist’s existing following, the timing of its release, and numerous other factors beyond the music itself. With the rise of streaming, however, releasing music has become more accessible than ever. While artists face fewer barriers to distribution, the challenge of getting discovered remains.

As the amount of music available to listeners keeps growing, I wonder how much the actual sound of the music influences a song’s traction. Thousands of independent artists pour time into increasing their visibility and online presence (which is likely still very important) but to what extent can popularity be predicted by the music itself? Are there underlying acoustic patterns shared by songs with the widest reach?

## Dataset

*Where did the data come from and what does one observation represent?*

The data was triangulated across multiple sources. The goal was, for every song, to have access to metadata about the song (name, artist, key, genre, tempo, etc), a 30 second clip that could be converted to a short spectrogram, and streaming data. Metadata about the song was collected from a Kaggle data set that was pulled from the Spotify API. The traits of the song provided were its name, the artist, genre, tempo, duration, an explicit flag, key, if it was major or minor, time signature, and a series of Spotify’s own more qualitative metrics like instrumentalness, energy, and danceability.

I then needed to obtain a clip of the song to convert into a spectrogram to train my model on. This was done by matching the basic song identification data from the Spotify Kaggle dataset to another streaming platform called Deezer, which provided 30 seconds clips that were ultimately converted to spectrograms using Python. An example spectrogram is attached below. The Deezer API also provided a date of release, but upon spot checking a few harder cases, I found that it was getting some dates wrong. The date of release was especially important for my dataset as I wanted to filter by songs released from 2015 onwards. I decided to do this because streaming only seemed to be a meaningful measure of popularity for songs that were released firmly within the streaming era. A song that was released in the 90’s could have amassed lots of airtime on the radio or sold lots of CDs, but its popularity would not reflect in its streams today. In order to obtain dates that were as accurate as possible, I cross checked them against a source called MusicBrainz. MusicBrainz had a record for 59% of songs; for the other 41%, the year is Deezer's alone.

<p align="center">
  <img src="figures/one_dance_spectrogram.png" alt="Example spectrogram of Drake's One Dance" width="80%">
</p>
<p align="center"><em>Figure 1: Example Spectrogram, Drake’s “One Dance”</em></p>

Lastly, the streaming data was pulled from a music consumption tracking platform called Last.fm. The Last.fm API provides both the total number of unique listeners for a song, and the total number of plays (which it calls scrobbles), but these are only amongst its own subscribers. Considering Last.fm subscribers are likely using the platform because they’re curious about understanding their music taste better, the data away from the general population towards those with more niche interests. An example of this is shown below as the number of K-Pop songs in the top 10 by plays far exceeds the number in the top 10 by unique listeners.

<p align="center">
  <img src="figures/most_listeners.png" alt="Top 10 songs by listeners" width="49%">
  <img src="figures/most_plays.png" alt="Top 10 songs by plays" width="49%">
</p>
<p align="center"><em>Tables 1 and 2: Top 10 songs by listeners (left), and top 10 songs by plays (right)</em></p>

In terms of filtering, the original Kaggle dataset contained 80,093 unique songs, and a random sample of 15,000 was drawn. After matching to Deezer and Last.fm, 12,868 of the 15,000 (86%) had both a preview and streaming data. Finally, after filtering to songs released from 2015-2022 and to real songs only (excluding children’s music and sleep noises), 6,962 songs by 4,125 artists remained. The train, validation, and test split, was 70%, 15%, and 15% respectively.

## Algorithms

*What methods did you compare, including simple baselines? Explain why you chose them, what you measured, and how you made the comparison fair.*

I used a CNN to ultimately predict both listeners and plays, as I was curious to see whether or not the model would be able to pick up on the differences between the two metrics or have stronger predictive power for one. I selected a pre-trained CNN from the PANNs project (Kong et al., 2020). It was trained on Google's AudioSet and about 2 million YouTube clips, and originally classified the audio into one of 527 sound types, including many genres and instruments. The original model contains around 80 million parameters, and 12 convolutional layers in 6 blocks plus one final fully connected layer. With the final classification layer removed, the result is a 2,048 length vector summary of how the song sounds. I kept CNN14's weights frozen and only trained a new final layer on top of this vector. Since I was predicting a continuous value, for the spectrogram model this new layer is a single output neuron that predicts either log(1 + listeners) or log(1 + plays). The popularity metrics were logged given the large range of values they take on.

Given the additional metadata about each song I had access to from the Spotify dataset, I wanted to see if adding additional features about the music that the spectrograms may not have captured improved its accuracy. To test this, I trained an alternative model that added 140 columns alongside the 2,048 audio features. The additional columns are as follows: 14 numbers (year, duration, explicit and Spotify's 11 audio features), 12 key columns, 114 genre columns. Rather than a single output neuron, these 2,188 inputs pass through a fully connected hidden layer of 64 neurons before the output. With a single neuron, each feature's effect would simply add up, so the model couldn't learn combinations like "high energy only helps in pop." The same hidden layer barely changed the spectrogram-only model, so that model kept its single output neuron.

To keep the comparison fair, songs were split into training, validation and test sets by artist, so the model could never recognize an artist it had already seen. All settings were chosen on the validation songs, and the test songs were scored only once at the end. Both models were compared against a simple baseline that always guesses the median popularity of the training songs.

In training, AdamW was the model's optimizer, and the learning rate was 0.001. To evaluate the model, I used a measure of relative mean absolute error, wherein the absolute differences between the predicted and actual log popularity are summed across all test songs and divided by the sum of the actual values. A relative measure helped to more fairly compare across the listener and plays models, as plays had a larger spread than listeners.

## Results and visuals

*What did you find? Include at least three beautiful figures generated by your code.*

Overall, the 30-second clip of a song was able to predict its popularity better than guessing the median (which is the selected baseline for all results moving forward), but not by much. Incorporating the Spotify metadata more than doubled the improvement.

<p align="center">
  <img src="figures/predicted_vs_actual.png" alt="Predicted vs actual listeners" width="49%">
  <img src="figures/predicted_vs_actual_plays.png" alt="Predicted vs actual plays" width="49%">
</p>
<p align="center"><em>Figure 2: Predicted vs Actual Listeners and Plays</em></p>

In the figure above, we can see that the predictions tend to cluster near the middle. More specifically, predictions bunch between roughly 1,000 and 20,000 listeners, regardless of how popular the song actually was. The model seems to be hedging by predicting the median in order to minimize its error. We can also see, however, that the cloud of predictions has a general sense of direction along the perfect prediction line. The spectrogram model reduced the error by 2.3 percentage points for listeners and 2.7 for plays, roughly a 10% reduction relative to the baseline. This also shows that the improvement upon the baseline is comparable across both metrics, and the model doesn’t seem to have significantly stronger predictive power for one popularity metric.

<p align="center">
  <img src="figures/listeners_vs_plays.png" alt="Relative error of the baseline and both models for listeners and plays" width="80%">
</p>
<p align="center"><em>Figure 3: Relative error of the baseline and both models, for listeners and plays</em></p>

After incorporating the metadata into the model, the improvement off of the baseline grew to 6.0 points for listeners and 6.2 for plays. To check that these improvements weren't just luck in which songs ended up in the test set, I resampled the test songs 10,000 times and computed a 95% interval for each gain. None of the intervals include zero, so all of the improvements are statistically significant. I attempted to limit the metadata included to information about the acoustic information of the song that may not have been captured by the spectrogram, and exclude information that could reveal information beyond sound and content. The improvement suggests that the spectrograms may not have captured all of the relevant sound information, although the spotify metrics like energy and danceability are quite opaque, and may be picking up on qualities beyond sound.

<p align="center">
  <img src="figures/error_by_quintile.png" alt="Relative error by popularity fifth" width="80%">
</p>
<p align="center"><em>Figure 4: Relative error by popularity fifth</em></p>

Additionally, the models help most for the least and most popular songs. I split the test songs into five equal groups by their actual number of listeners. For the middle group, guessing the median is already almost exactly right, so both models actually do worse than the baseline there. The real gains come at the two ends: for the least popular fifth, error fell from 72% (baseline) to 58% (spectrograms) to 42% (with metadata), and for the most popular fifth, from 29% to 24% to 18%. The lowest fifth's errors are so large because those songs have small log values, so the same miss makes up a bigger share of the total.

It’s also worth noting that the model was iterated from having a single linear layer as the final layer, to a fully connected hidden layer. When the metadata was added with only a single output neuron, every feature's effect simply added up, so the model couldn't learn combinations/interactions between features. Replacing it with a hidden layer of 64 neurons lowered the listeners error from 19.3% to 17.9%, and the plays error from 18.1% to 16.8%. The same hidden layer barely changed the spectrogram-only model (21.6% to 21.2%), so I kept that model's simpler output. This suggests the gain comes from combinations involving the metadata, not from the audio on its own.

Ultimately, the results of my model suggest that the sound of a song does carry some signal about its popularity, but on its own it's small. Incorporating genre, release year, and other features of a song into the model helped more than the sound itself, which suggests that much of what drives a song's reach is outside the music.

## Reproducing the results

**Dependencies.** Python 3 and the packages in `requirements.txt`:

```bash
git clone https://github.com/ananya-mahtani/data-mining-final.git
cd data-mining-final
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Data.** The data isn't in this repository. [data/README.md](data/README.md) explains how to get the Kaggle song list, a free Last.fm API key and the pretrained CNN14 weights, and what each step of the pipeline produces.

**One command.** Once those are in place, this runs the whole analysis, from matching songs to training every model and making the figures:

```bash
bash reproduce.sh
```

Collecting the data takes several hours because of API rate limits. Extracting the CNN14 features takes about 50 minutes on a laptop, and each model then trains in a minute or two. Every step resumes where it stopped if it's interrupted. Test-set predictions and scores are saved in `results/`, and figures in `figures/`.

**Where things are:**

| Folder | Contents |
|---|---|
| `scripts/` | Data collection: matching to Deezer and Last.fm, release-year checks, downloading previews |
| `src/` | Spectrograms, CNN14 features, the models (`train_model_a.py` for spectrograms only, `train_model_c.py` and `train_mlp_head.py` for spectrograms + metadata) and the figures |
| `results/` | Scores and test-set predictions for every model |
| `figures/` | The figures and tables in this README |
