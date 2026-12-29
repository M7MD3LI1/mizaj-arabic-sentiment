# Model card — Mizaj Arabic sentiment

## Model
Complement Naive Bayes over a TF-IDF union (word 1–2 grams + char_wb 3–5
grams, sublinear TF, Arabic normalization preprocessor). Selected over
Logistic Regression and LinearSVC by validation macro F1; refit on
train+validation (28,424 tweets) for the shipped artifact.

## Intended use
Classifying short Arabic social-media text as positive or negative, e.g.
monitoring mentions or triaging feedback. Not intended for decisions about
individual people, and not validated on formal/long-form Arabic.

## Training data
Arabic Sentiment Twitter Corpus (ASTC, Saad 2019) via the Hugging Face
Parquet mirror `arbml/Arabic_Sentiment_Twitter_Corpus`. 58,751 raw tweets
reduced to 35,531 after removing empties, conflicting-label texts and
normalized duplicates (see README for the full accounting). Labels were
derived from an emoji lexicon (weak supervision); emoji are stripped from
features to avoid label leakage. No license is declared on the mirror, so
the data is downloaded at runtime and never redistributed here.

## Evaluation
Stratified train/validation/test = 24,160 / 4,264 / 7,107 (seed 42).
Selection on validation only. Test: accuracy 0.680, macro F1 0.677;
negative P/R/F1 = 0.668/0.750/0.706, positive = 0.696/0.606/0.648.
The model is biased toward predicting negative (higher negative recall,
lower positive recall), which matters if the two error types cost differently.

## Limitations and risks
- Label noise from weak supervision caps achievable accuracy; some errors
  are arguably correct readings of mislabeled tweets.
- Binary polarity only: neutral, sarcastic or mixed texts will be forced
  into one class, sometimes with high confidence.
- Dialect, topic and time drift (2019 tweets) can degrade performance;
  re-evaluate on in-domain labelled data before relying on it.
- Naive Bayes probabilities are not calibrated frequencies.
- Tweets may contain personal content; the dataset is not redistributed
  in this repository.

## Reproducibility
`pip install -r requirements.txt && python train.py` (seed 42). Metrics in
`metrics.json` include the exact dataset accounting and split sizes.
