# Mizaj — تحليل مشاعر النصوص العربية

أنا محمد علي، وده مشروع لتحليل مشاعر التغريدات والنصوص العربية القصيرة
(إيجابي / سلبي). الفكرة الأساسية إن النص العربي على السوشيال ميديا مليان
اختلافات إملائية: تشكيل، تطويل حروف («جمييييل»)، همزات بأشكال مختلفة،
ة/ه، ي/ى، ولهجات متعددة. فبنيت خط معالجة بيطبّع النص العربي الأول، وبعدين
بيحوّله لخصائص TF-IDF على مستوى الكلمات والحروف، وقارنت بين 3 نماذج خطية
على بيانات حقيقية كبيرة، مع تنظيف صارم للتكرارات اللي كانت هتسرّب بيانات
التدريب لبيانات الاختبار لو اتعاملت مع الملفات الجاهزة زي ما هي.

النتيجة الحالية: **Macro F1 = 0.677** على مجموعة اختبار محتجزة (7,107 تغريدة)
باستخدام Complement Naive Bayes. الرقم متواضع وده مقصود توثيقه بصراحة:
تصنيفات البيانات الأصلية مولّدة من معجم إيموجي (weak labels) مش مراجعة بشرية،
وإحنا بنشيل الإيموجي من الخصائص عمداً عشان النموذج يتعلم من النص نفسه.

---

## Dataset

- **Source:** Arabic Sentiment Twitter Corpus (ASTC), collected by Motaz Saad
  (2019) — 58,751 Arabic tweets labelled positive/negative using an emoji
  lexicon. This project downloads the public Parquet mirror
  [`arbml/Arabic_Sentiment_Twitter_Corpus`](https://huggingface.co/datasets/arbml/Arabic_Sentiment_Twitter_Corpus)
  from Hugging Face at runtime (no account or token needed):
  - `https://huggingface.co/api/datasets/arbml/Arabic_Sentiment_Twitter_Corpus/parquet/default/train/0.parquet`
  - `https://huggingface.co/api/datasets/arbml/Arabic_Sentiment_Twitter_Corpus/parquet/default/test/0.parquet`
- **License/terms:** the Hugging Face mirror does not declare a license, and
  the original corpus was released for research use. The data is therefore
  **not committed to this repository**; `train.py` downloads it into the
  gitignored `data/` folder. Check the source terms before any commercial use.
- **Why I re-split the data:** the shipped train/test files overlap heavily —
  thousands of identical tweets appear in both, and 20,889 rows are duplicates
  after normalization. Evaluating on the shipped test file would leak training
  text into the test set and inflate the score. So I merge both files,
  deduplicate on the *normalized* text, drop the 255 texts (2,294 rows) that
  carry conflicting labels, and make my own stratified split.

| Stage | Rows |
|---|---:|
| Raw (train + test files) | 58,751 |
| Empty after normalization | −37 |
| Conflicting-label rows removed | −2,294 |
| Duplicate rows removed | −20,889 |
| **Clean dataset** | **35,531** (18,250 negative / 17,281 positive) |
| Train / validation / test | 24,160 / 4,264 / 7,107 (stratified, seed 42) |

## Preprocessing (`mizaj/normalize.py`)

- Remove URLs and `@mentions`; keep the hashtag word itself (`#يوم_جميل` → `يوم جميل`)
  because hashtags often carry the sentiment.
- Strip diacritics (تشكيل) and tatweel (ـ).
- Unify alef forms (أ إ آ ٱ → ا), alef maqsura (ى → ي), ta marbuta (ة → ه),
  ؤ → و, ئ → ي; Arabic-Indic digits → Western digits.
- Collapse letter elongation (`سعييييد` → `سعيد`) while keeping legitimate
  double letters (`الله` stays `الله`).
- Drop punctuation and emoji. Emoji are removed on purpose: the labels were
  derived from an emoji lexicon, so keeping them would leak the label.
- A small built-in stopword list is provided but **off by default**, and
  negation words (لا، مش، لم، لن، ليس) are never treated as stopwords —
  they flip polarity.

## Model

TF-IDF feature union, both branches using the normalization above as the
preprocessor:

- word n-grams (1–2), `min_df=2`, max 60,000 features, sublinear TF;
- character `char_wb` n-grams (3–5), `min_df=3`, max 60,000 features —
  these capture dialect spelling variation and Arabic morphology
  (prefixes/suffixes) that word features miss on short noisy tweets.

Three classifiers were compared on the same features. Regularization strength
was picked on the validation split; the winner was selected by validation
macro F1, then refit on train+validation for the shipped model. Reported test
metrics are for models trained on the train split only.

## Results (held-out test, 7,107 tweets)

| Model | Validation macro F1 | Test accuracy | Test macro F1 |
|---|---:|---:|---:|
| Logistic Regression (C=1, class_weight=balanced) | 0.667 | 0.668 | 0.666 |
| LinearSVC (C=0.1, class_weight=balanced) | 0.672 | 0.670 | 0.668 |
| **Complement Naive Bayes (selected)** | **0.676** | **0.680** | **0.677** |

Selected model, per class:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| negative | 0.668 | 0.750 | 0.706 | 3,650 |
| positive | 0.696 | 0.606 | 0.648 | 3,457 |

Confusion matrix (rows = actual): negative → 2,737 correct / 913 predicted
positive; positive → 1,363 predicted negative / 2,094 correct.
Full numbers: [`metrics.json`](metrics.json),
[`confusion_matrix.csv`](confusion_matrix.csv),
strongest word features: [`top_features.md`](top_features.md).

## Setup and usage

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python train.py                 # downloads data, trains, writes metrics.json
python -m mizaj predict "أنا مبسوط جداً النهاردة، الجو جميل"
python -m mizaj predict --json "للأسف الخدمة كانت سيئة والتأخير ضايقني"
python -m mizaj serve --port 8000
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' \
     -d '{"text": "فيلم رائع، التمثيل ممتاز والقصة مؤثرة"}'
python -m unittest discover -s tests -v
```

The trained model is saved to `artifacts/model.joblib` (gitignored — retrain
to reproduce it). Sample inputs are in `examples/sample_texts.txt`.

## Project layout

```
mizaj/
  normalize.py   Arabic normalization + stopwords
  data.py        download, deduplicate, resolve label conflicts
  model.py       TF-IDF features, candidate models, predict/save/load
  train.py       split, compare, select on validation, write metrics
  cli.py         python -m mizaj predict | serve | train
  api.py         stdlib HTTP API (GET /health, POST /predict)
tests/           normalization cases, pipeline + cleaning tests
train.py         entry point
metrics.json / confusion_matrix.csv / top_features.md
MODEL_CARD.md
```

## Limitations

- **Weak labels.** ASTC labels come from an emoji lexicon, not human
  annotation, so there is a label-noise ceiling well below 100%. The same
  text sometimes appears with both labels (255 such texts were dropped).
- **Binary only.** Neutral/objective tweets are not represented; sarcasm,
  mixed sentiment and long formal text are out of scope.
- **Dialect and topic drift.** The corpus is multi-dialect tweets from 2019;
  performance on other domains (reviews, news, customer support) will differ.
- **Probabilities** from Complement Naive Bayes are useful for ranking but
  are not well calibrated; treat them as confidence scores, not frequencies.
- No stemming/lemmatization yet — character n-grams partly compensate.

## License

MIT — see [LICENSE](LICENSE). Dataset terms are separate; see above.

— Muhammad Ali
