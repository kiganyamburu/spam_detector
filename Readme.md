# Spam Detector

A simple SMS spam detection project that classifies messages as "spam" or "ham" (not spam). This repository includes a small dataset (raw SMS messages), a trained model artifact, and the inference script.

## Project structure

- `spam_detection.py` — example inference script (loads the trained model and performs predictions).
- `data/SMSSpamCollection` — dataset (raw SMS messages: label and text per line).
- `model/spam_clf.joblib` — trained classifier (joblib format).
- `readme.md` — this file.

## Quick demo

Load the saved model and predict a single message (Python example):

```python
from joblib import load

# Adjust path as needed
model = load('model/spam_clf.joblib')

def predict(text: str) -> str:
		pred = model.predict([text])
		return 'spam' if pred[0] == 1 or str(pred[0]).lower() in ('spam',) else 'ham'

print(predict("Congratulations! You won a free ticket. Reply now to claim."))
```

If `spam_detection.py` expects command-line input, run it with Python. Example (PowerShell):

```powershell
# activate virtualenv if you have one
python spam_detection.py
```

## Requirements

- Python 3.8+ recommended
- Typical Python packages used by this project:
  - scikit-learn
  - pandas
  - joblib

You can install the most common dependencies with pip:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install scikit-learn pandas joblib
```

If you'd like, add a `requirements.txt` with pinned versions for reproducibility, for example:

```
scikit-learn>=1.0
pandas
joblib
```

## Dataset

The dataset included in `data/SMSSpamCollection` is a simple tab-separated (or space-separated) file with each line containing a label and the message text. Typical labels are `ham` (not spam) and `spam`.

If you plan to retrain the model, load the dataset, preprocess the text (tokenization, lowercasing, stop-word handling, vectorization), then fit a classifier (e.g., LogisticRegression, MultinomialNB, or a pipeline with TF-IDF + classifier).

## Training (summary)

A minimal training loop might look like:

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from joblib import dump

# load data (adjust parsing to match your file format)
df = pd.read_csv('data/SMSSpamCollection', sep='\t', header=None, names=['label','text'])
X_train, X_test, y_train, y_test = train_test_split(df['text'], df['label'], test_size=0.2, random_state=42)

pipe = Pipeline([
		('tfidf', TfidfVectorizer()),
		('clf', LogisticRegression(max_iter=1000)),
])

pipe.fit(X_train, y_train)
print('train score:', pipe.score(X_train, y_train))
print('test score:', pipe.score(X_test, y_test))

# save the pipeline
dump(pipe, 'model/spam_clf.joblib')
```

Adjust preprocessing and model choice for your needs.

## Model artifact

The trained model is stored in `model/spam_clf.joblib`. You can load it with `joblib.load(...)` or `sklearn.externals.joblib` (depending on your sklearn version).

## Notes and edge cases

- The dataset is small. Expect overfitting if you use a complex model without careful validation.
- Handle empty or very short messages gracefully in inference code.
- Be mindful of label encoding (some scripts use `0/1`, others use `ham/spam`) — verify the trained model's expected label format before using the prediction wrapper.

## Contributing

1. Fork the repository.
2. Add tests or improvements (e.g., better preprocessing, model tuning, CLI wrapper).
3. Create a PR describing changes.

If you'd like, I can add a simple CLI wrapper (argument parsing) to `spam_detection.py` that accepts a message string and prints the predicted label.

## License

Pick an appropriate license for your project (e.g., MIT). If you're unsure, add a `LICENSE` file with the MIT license.

## Contact

If you need help improving the README or adding examples, tell me what you'd like (CLI, web demo, docker, tests) and I can implement it.
