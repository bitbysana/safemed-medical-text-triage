# SafeMed: Uncertainty-Aware Medical Text Triage with Human Deferral

A text classifier that knows when to ask for help. SafeMed sorts mental-health statements into seven categories, measures how unsure it is, and passes the uncertain cases to a person instead of guessing.

> SafeMed is a research prototype, not a medical device. Never use it to screen, diagnose or triage real people. If you or someone you know is in crisis, contact your local emergency services or a crisis line.

## Features

- RoBERTa fine-tuned on seven categories
- Three measures of doubt: softmax, temperature scaling and MC Dropout
- A deferral rule set on validation data and applied unchanged to the test set
- A check on unrelated text, using news articles
- A web page to triage a statement and see why it was answered or passed on
- A draggable line that shows how accuracy changes as more cases go to a person

## Results

These numbers come from the `cpu` profile: 4,000 training statements, two epochs and the lower six layers frozen, trained on a laptop in 46 minutes. A `full` run on a GPU should do better. The test set is 1,000 unseen statements.

| Method                         | Accuracy | Macro-F1 | ECE   | NLL   | AURC  |
| ------------------------------ | -------- | -------- | ----- | ----- | ----- |
| Softmax                        | 76.70%   | 65.91%   | 4.84% | 0.607 | 8.59% |
| Temperature scaling (T = 1.10) | 76.70%   | 65.91%   | 3.07% | 0.602 | 8.57% |
| MC Dropout (10 passes)         | 76.60%   | 65.30%   | 2.50% | 0.602 | 8.76% |

Passing the doubtful cases to a person helps. With MC Dropout and a target of 15%, the rule passes on 15.6% of cases, and accuracy on the rest rises from 76.60% to 82.58%.

It is not enough for real triage:

- The rule catches 87 of 234 mistakes. The other 147 go through with no warning.
- Of 223 statements labelled Suicidal, 10 were read as Normal and never passed on.
- The model has no sense of unfamiliar text. It answered 309 of 400 news articles, and its doubt separates news from statements no better than chance (AUROC 0.48 to 0.53).

Every row is in [results_table.md](outputs/cpu/results/results_table.md).

## Stack

Python 3.13, PyTorch, Transformers, scikit-learn, Django 6 and plain JavaScript.

## Run

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
python -m pipeline.download_data
python -m pipeline.prepare_data
python -m pipeline.train
python -m pipeline.evaluate
python -m pipeline.analyze_failures

python manage.py runserver
```

Set `RUN_PROFILE` in `.env` to choose the size of the run:

| Profile | What it does                                       | Use it for                  |
| ------- | -------------------------------------------------- | --------------------------- |
| `full`  | All 35,203 training statements, all layers         | Final results, needs a GPU  |
| `cpu`   | 4,000 statements, lower half of the network frozen | A laptop                    |
| `quick` | A few hundred statements, one epoch                | Checking that the code runs |

Run the tests with `python manage.py test`.

## Structure

```text
src/           model, calibration, doubt and deferral
pipeline/      the steps above, one script each
apps/dashboard web pages and the triage API
config/        settings and urls
shared/enums/  methods, decisions and run profiles
constants.py   every path and setting
```

## Data

- [Sentiment Analysis for Mental Health](https://www.kaggle.com/datasets/suchintikasarkar/sentiment-analysis-for-mental-health), Open Database License
- [AG News](https://huggingface.co/datasets/fancyzhx/ag_news), used only as unrelated text

The statements are real public posts, so the data, the trained models and every file that quotes a post stay out of this repository.

## Limits

- The labels come from where a post was found, not from clinicians.
- The categories overlap, so some mistakes are label noise.
- Only English social media posts were used.

## References

- Guo et al. (2017). On Calibration of Modern Neural Networks. ICML.
- Gal and Ghahramani (2016). Dropout as a Bayesian Approximation. ICML.
- Geifman and El-Yaniv (2017). Selective Classification for Deep Neural Networks. NeurIPS.
