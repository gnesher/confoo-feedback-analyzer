# Feedback Card Analyzer

Extracts numeric scores from scanned conference feedback cards (PDF) and produces a CSV with per-card ratings and a summary.

Each feedback card is expected to have three rated categories (1-5 scale):

- **Knowledge**
- **Delivery**
- **Supporting Materials**

The script uses Tesseract OCR to locate the printed score columns, then applies pixel-density analysis to determine which number is circled/marked on each row. This approach is far more reliable than trying to OCR handwritten marks directly.

## Prerequisites

### System dependencies (macOS)

```bash
brew install poppler tesseract tesseract-lang
```

- `poppler` -- converts PDF pages to images
- `tesseract` + `tesseract-lang` -- OCR engine with French language support (cards are bilingual EN/FR)

### Python dependencies

Requires Python 3.8+.

```bash
pip install -r requirements.txt
```

## Usage

Place your scanned feedback PDF in this directory, then run:

```bash
python3 analyze_feedback.py
```

By default the script looks for `feedback.pdf` in the same directory and writes `feedback_results.csv`. You can override both paths via command-line arguments:

```bash
python3 analyze_feedback.py path/to/feedback.pdf path/to/output.csv
```

## Output

The CSV contains one row per card with columns `Card`, `Knowledge`, `Delivery`, `Supporting_Materials`, followed by a summary section:

| Card | Knowledge | Delivery | Supporting_Materials |
|------|-----------|----------|----------------------|
| 1    | 5         | 5        | 5                    |
| 2    | 5         | 5        | 4                    |
| ...  | ...       | ...      | ...                  |

The summary includes:

- Average and median scores per category
- Score distribution (count of 1s through 5s)
- List of cards flagged for manual review (if any scores couldn't be detected)

## How it works

1. **PDF to images** -- each page is converted to a PIL image via `pdf2image`/poppler.
2. **Column detection** -- Tesseract OCR locates the printed "1 2 3 4 5" header to dynamically find score column positions (falls back to hardcoded positions if OCR fails).
3. **Label detection** -- OCR finds the y-coordinates of "Knowledge", "Delivery", and "Supporting materials" labels (matching both English and French variants).
4. **Score detection** -- for each label row, pixel density is measured across the five score columns at multiple binarisation thresholds. The column with the most dark pixels (i.e. the circled number) is selected as the score.
5. **CSV output** -- scores are written per card, with a summary block appended at the end.
