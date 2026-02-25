#!/usr/bin/env python3
"""
Analyze scanned feedback cards from a conference talk PDF.

Extracts 3 numeric ratings (Knowledge, Delivery, Supporting Materials)
from each card using Tesseract OCR + pixel-density analysis, then writes
a CSV with per-card scores and an appended summary.

Requirements:
    pip install pdf2image pytesseract Pillow numpy
    brew install poppler tesseract tesseract-lang
"""

import csv
import sys
from pathlib import Path
from statistics import mean, median

import numpy as np
import pytesseract
from pdf2image import convert_from_path
from PIL import ImageEnhance

PDF_PATH = Path(__file__).parent / "feedback.pdf"
OUTPUT_CSV = Path(__file__).parent / "feedback_results.csv"

SCORE_LABELS = ["Knowledge", "Delivery", "Supporting_Materials"]
FALLBACK_COL_CENTRES = [510, 612, 716, 819, 924]


def preprocess(img):
    gray = img.convert("L")
    return ImageEnhance.Contrast(gray).enhance(2.0)


def find_score_columns(ocr_data):
    """Find x-centres of the printed '1 2 3 4 5' header row."""
    texts = ocr_data["text"]
    lefts = ocr_data["left"]
    tops = ocr_data["top"]
    widths = ocr_data["width"]
    confs = ocr_data["conf"]

    digit_hits = {}
    for i, txt in enumerate(texts):
        txt = txt.strip()
        if txt in ("1", "2", "3", "4", "5") and int(confs[i]) > 50:
            cx = lefts[i] + widths[i] // 2
            digit_hits.setdefault(txt, []).append((tops[i], cx))

    if len(digit_hits) < 3:
        return None

    all_ys = []
    for digit in ("1", "2", "3", "4", "5"):
        if digit in digit_hits:
            for y, cx in digit_hits[digit]:
                all_ys.append(y)
    if not all_ys:
        return None

    median_y = int(np.median(all_ys))
    centres = {}
    for digit in ("1", "2", "3", "4", "5"):
        if digit in digit_hits:
            candidates = [(y, cx) for y, cx in digit_hits[digit] if abs(y - median_y) < 40]
            if candidates:
                centres[int(digit)] = candidates[0][1]

    if len(centres) < 3:
        return None

    known = sorted(centres.items())
    if len(known) >= 2:
        xs = [cx for _, cx in known]
        nums = [n for n, _ in known]
        avg_gap = (xs[-1] - xs[0]) / (nums[-1] - nums[0])
        base_x = xs[0] - (nums[0] - 1) * avg_gap
        return [int(base_x + i * avg_gap) for i in range(5)]

    return None


def find_label_y(ocr_data, keyword):
    """Find the y-coordinate of a label line containing `keyword`."""
    for i, txt in enumerate(ocr_data["text"]):
        if keyword.lower() in txt.strip().lower():
            return ocr_data["top"][i]
    return None


def detect_score(arr, col_centres, y_start, y_end, half_w=40):
    """Return the score (1-5) with the highest dark-pixel density in its cell.

    Tries multiple binarisation thresholds and picks the result with the
    clearest signal (highest ratio between top-two columns).
    """
    best_score = None
    best_ratio = 0.0

    for thresh in (100, 128):
        dark_counts = []
        for cx in col_centres:
            x0 = max(cx - half_w, 0)
            x1 = min(cx + half_w, arr.shape[1])
            y0 = max(y_start, 0)
            y1 = min(y_end, arr.shape[0])
            region = arr[y0:y1, x0:x1]
            dark_counts.append(int(np.sum(region < thresh)))

        if not dark_counts or max(dark_counts) == 0:
            continue

        max_idx = int(np.argmax(dark_counts))
        sorted_counts = sorted(dark_counts, reverse=True)
        ratio = sorted_counts[0] / max(sorted_counts[1], 1)

        if ratio > best_ratio:
            best_ratio = ratio
            best_score = max_idx + 1

    if best_ratio < 1.05:
        return None

    return best_score


def process_page(img, page_num):
    enhanced = preprocess(img)
    arr = np.array(enhanced)

    ocr_data = pytesseract.image_to_data(
        enhanced, lang="eng+fra", config="--psm 6", output_type=pytesseract.Output.DICT
    )

    col_centres = find_score_columns(ocr_data) or FALLBACK_COL_CENTRES

    knowledge_y = find_label_y(ocr_data, "Knowledge") or find_label_y(ocr_data, "connaissance")
    delivery_y = find_label_y(ocr_data, "Delivery") or find_label_y(ocr_data, "présentation")
    support_y = find_label_y(ocr_data, "Supporting") or find_label_y(ocr_data, "matériel")

    row_margin = 35

    def score_row(label_y):
        if label_y is None:
            return None
        return detect_score(arr, col_centres, label_y - row_margin, label_y + row_margin)

    return {
        "Card": page_num,
        "Knowledge": score_row(knowledge_y),
        "Delivery": score_row(delivery_y),
        "Supporting_Materials": score_row(support_y),
    }


def write_csv(records, path):
    fields = ["Card", "Knowledge", "Delivery", "Supporting_Materials"]

    valid_scores = {label: [] for label in SCORE_LABELS}
    flagged = []

    for r in records:
        for label in SCORE_LABELS:
            val = r[label]
            if val is not None:
                valid_scores[label].append(val)
            else:
                flagged.append(r["Card"])

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in records:
            row = dict(r)
            for label in SCORE_LABELS:
                if row[label] is None:
                    row[label] = ""
            writer.writerow(row)

        f.write("\n")
        writer.writerow({"Card": "SUMMARY", "Knowledge": "", "Delivery": "",
                          "Supporting_Materials": ""})
        writer.writerow({"Card": "Total cards", "Knowledge": len(records),
                          "Delivery": "", "Supporting_Materials": ""})

        for label in SCORE_LABELS:
            scores = valid_scores[label]
            if scores:
                avg = mean(scores)
                med = median(scores)
                dist = {s: scores.count(s) for s in range(1, 6)}
                dist_str = "  ".join(f"{s}:{dist[s]}" for s in range(1, 6))
                writer.writerow({
                    "Card": f"Avg {label}",
                    "Knowledge": f"{avg:.2f}",
                    "Delivery": f"Median: {med}",
                    "Supporting_Materials": f"Distribution: {dist_str}",
                })

        if flagged:
            unique_flagged = sorted(set(flagged))
            writer.writerow({
                "Card": "Flagged for review",
                "Knowledge": ", ".join(str(c) for c in unique_flagged),
                "Delivery": "", "Supporting_Materials": "",
            })


def main():
    pdf_path = PDF_PATH
    if len(sys.argv) > 1:
        pdf_path = Path(sys.argv[1])

    if not pdf_path.exists():
        print(f"Error: PDF not found at {pdf_path}", file=sys.stderr)
        sys.exit(1)

    print("Converting PDF pages to images...")
    images = convert_from_path(str(pdf_path))
    total = len(images)
    print(f"Found {total} pages.")

    records = []
    for i, img in enumerate(images, 1):
        print(f"  Processing card {i}/{total}...", end="", flush=True)
        record = process_page(img, i)
        records.append(record)
        score_str = "/".join(
            str(record[l]) if record[l] else "?" for l in SCORE_LABELS
        )
        print(f"  scores: {score_str}")

    output = OUTPUT_CSV
    if len(sys.argv) > 2:
        output = Path(sys.argv[2])

    write_csv(records, output)

    print(f"\nResults written to {output}")
    print("\n--- Quick Summary ---")
    for label in SCORE_LABELS:
        scores = [r[label] for r in records if r[label] is not None]
        if scores:
            print(f"  {label}: avg={mean(scores):.2f}, median={median(scores)}, n={len(scores)}")
        else:
            print(f"  {label}: no valid scores")

    flagged = [r["Card"] for r in records if any(r[l] is None for l in SCORE_LABELS)]
    if flagged:
        print(f"\n  Cards flagged for manual review (missing scores): {flagged}")


if __name__ == "__main__":
    main()
