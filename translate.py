"""Extract text from a PDF (with OCR for scanned pages) and translate it to English.

Usage:
    python translate.py data/input/plan.pdf
    python translate.py data/input/plan.pdf --translator google --ocr-lang pol+eng

Requires Tesseract and Poppler to be installed for OCR.
"""

import argparse
import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path

import pdfplumber
import pymupdf
from langdetect import DetectorFactory, detect

# langdetect is random by default; a fixed seed gives the same result every run.
DetectorFactory.seed = 0

MIN_CHARS_PER_PAGE = 20
RETRIES = 3
STOP_AFTER_FAILED = 3  # several failures in a row usually means offline or blocked
CHUNK_SIZE = {"argos": 1500, "google": 4000}
GOOGLE_PAUSE = 1.5     # seconds between requests, to avoid rate limits

# langdetect's Chinese codes differ from the ones Google and Argos expect.
GOOGLE_CODES = {"zh-cn": "zh-CN", "zh-tw": "zh-TW"}
ARGOS_CODES = {"zh-cn": "zh", "zh-tw": "zt"}


# Text extraction

def is_thin(text):
    """True if a page has so little text that it is probably a scan."""
    return len(text.strip()) < MIN_CHARS_PER_PAGE


def ocr_page(pdf_path, page_number, lang):
    """Render one page as an image and read it with Tesseract."""
    from pdf2image import convert_from_path
    import pytesseract

    image = convert_from_path(str(pdf_path), dpi=150,
                              first_page=page_number, last_page=page_number)[0]
    try:
        return pytesseract.image_to_string(image, lang=lang)
    except pytesseract.TesseractError as error:
        print(f"OCR language '{lang}' failed ({error}); using English")
        return pytesseract.image_to_string(image, lang="eng")

def clean_pages(pages):
    """Drop blank lines and running headers, and label each page for better readability"""
    split = [[line.strip() for line in page.splitlines() if line.strip()]
             for page in pages]

    # A line near the top of many pages is a running header
    counts = Counter(line for lines in split for line in set(lines[:5]))
    headers = {line for line, n in counts.items()
               if n >= max(3, 0.3 * len(pages))}

    cleaned = []
    for number, lines in enumerate(split, start=1):
        top = [line for line in lines[:5] if line not in headers]
        if top and re.fullmatch(r"\d{1,3}|[ivxl]+", top[0]):
            top = top[1:]  # printed page number
        cleaned.append(f"--- Page {number} ---\n" + "\n".join(top + lines[5:]))
    return "\n\n".join(cleaned)   


def extract_text(pdf_path, ocr_lang):
    """Extract text page by page, using slower methods only where needed."""
    pages = []
    with pymupdf.open(pdf_path) as doc, pdfplumber.open(pdf_path) as plumber:
        for number, page in enumerate(doc, start=1):
            text = page.get_text() or ""
            if is_thin(text):
                fallback = plumber.pages[number - 1].extract_text() or ""
                text = max(text, fallback, key=len)
            if is_thin(text):
                text = max(text, ocr_page(pdf_path, number, ocr_lang), key=len)
            pages.append(text)
            print(f"Extracted page {number}/{len(doc)}", end="\r")
    print()
    return clean_pages(pages)


# Language detection

def detect_language(text):
    """Vote across samples spread through the document, not just the first page."""
    text = text.strip()
    step = max(len(text) // 6, 1)
    votes = Counter()
    for start in range(0, len(text), step):
        sample = text[start:start + 2000]
        if len(sample.strip()) < 50:
            continue
        try:
            votes[detect(sample)] += 1
        except Exception:  # langdetect fails on samples with no letters
            pass
    return votes.most_common(1)[0][0] if votes else "unknown"


# Translation

def chunk_text(text, max_len):
    """Split on line breaks into chunks of at most max_len characters."""
    chunks, current = [], ""
    for line in text.split("\n"):
        while len(line) > max_len:  # hard-split very long lines
            if current:
                chunks.append(current)
                current = ""
            chunks.append(line[:max_len])
            line = line[max_len:]
        if current and len(current) + len(line) + 1 > max_len:
            chunks.append(current)
            current = line
        else:
            current = f"{current}\n{line}" if current else line
    if current:
        chunks.append(current)
    return chunks


def make_google_translator(source):
    from deep_translator import GoogleTranslator

    code = GOOGLE_CODES.get(source, source)
    return GoogleTranslator(source=code, target="en").translate


def make_argos_translator(source):
    """Load the offline model, downloading it the first time."""
    try:
        import argostranslate.package as packages
        import argostranslate.translate as argos
    except ImportError:
        raise SystemExit("Argos is not installed (it needs Python 3.10+). "
                         "Install argostranslate or use --translator google.")

    code = ARGOS_CODES.get(source, source)

    def installed():
        languages = {lang.code: lang for lang in argos.get_installed_languages()}
        if code in languages and "en" in languages:
            return languages[code].get_translation(languages["en"])
        return None

    translation = installed()
    if translation is None:
        print(f"Downloading Argos model {code} -> en")
        packages.update_package_index()
        model = next((p for p in packages.get_available_packages()
                      if p.from_code == code and p.to_code == "en"), None)
        if model is None:
            raise SystemExit(f"No Argos model for {code} -> en. Try --translator google.")
        packages.install_from_path(model.download())
        translation = installed()
    return translation.translate


def translate_with_retries(translate, chunk):
    """Return the translation, or None if every attempt fails."""
    for attempt in range(RETRIES):
        try:
            return translate(chunk)
        except Exception as error:
            print(f"\n{type(error).__name__} (attempt {attempt + 1}/{RETRIES})")
            if attempt < RETRIES - 1:
                time.sleep(5 * 2 ** attempt)
    return None


def translate_document(text, source, translator, cache_file):
    """Translate chunk by chunk, saving progress so a rerun resumes.

    Returns None if the translation is incomplete.
    """
    make = make_argos_translator if translator == "argos" else make_google_translator
    translate = make(source)
    cache = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}

    results, failed_in_a_row = [], 0
    chunks = chunk_text(text, CHUNK_SIZE[translator])
    for number, chunk in enumerate(chunks, start=1):
        key = hashlib.md5(chunk.encode()).hexdigest()
        if key not in cache:
            result = translate_with_retries(translate, chunk) if chunk.strip() else chunk
            if result is None:
                failed_in_a_row += 1
                if failed_in_a_row >= STOP_AFTER_FAILED:
                    break
                continue
            failed_in_a_row = 0
            cache[key] = result
            cache_file.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
            if translator == "google":
                time.sleep(GOOGLE_PAUSE)
        results.append(cache[key])
        print(f"Translated chunk {number}/{len(chunks)}", end="\r")
    print()
    return "\n".join(results) if len(results) == len(chunks) else None


# Command line

def parse_args():
    parser = argparse.ArgumentParser(description="Extract and translate a PDF.")
    parser.add_argument("pdf", type=Path, help="PDF to process")
    parser.add_argument("--translator", choices=["argos", "google"], default="argos",
                        help="argos runs offline; google sends the text online")
    parser.add_argument("--ocr-lang", default="rus+eng", help="Tesseract language(s)")
    parser.add_argument("--output", type=Path, default=Path("data/output"),
                        help="output folder")
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.pdf.is_file():
        raise SystemExit(f"File not found: {args.pdf}")
    args.output.mkdir(parents=True, exist_ok=True)

    text = extract_text(args.pdf, args.ocr_lang)
    if not text.strip():
        raise SystemExit("No text found.")

    language = detect_language(text)
    print(f"Detected language: {language}")

    if language not in ("en", "unknown"):
        cache_file = args.output / f"{args.pdf.stem}_{language}_{args.translator}_cache.json"
        text = translate_document(text, language, args.translator, cache_file)
        if text is None:
            raise SystemExit("Translation incomplete. Run again to resume.")

    out_file = args.output / f"{args.pdf.stem}_extracted_eng.txt"
    out_file.write_text(text, encoding="utf-8")
    print(f"Saved to {out_file}")


if __name__ == "__main__":
    main()