# Urban Expertise Project: PlanLingo
A Python pipeline that extracts text from city master plan PDFs, including scanned pages, and translates it into English.

## How it's built
The pipeline is written in Python with `PyMuPDF`, `pdfplumber`, `pytesseract`, `langdetect`, `Argos Translate` and `deep-translator`. It all runs from `translate.py`.

| Step | Function | What it does |
| --- | --- | --- |
| 1. Extract | `extract_text` | Reads each page with PyMuPDF, falling back to pdfplumber and Tesseract OCR |
| 2. Clean | `clean_pages` | Removes blank lines and repeated headers, and labels each page |
| 3. Detect language | `detect_language` | Samples text throughout the document |
| 4. Translate | `translate_document` | Translates in chunks with retries and saved progress |
| 5. Save | `process_file` | Writes the English text file |

## Data
The input is city master plan PDFs, digital or scanned. The plans and their translations aren't included in this repository. To run the pipeline, put your own PDFs in `data/input/`.

## Installation
You'll need Python 3.10+, Git, [Tesseract](https://github.com/tesseract-ocr/tesseract) (with your documents' language packs) and [Poppler](https://poppler.freedesktop.org/). In a terminal, run:

```bash
git clone https://github.com/WiktoriaMleczko/urban-expertise-project-.git
cd urban-expertise-project-
python3 -m venv .venv
source .venv/bin/activate      # for Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage
Process one PDF or a whole folder:

```bash
python translate.py data/input/plan.pdf
python translate.py data/input
```

| Option | Default | Description |
| --- | --- | --- |
| `--translator` | `argos` | `argos` (offline after the model downloads) or `google` |
| `--ocr-lang` | `rus+eng` | Languages for scanned pages, such as `pol+eng` |
| `--output` | `data/output` | Output folder |

## Outputs
| File | Contents |
| --- | --- |
| `<name>_extracted_eng.txt` | English text, labeled by page |
| `<name>_<language>_<translator>_cache.json` | Saved translation progress |

PDFs that already have an output file are skipped.

## Limitations
- Scanned pages need the right `--ocr-lang`, or the text may come out garbled.
- Each document is treated as one language.
- OCR and machine translation can contain errors, so check important passages against the original.
- Google Translate sends document text to an online service, which means it often fails if connection is unstable. 
