from ebooklib import epub, ITEM_DOCUMENT
from bs4 import BeautifulSoup
from pathlib import Path
import unicodedata
import re

BOOK_DIR = Path("books")
OUTPUT_FILE = "input.txt"


def clean_text(text):
    text = unicodedata.normalize("NFKC", text)

    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")
    text = text.replace("\t", " ")

    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r" {2,}", " ", text)

    # Fix EPUB drop caps
    text = re.sub(
        r"\n([A-Z])\n([a-z]{2,})",
        r"\1\2",
        text
    )

    # Remove excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def remove_front_matter(text):
    markers = [
        "Chapter 1",
        "CHAPTER 1",
        "Section 1",
        "SECTION 1",
        "Prologue"
    ]

    positions = []

    for marker in markers:
        pos = text.find(marker)
        if pos != -1:
            positions.append(pos)

    if positions:
        text = text[min(positions):]

    return text


def remove_back_matter(text):
    endings = [
        "About the Author",
        "ABOUT THE AUTHOR",
        "Acknowledgements",
        "ACKNOWLEDGEMENTS"
    ]

    positions = []

    for marker in endings:
        pos = text.find(marker)
        if pos != -1:
            positions.append(pos)

    if positions:
        text = text[:min(positions)]

    return text


def extract_epub(epub_path):
    print(f"Processing: {epub_path.name}")

    book = epub.read_epub(str(epub_path))

    sections = []

    for item in book.get_items():

        if item.get_type() != ITEM_DOCUMENT:
            continue

        try:
            soup = BeautifulSoup(
                item.get_content(),
                "html.parser"
            )

            for tag in soup(["script", "style"]):
                tag.decompose()

            text = soup.get_text(separator="\n")

            if text.strip():
                sections.append(text)

        except Exception as e:
            print(f"Skipped item: {e}")

    book_text = "\n\n".join(sections)

    book_text = clean_text(book_text)
    book_text = remove_front_matter(book_text)
    book_text = remove_back_matter(book_text)

    return book_text


all_books = []

epub_files = sorted(BOOK_DIR.glob("*.epub"))

if not epub_files:
    raise FileNotFoundError(
        f"No EPUB files found in {BOOK_DIR}"
    )

for epub_file in epub_files:

    book_text = extract_epub(epub_file)

    separator = (
        f"\n\n<|BOOK_START|> {epub_file.stem}\n\n"
    )

    all_books.append(separator)
    all_books.append(book_text)

final_text = "\n".join(all_books)

final_text = clean_text(final_text)

with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8"
) as f:
    f.write(final_text)

chars = sorted(set(final_text))

print("\nDone!")
print(f"Output: {OUTPUT_FILE}")
print(f"Characters: {len(final_text):,}")
print(f"Words: {len(final_text.split()):,}")
print(f"Unique chars: {len(chars)}")
print(f"Books processed: {len(epub_files)}")

print("\nSample:")
print(final_text[:3000])