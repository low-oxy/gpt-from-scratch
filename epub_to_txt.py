from ebooklib import epub
from bs4 import BeautifulSoup

book = epub.read_epub("The Restaurant at the End of the Universe (Douglas Adams) (z-library.sk, 1lib.sk, z-lib.sk).epub")

text_parts = []

for item in book.get_items():
    if item.get_type() == 9:  # HTML/XHTML documents
        soup = BeautifulSoup(item.get_content(), "html.parser")
        text_parts.append(soup.get_text(separator=" ", strip=True))

text = "\n\n".join(text_parts)

with open("input.txt", "w", encoding="utf-8") as f:
    f.write(text)

print("Saved to input.txt")
print(len(text))