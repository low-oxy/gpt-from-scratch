import re

with open("input.txt", "r", encoding="utf-8") as f:
    text = f.read()

# Normalize line endings
text = text.replace("\r\n", "\n")

# Remove excessive spaces
text = re.sub(r'[ \t]+', ' ', text)

# Remove excessive blank lines
text = re.sub(r'\n{3,}', '\n\n', text)

# Optional: remove front matter before first chapter/section
start = text.find("Section 1")
if start != -1:
    text = text[start:]

# Remove trailing whitespace
text = text.strip()

with open("clean_input.txt", "w", encoding="utf-8") as f:
    f.write(text)