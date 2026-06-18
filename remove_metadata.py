import re
with open("input.txt", "r", encoding="utf-8") as f:
    text = f.read()
text = text.replace("\r\n", "\n")
text = re.sub(r'[ \t]+', ' ', text)
text = re.sub(r'\n{3,}', '\n\n', text)
start = text.find("Section 1")
if start != -1:
    text = text[start:]
text = text.strip()
with open("clean_input.txt", "w", encoding="utf-8") as f:
    f.write(text)