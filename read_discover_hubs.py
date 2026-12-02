import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper
with open('research/atakan/extracted_source/elf_shared_synthesis.cpp', 'r', encoding='utf-8') as f:
    lines = f.readlines()

for i, l in enumerate(lines[90:150], 91):
    print(f"{i}: {l}", end='')
