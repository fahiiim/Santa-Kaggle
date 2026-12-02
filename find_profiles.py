import re

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

with open('research/atakan/extracted_source/benchmark_scaffold_exchange.py', 'r', encoding='utf-8') as f:
    text = f.read()

profiles = re.findall(r'(\[.*?\])', text)
for p in set(profiles):
    if any(k in p for k in ['18', '60', '80', 'variant', 'passes']):
        print("Found profile:", p)
