import json

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

with open('research/atakan/santa-2026-joint-recipes-for-large-puzzles.ipynb', encoding='utf-8') as f:
    nb = json.load(f)

for cell in nb.get('cells', []):
    if cell.get('cell_type') == 'markdown':
        print(''.join(cell.get('source', [])))
        print('---' * 20)
