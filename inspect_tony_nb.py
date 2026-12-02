import json

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

with open('research/tony/elf-calculator-with-register-reuse.ipynb', encoding='utf-8') as f:
    nb = json.load(f)

for idx, cell in enumerate(nb.get('cells', [])):
    source = ''.join(cell.get('source', []))
    lines = source.split('\n')
    print(f"Cell {idx} ({cell.get('cell_type')}): {lines[0] if lines else ''} ({len(lines)} lines)")
