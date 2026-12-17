import json

with open('research/tony/elf-calculator-with-register-reuse.ipynb', encoding='utf-8') as f:
    nb = json.load(f)

for idx, cell in enumerate(nb.get('cells', [])):
    source = ''.join(cell.get('source', []))
    lines = source.split('\n')
    print(f"Cell {idx} ({cell.get('cell_type')}): {lines[0] if lines else ''} ({len(lines)} lines)")
