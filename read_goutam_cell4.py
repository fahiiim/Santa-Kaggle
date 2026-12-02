import json

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

with open('research/goutam/recursive-sqrt-lattice-superoptimizer.ipynb', encoding='utf-8') as f:
    nb = json.load(f)

source = ''.join(nb['cells'][4]['source'])
for idx, line in enumerate(source.split('\n')[:80]):
    print(f"{idx:2d}: {line}")
