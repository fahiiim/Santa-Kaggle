import json

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

with open('research/yuki/santa2026-boscoster-gapdescent-portfolio.ipynb', encoding='utf-8') as f:
    nb = json.load(f)

source = ''.join(nb['cells'][17]['source'])
print(source)
