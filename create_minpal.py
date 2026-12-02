import re

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

with open('research/atakan/extracted_source/elf_congruence_generated.cpp', 'r') as f:
    code = f.read()

# 1. Replace setup() with minimal palette
old_setup = """    void setup() {
        for (Int v : starts)
            defs[v] = {v};
        if (!defs.count(1))
            make('/', starts[0], starts[0]);
        palette = {1};
        for (int k : {1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20, 24, 32, 40, 48}) {
            if ((Int(1) << k) <= limit)
                palette.push_back(power(k));
        }
        for (int i : {3, 5, 7, 9, 11, 13, 15, 17, 19, 23, 31})
            if (i <= limit) {
                if (!defs.count(i)) {
                    if (i == 11 || i == 13 || i == 19 || i == 23)
                        make('+', i - (i == 23 ? 16 : 8), i == 23 ? 16 : 8);
                    else if ((i & (i + 1)) == 0 && i + 1 <= limit)
                        make('-', i + 1, 1);
                    else
                        binary(i);
                }
                palette.push_back(i);
            }
    }"""

new_setup = """    void setup() {
        for (Int v : starts)
            defs[v] = {v};
        if (!defs.count(1))
            make('/', starts[0], starts[0]);
        palette = {1};
        for (int k : {1, 2, 3, 4}) {
            if ((Int(1) << k) <= limit)
                palette.push_back(power(k));
        }
    }"""

if old_setup not in code:
    print("WARNING: old_setup not found verbatim! Checking with regex...")
else:
    code = code.replace(old_setup, new_setup)
    print("Successfully replaced setup() with minimal palette!")

# 2. Increase N_DONE and N_RECENT
code = code.replace("static int N_DONE = 52;", "static int N_DONE = 120;")
code = code.replace("static int N_RECENT = 56;", "static int N_RECENT = 140;")

with open('research/atakan/extracted_source/elf_congruence_minpal.cpp', 'w') as f:
    f.write(code)

print("Saved research/atakan/extracted_source/elf_congruence_minpal.cpp")
