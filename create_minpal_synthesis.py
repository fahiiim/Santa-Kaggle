import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper
with open('research/atakan/extracted_source/elf_shared_synthesis.cpp', 'r') as f:
    code = f.read()

# 1. Include minpal instead of generated
code = code.replace(
    '#include "elf_congruence_generated.cpp"',
    '#include "elf_congruence_minpal.cpp"'
)

# 2. Expand divisor_hubs offsets to include 2-step seed combinations
old_offsets = """    std::vector<Value> offsets = {0, 1, 2, 3, 5};
    offsets.insert(offsets.end(), c.starts.begin(), c.starts.end());"""

new_offsets = """    std::vector<Value> offsets = {0, 1, 2, 3, 4, 5, 7, 8, 16};
    offsets.insert(offsets.end(), c.starts.begin(), c.starts.end());
    for (Value a : c.starts) {
        for (Value b : c.starts) {
            if (a + b <= c.limit) offsets.push_back(a + b);
            if (a > b) offsets.push_back(a - b);
        }
    }"""

if old_offsets in code:
    code = code.replace(old_offsets, new_offsets)
    print("Successfully expanded divisor_hubs offsets!")
else:
    print("WARNING: old_offsets not matched verbatim!")

with open('research/atakan/extracted_source/elf_shared_synthesis_minpal.cpp', 'w') as f:
    f.write(code)

print("Saved research/atakan/extracted_source/elf_shared_synthesis_minpal.cpp")
