import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper
with open('research/atakan/extracted_source/elf_congruence_minpal.cpp', 'r') as f:
    code = f.read()

# Add logging when binary(target) is called
code = code.replace(
    "                if (s.end < 0)\n                    binary(target);",
    "                if (s.end < 0) {\n                    std::cerr << \"FALLBACK BINARY FOR TARGET: \" << target << \"\\n\";\n                    binary(target);\n                }"
)

with open('research/atakan/extracted_source/elf_congruence_minpal.cpp', 'w') as f:
    f.write(code)

print("Added fallback binary logging.")
