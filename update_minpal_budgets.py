import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper
with open('research/atakan/extracted_source/elf_congruence_minpal.cpp', 'r') as f:
    code = f.read()

code = code.replace("static int N_DONE = 120;", "static int N_DONE = 48;")
code = code.replace("static int N_RECENT = 140;", "static int N_RECENT = 54;")

with open('research/atakan/extracted_source/elf_congruence_minpal.cpp', 'w') as f:
    f.write(code)

print("Updated N_DONE=48, N_RECENT=54 in elf_congruence_minpal.cpp")
