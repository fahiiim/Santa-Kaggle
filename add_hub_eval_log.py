import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper
with open('research/atakan/extracted_source/elf_shared_synthesis_minpal.cpp', 'r') as f:
    code = f.read()

# Add logging inside exact_batches
old_log = "    for (int evaluation = 0; evaluation < hub_budget && evaluation < (int)hubs.size(); ++evaluation) {"
new_log = """    std::cerr << "TOTAL HUBS DISCOVERED: " << hubs.size() << "\\n";
    for (int evaluation = 0; evaluation < hub_budget && evaluation < (int)hubs.size(); ++evaluation) {
        std::cerr << "  Hub candidate " << evaluation << ": val=" << hubs[evaluation].value << " score=" << hubs[evaluation].score << " children=" << hubs[evaluation].children.size() << "\\n";"""

code = code.replace(old_log, new_log)

with open('research/atakan/extracted_source/elf_shared_synthesis_minpal.cpp', 'w') as f:
    f.write(code)

print("Added hub evaluation logging.")
