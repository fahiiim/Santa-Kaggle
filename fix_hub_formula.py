import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper
with open('research/atakan/extracted_source/elf_shared_synthesis_minpal.cpp', 'r') as f:
    code = f.read()

# Fix the unrealistic improvement formula in divisor_hubs and discover_hubs
old_formula = "double improvement = 3.55 + .057 * bit_count(t) - weight;"
new_formula = "double improvement = std::max(7.5, .20 * bit_count(t)) - weight;"

if old_formula in code:
    code = code.replace(old_formula, new_formula)
    print("Fixed divisor_hubs improvement formula!")
else:
    print("WARNING: old_formula not found!")

# Also fix discover_hubs expected formula:
old_disc = "expected += std::max(0.0, 2.9 + .049 * bit_count(c.targets[route.target]) - route.weight);"
new_disc = "expected += std::max(0.0, std::max(7.0, .18 * bit_count(c.targets[route.target])) - route.weight);"

if old_disc in code:
    code = code.replace(old_disc, new_disc)
    print("Fixed discover_hubs expected formula!")

with open('research/atakan/extracted_source/elf_shared_synthesis_minpal.cpp', 'w') as f:
    f.write(code)

print("Saved updated elf_shared_synthesis_minpal.cpp")
