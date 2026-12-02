import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper
with open('solvers/tony_solver.cpp', 'r', encoding='utf-8') as f:
    c = f.read()

idx = c.find('int main(int argc')
new_main = """int main(int argc, char **argv) {
    try {
        int width = argc > 1 ? std::stoi(argv[1]) : 3;
        std::string id;
        Int limit;
        int ns, nt;
        while (std::cin >> id >> limit >> ns >> nt) {
            Puzzle p(limit, width);
            p.starts.resize(ns);
            p.targets.resize(nt);
            for (auto &x : p.starts) std::cin >> x;
            for (auto &x : p.targets) std::cin >> x;
            p.solve();
            auto prog = p.compile();
            std::cout << id << " [";
            for (size_t k = 0; k < prog.size(); k++) {
                auto [op, a, b, dest] = prog[k];
                if (k) std::cout << ',';
                std::cout << "[\\"" << char(op) << "\\"," << a << ',' << b << ',' << dest << ']';
            }
            std::cout << "]\\n" << std::flush;
        }
    } catch (const std::exception &e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
}
"""
c = c[:idx] + new_main
with open('solvers/tony_solver.cpp', 'w', encoding='utf-8') as f:
    f.write(c)
print("Successfully patched solvers/tony_solver.cpp")
