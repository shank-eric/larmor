"""Smoke test for larmor_ear.main(): no local variable may shadow a module-level import.

Tonight main() crashed at start because a local `pc` shadowed `import phone_contracts as pc`.
The unit tests never run main(), so this checks its symbol table instead. Larmor's Python 3.12.
"""
import ast
import symtable
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

try:
    import larmor_ear as ear
except Exception as exc:  # noqa: BLE001
    ear = None
    SKIP = "needs Larmor's Python 3.12: %s" % exc
else:
    SKIP = ""

def module_uses(node, alias):
    """True when the function reads `alias.something`, which is how a module alias is used."""
    for sub in ast.walk(node):
        if (isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name)
                and sub.value.id == alias):
            return True
    return False


SOURCE = Path(__file__).resolve().parents[2] / "larmor_ear.py"


def function_table(top, name):
    for child in top.get_children():
        if child.get_type() == "function" and child.get_name() == name:
            return child
    raise AssertionError("no function %s" % name)


@unittest.skipIf(ear is None, SKIP)
class MainShadowingTests(unittest.TestCase):
    def test_main_exists(self):
        self.assertTrue(callable(ear.main))

    def test_main_has_no_local_that_shadows_a_module_alias_it_uses(self):
        """A local that has the name of an imported module alias makes the name local for the
        whole function, so `alias.attr` in main() raises UnboundLocalError at start. main() still
        has a local `pc` (the Smart Turn probability), which is fine only while main() reads the
        module through its full name, `phone_contracts`, as it does since 17e95d0."""
        text = SOURCE.read_text()
        top = symtable.symtable(text, str(SOURCE), "exec")
        aliases = {s.get_name() for s in top.get_symbols() if s.is_imported()}
        self.assertIn("pc", aliases)           # the alias that bit us
        main_table = function_table(top, "main")
        local_aliases = {s.get_name() for s in main_table.get_symbols()
                         if s.get_name() in aliases and s.is_local()}
        main_ast = next(n for n in ast.parse(text).body
                        if isinstance(n, ast.FunctionDef) and n.name == "main")
        broken = sorted(a for a in local_aliases if module_uses(main_ast, a))
        self.assertEqual(broken, [], "main() uses a module alias that it also assigns: %s" % broken)


if __name__ == "__main__":
    unittest.main()
