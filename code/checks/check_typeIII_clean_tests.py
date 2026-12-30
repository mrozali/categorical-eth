"""Self-test of the clean type-III pipeline (code/typeIII/typeIII_clean.py): orbit bases, completeness against the dense spectrum of the earlier chain, observable blocks against full-space matrix elements, identities, frame swap, numerics. Usage: python code/checks/check_typeIII_clean_tests.py """
from _runlib import run_in_code

run_in_code("typeIII", "typeIII_clean_tests.py")
