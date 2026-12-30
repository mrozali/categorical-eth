"""Self-test of the clean S3 production pipeline (code/s3/s3clean.py): block construction, completeness, observables against dense references, copy relations, reproduction of the gap ratios at L=10. All eight tests must pass. Usage: python code/checks/check_s3clean_tests.py [test numbers]"""
from _runlib import run_in_code

run_in_code("s3", "s3clean_tests.py")
