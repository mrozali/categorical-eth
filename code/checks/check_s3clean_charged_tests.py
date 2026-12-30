"""Self-test of the charged-operator analysis of the clean S3 chain (code/s3/s3clean_charged.py): dressing U(T), channel table against the fusion table, kinematics. Usage: python code/checks/check_s3clean_charged_tests.py [test numbers]"""
from _runlib import run_in_code

run_in_code("s3", "s3clean_charged_tests.py")
