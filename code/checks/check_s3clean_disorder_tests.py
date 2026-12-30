"""Self-test of the disorder operators (sector-changing operators from the periodic chain to the twisted chains) of the clean S3 chain (code/s3/s3clean_disorder.py): completeness of the channels, forbidden channels, derived-block checks at L = 5, 7, 8. Usage: python code/checks/check_s3clean_disorder_tests.py [test numbers]"""
from _runlib import run_in_code

run_in_code("s3", "s3clean_disorder_tests.py")
