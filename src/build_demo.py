"""Pre-index the demo document (run once on your PC, before deployment).

    uv run src/build_demo.py data/samples/gdpr.pdf
"""
import sys
import time

from index import add_document, delete_session

delete_session("demo")
for path in sys.argv[1:]:
    start = time.time()
    print(f"{path} : {add_document('demo', path)} chunks en {time.time() - start:.0f} s")