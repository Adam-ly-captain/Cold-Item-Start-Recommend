import time
from contextlib import contextmanager

@contextmanager
def timer(name=""):
    start = time.time()
    yield
    end = time.time()
    print(f"{name} took {end - start:.4f} seconds.")
    

@contextmanager
def timing():
    start = time.time()
    result = {}
    yield result
    result["elapsed"] = time.time() - start
    
