"""Simple test runner (works without pytest)."""
import sys
sys.path.insert(0, "tests")
import test_app as t
for n in sorted(dir(t)):
    if n.startswith("test_"):
        getattr(t, n)(); print("PASSED", n)
