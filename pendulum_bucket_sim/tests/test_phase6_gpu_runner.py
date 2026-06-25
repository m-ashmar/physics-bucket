"""
tests/test_phase6_gpu_runner.py
===============================
Runs the GPU tests (Taichi) in a completely isolated subprocess.

Because Taichi and Numba both load their own bundled versions of the LLVM 
compiler library, importing them into the same Python process on macOS
causes an LLVM symbol collision and a hard `abort trap`.

To ensure the test suite can run fully (testing both Numba CPU pipelines
and Taichi GPU pipelines), the GPU tests are placed in `gpu_suite_phase6.py`
(which is NOT automatically collected by pytest because it does not start 
with `test_`) and invoked via this subprocess wrapper.
"""
import sys
import subprocess
import pytest
import os

def test_gpu_suite_in_subprocess():
    """Run the Taichi-dependent Milestone 6C tests in an isolated process."""
    # Find the path to gpu_suite_phase6.py
    current_dir = os.path.dirname(os.path.abspath(__file__))
    suite_path = os.path.join(current_dir, "gpu_suite_phase6.py")
    
    # Run pytest on the isolated suite
    result = subprocess.run(
        [sys.executable, "-m", "pytest", suite_path, "-v"],
        capture_output=True,
        text=True
    )
    
    # If the subprocess fails, print its output so pytest captures it
    if result.returncode != 0:
        print("--- Subprocess stdout ---")
        print(result.stdout)
        print("--- Subprocess stderr ---")
        print(result.stderr)
        
    assert result.returncode == 0, "GPU subprocess test suite failed!"
