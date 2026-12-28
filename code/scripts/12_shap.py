"""Run only step 12 of the pipeline (earlier steps must have produced their outputs)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import main as run_all
label, fn = run_all.STEPS[12 - 1]
run_all.log.info(f">>> STEP {label}")
fn()
