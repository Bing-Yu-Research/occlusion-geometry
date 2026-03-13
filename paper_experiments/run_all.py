#!/usr/bin/env python
"""
Run all paper experiments.
"""
import subprocess
import sys
import os


def run_script(script_name):
    """Run a Python script and check for errors."""
    print(f"\n{'='*60}")
    print(f"Running {script_name}...")
    print('='*60)
    
    result = subprocess.run(
        [sys.executable, script_name],
        capture_output=False,
        text=True
    )
    
    if result.returncode != 0:
        print(f"Error running {script_name}")
        return False
    
    return True


def main():
    """Run all experiments."""
    scripts = [
        'fig_accuracy.py',
        'fig_speed.py',
        'fig_scenario.py',
    ]
    
    # Create figures directory
    os.makedirs('figures', exist_ok=True)
    
    success = True
    for script in scripts:
        if os.path.exists(script):
            if not run_script(script):
                success = False
        else:
            print(f"Warning: {script} not found, skipping...")
    
    print("\n" + "="*60)
    if success:
        print("All experiments completed successfully!")
    else:
        print("Some experiments failed.")
    print("="*60)


if __name__ == "__main__":
    main()
