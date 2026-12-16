
import subprocess
import sys
import os

# Project directory
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

# Scripts to execute in order
pipeline_steps = [
    "update_actual_weather.py",
    "live_prediction.py",
    "performance_metrics.py",
    "performance_visualization.py"
]

print("\nAUTOMATED WEATHER PREDICTION PIPELINE")
print("=" * 45)

for step in pipeline_steps:
    script_path = os.path.join(PROJECT_DIR, step)

    print(f"\nRunning: {step}")
    print("-" * 45)

    if not os.path.exists(script_path):
        print(f"ERROR: {step} was not found!")
        sys.exit(1)

    try:
        subprocess.run(
            [sys.executable, script_path],
            cwd=PROJECT_DIR,
            check=True
        )
        print(f"SUCCESS: {step} completed!")

    except subprocess.CalledProcessError:
        print(f"FAILED: {step}")
        print("Pipeline stopped because of an error.")
        sys.exit(1)

print("\n" + "=" * 45)
print("ALL PIPELINE STEPS COMPLETED SUCCESSFULLY!")
print("=" * 45)
