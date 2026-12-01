"""Usage: python scripts/run_experiments.py --config configs/smoke.yaml --out results/smoke"""
import argparse, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.experiment_runner import run
ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True); a = ap.parse_args(); run(a.config, a.out)
