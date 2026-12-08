"""
Entry point for HydraLLM-recipe runs  [Thesis, added 2026-11-26].

Registers the hydrallm.* configs, then hands over to the ORIGINAL scripts/run_experiment.py
(unchanged), so `list` / `run` behave exactly as for the other configs:

    python -m hydrallm.run list flexllama
    python -m hydrallm.run run  flexllama,hydrallm.kd_tinyllama
"""
import runpy

import hydrallm.configs  # noqa: F401  (adds the configs to CONFIGS['flexllama'])

if __name__ == '__main__':
    runpy.run_module('scripts.run_experiment', run_name='__main__', alter_sys=True)
