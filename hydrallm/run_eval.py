"""
lm-eval entry point for HydraLLM-recipe models  [Thesis, added 2026-11-26].

Registers the hydrallm.* configs, then runs the ORIGINAL eval/eval_lm_harness.py (unchanged):

    python -m hydrallm.run_eval --config flexllama,hydrallm.kd_tinyllama \
        --tasks wikitext,lambada_openai,hellaswag,piqa,arc_easy --output results/<name>.json
"""
import runpy

import hydrallm.configs  # noqa: F401  (adds the configs to CONFIGS['flexllama'])

if __name__ == '__main__':
    runpy.run_module('eval.eval_lm_harness', run_name='__main__', alter_sys=True)
