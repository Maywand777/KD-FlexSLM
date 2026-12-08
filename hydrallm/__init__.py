"""
HydraLLM-style training recipe for FlexSLM  [Thesis, added 2026-11-26].

Everything here is NEW and SEPARATE: no file outside this folder was changed. The
original trainer/configs (training/training.py, config/experiments.py, ...) are
only imported and subclassed, never edited, so all earlier runs behave exactly as
before.

Source of the recipe: Kemme, Haberer, Hojjat, Landsiedel, "HydraLLM: Adaptive Width
Slicing for Elastic Text and Vision-Language Models", arXiv 2610.23455 (Oct 2026),
Table 9 (text-only column) and Sections 3.2 / 4.1 / B.2. See README.md.

Files:
  trainer.py      HydraLLMKDTrainer (+ context): one width per step, CE + z-loss + KD
  configs.py      the 160M-student / TinyLlama-1.1B-teacher configs (registered at import)
  reorder.py      importance-based reordering of the pretrained student (magnitude + CETT)
  run.py          `python -m hydrallm.run run flexllama,hydrallm.<name>`  (training)
  run_eval.py     `python -m hydrallm.run_eval --config flexllama,hydrallm.<name> ...`
  test_hydrallm.py   CPU tests, `python -m hydrallm.test_hydrallm`
  *.sh            Snellius job scripts (train / prepare data / reorder / eval)
"""
