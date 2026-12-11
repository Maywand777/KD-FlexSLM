"""
HydraLLM training step for FlexLLaMA  [Thesis, added 2026-11-26].

A SEPARATE trainer: it subclasses FlexLMKDTrainer (training/training.py) and overrides
only what HydraLLM does differently. Nothing in the original code is modified.

What HydraLLM does (arXiv 2610.23455, Sec. 3.2.2 and Table 9), and where it is here:

  1. ONE width per step. Every optimizer step samples a single width k and trains only
     that sub-network; the widths are drawn with weights [1, 1, 1, 3], so the full width
     is picked 3x as often as each of the others.        -> HydraLLMKDTrainer._select_levels
     (FlexLMTrainer._select_levels instead always trains the smallest AND the largest
     level plus random middle ones.)
  2. Loss  L = CE + lambda_z * L_z + lambda_KD * L_KD  with
        L_z  = mean over tokens of (logsumexp(logits))^2      (z-loss, PaLM)   lambda_z  = 1e-5
        L_KD = T^2 * KL(p_teacher || p_student), T = 2        (forward KL)     lambda_KD = 0.1
     NOTE: the CE term has weight 1 and KD is ADDED on top. The original FlexSLM trainer
     uses (1 - lambda) * CE + lambda * KD instead, with lambda = 0.5.
                                                           -> HydraLLMKDTrainer._step
  3. Gradient clipping at norm 1.0.                        -> HydraLLMKDTrainer._step
  4. The output head is sliced from ONE shared head (the prefix of the full head). FlexLLaMA
     has a separate output layer per level (random start except the largest), so here every
     smaller level's head is initialised from the matching slice of the pretrained full head
     (W[:, :d_level]); afterwards the heads train separately. This is NOT true weight sharing.
                                                           -> _init_level_heads_from_slice

Not changed: the model (FlexLLaMA, slices hidden/heads/MLP together, like HydraLLM), the
optimizer (AdamW, lr 3e-4, wd 0.1, default betas/eps = HydraLLM Table 9) and the per-step
warmup + cosine schedule of GPTTrainingContext.make_scheduler.

Extra (not in HydraLLM, for the thesis): kd_loss_type='reverse' gives KL(student || teacher),
and kd_weight = 0 switches the teacher off (no-KD baseline under the same recipe).
level_selection='sandwich' [added 2026-12-10]: train levels_per_step levels every step = the
smallest, the largest and (levels_per_step - 2) random middle levels (the inherited FlexSLM rule,
Yu & Huang's sandwich rule). Their gradients are summed in one optimizer step. The random draw is
seeded by (sampling_seed, step), so every GPU of a multi-GPU run picks the SAME middle level
(the earlier bug where each GPU drew its own level cannot happen here).

MatTA-style teaching-assistant term [added 2026-12-10] (Verma et al. 2025, Sec. 3.1, Eqs. 1-3):
  L_D = -sum_i p_TA,i log p_S,i  = cross-entropy with the TA's probabilities as the target (T = 1),
  the TA's side detached (stop-gradient, as in MatTA). Implemented as KL(p_TA || p_S) at
  temperature ta_temperature (x T^2): at T = 1 it differs from the cross-entropy only by the TA's
  entropy, a constant for the student, so the gradients are the same.
  TA = an IN-PLACE level of the same slimmable model (default: the full width; MatTA's student is
  nested in its TA too). Every level NARROWER than ta_level gets  + ta_weight * ramp(step) * L_D
  on top of the HydraLLM loss. The TA logits come from an extra no-grad forward pass at ta_level,
  so the level sampling and every other loss term stay exactly as in the run without the TA term.
  Ramp (MatTA drops L_D at the start, length not given): 0 before ta_start_step, then linear to 1
  over ta_ramp_steps. MatTA gives no weights; ta_weight is chosen by us.
"""
import random
from functools import partial

import torch
import torch.nn.functional as F

import utils
from config.experiments import LLaMAKDTrainingContext
from training import FlexLMKDTrainer


class HydraLLMTrainingContext(LLaMAKDTrainingContext):
    """Settings of the HydraLLM recipe on top of LLaMAKDTrainingContext.

    New settings:
      kd_weight      lambda_KD, ADDED to the CE loss (HydraLLM: 0.1). 0 = no teacher at all.
      z_loss_alpha   lambda_z (HydraLLM: 1e-5).
      level_weights  sampling weights per level, one entry per level (HydraLLM: [1, 1, 1, 3]).
      level_selection  'weighted' = ONE level per step drawn with level_weights (HydraLLM);
                     'sandwich' = smallest + largest + (levels_per_step - 2) random middle levels.
      levels_per_step  levels trained per step with 'sandwich' (>= 2; e.g. 3).
      ta_weight      weight of the MatTA TA->student term (0 = off, the default).
      ta_level       level that acts as TA (None = the full width).
      ta_temperature temperature of the TA term (MatTA: 1).
      ta_start_step, ta_ramp_steps  ramp-in of the TA term (see module docstring).
      sampling_seed  seed of the per-step level draw (HydraLLM: 42).
      head_init      'slice' = initialise smaller levels' output heads from the full head's
                     prefix (see module docstring); 'none' = leave them as built.
      data_dir       folder with the prepared .bin corpus (see hydrallm/prepare_data.sh).
      micro_batch_size  None = whole batch in one pass. N = cut each batch into pieces of N
                     sequences and sum their gradients (same result, less memory; 1-GPU runs).
    Everything else is passed on to LLaMAKDTrainingContext / FlexTrainingContext.
    """

    def __init__(self, kd_weight: float = 0.1, z_loss_alpha: float = 1e-5,
                 level_weights=(1, 1, 1, 3), sampling_seed: int = 42,
                 level_selection: str = 'weighted', levels_per_step: int = 1,
                 ta_weight: float = 0.0, ta_level: int = None, ta_temperature: float = 1.0,
                 ta_start_step: int = 0, ta_ramp_steps: int = 0,
                 head_init: str = 'slice', data_dir: str = None,
                 kd_temperature: float = 2.0,
                 tokenizer_name: str = 'JackFram/llama-160m',
                 max_seq_length: int = 2048, batch_size: int = 6,
                 micro_batch_size: int = None,
                 **kwargs):
        kwargs.setdefault('dataset', 'fineweb-edu-memmap')
        kwargs.setdefault('epochs', 1)          # one pass = the fixed 20k steps of HydraLLM
        kwargs.setdefault('patience', 100)      # HydraLLM has no early stopping: never triggers
        kwargs.setdefault('gradient_clip_val', 1.0)
        super().__init__(kd_lambda=kd_weight, kd_temperature=kd_temperature,
                         tokenizer_name=tokenizer_name, max_seq_length=max_seq_length,
                         batch_size=batch_size, **kwargs)
        if head_init not in ('slice', 'none'):
            raise ValueError(f"head_init must be 'slice' or 'none', got {head_init!r}")
        self.kd_weight = kd_weight
        self.z_loss_alpha = z_loss_alpha
        self.level_weights = tuple(level_weights)
        if level_selection not in ('weighted', 'sandwich'):
            raise ValueError(f"level_selection must be 'weighted' or 'sandwich', got {level_selection!r}")
        if level_selection == 'weighted' and levels_per_step != 1:
            raise ValueError("level_selection='weighted' trains one level per step (levels_per_step=1)")
        if level_selection == 'sandwich' and levels_per_step < 2:
            raise ValueError("level_selection='sandwich' needs levels_per_step >= 2")
        self.level_selection = level_selection
        if ta_weight < 0 or ta_temperature <= 0 or ta_start_step < 0 or ta_ramp_steps < 0:
            raise ValueError("ta_weight, ta_start_step, ta_ramp_steps must be >= 0 and ta_temperature > 0")
        self.ta_weight = float(ta_weight)
        self.ta_level = ta_level
        self.ta_temperature = float(ta_temperature)
        self.ta_start_step = int(ta_start_step)
        self.ta_ramp_steps = int(ta_ramp_steps)
        self.levels_per_step = int(levels_per_step)
        self.sampling_seed = sampling_seed
        self.head_init = head_init
        self.data_dir = data_dir
        self.micro_batch_size = micro_batch_size
        if data_dir is not None and self.loader_function.func is utils.load_fineweb_edu_memmap:
            # same loader as the original memmap path, but pointed at our own corpus folder
            self.loader_function = partial(
                utils.load_fineweb_edu_memmap, max_seq_length=max_seq_length,
                batch_size=batch_size, tokenizer_name=tokenizer_name, data_dir=data_dir)


class HydraLLMKDTrainer(FlexLMKDTrainer):
    """FlexLMKDTrainer with the HydraLLM sampling rule, loss and gradient clipping."""

    def __init__(self, model_config, training_context):
        super().__init__(model_config, training_context)
        n_levels = len(list(model_config.hidden_dims))
        if (getattr(training_context, 'level_selection', 'weighted') == 'sandwich'
                and training_context.levels_per_step > n_levels):
            raise ValueError(f"levels_per_step={training_context.levels_per_step} > {n_levels} levels")
        weights = tuple(getattr(training_context, 'level_weights', ()))
        if len(weights) != n_levels or any(w < 0 for w in weights) or sum(weights) <= 0:
            raise ValueError(
                f"level_weights must hold {n_levels} non-negative numbers (one per level, "
                f"not all zero), got {weights}")

    # ---- which width to train this step -------------------------------------------------

    def _select_levels(self, stage: str) -> list[int]:
        """Validation/test: every level (honest per-level numbers). Training: ONE level,
        drawn with level_weights. The draw uses an RNG seeded with (sampling_seed, step), so
        every GPU of a multi-GPU run picks the same level in the same step."""
        all_levels = list(range(self.submodel.max_level() + 1))
        if stage != 'train':
            return all_levels
        ctx = self.training_context
        rng = random.Random(int(ctx.sampling_seed) * 1_000_003 + self._level_sampling_step())
        if getattr(ctx, 'level_selection', 'weighted') == 'sandwich':
            middle = all_levels[1:-1]
            extra = rng.sample(middle, k=min(ctx.levels_per_step - 2, len(middle)))
            return sorted({all_levels[0], all_levels[-1], *extra})
        return [rng.choices(all_levels, weights=ctx.level_weights, k=1)[0]]

    # ---- the training / validation step -------------------------------------------------

    def _ta_level(self) -> int:
        lvl = getattr(self.training_context, 'ta_level', None)
        top = self.submodel.max_level()
        lvl = top if lvl is None else int(lvl)
        if not 0 <= lvl <= top:
            raise ValueError(f"ta_level={lvl} is not a level of this model (0..{top})")
        return lvl

    def _ta_scale(self) -> float:
        """ta_weight x ramp(step); 0 when the TA term is off or not yet ramped in."""
        ctx = self.training_context
        w = float(getattr(ctx, 'ta_weight', 0.0) or 0.0)
        if w == 0:
            return 0.0
        step = self._level_sampling_step()
        start, ramp = int(getattr(ctx, 'ta_start_step', 0)), int(getattr(ctx, 'ta_ramp_steps', 0))
        if step < start:
            return 0.0
        return w * (min(1.0, (step - start + 1) / ramp) if ramp > 0 else 1.0)

    def _uses_teacher(self) -> bool:
        return float(self.training_context.kd_weight) > 0

    def _step(self, batch, stage: str) -> None:
        input_ids, _ = batch
        self._reject_inplace_kd()
        ctx = self.training_context
        T = ctx.kd_temperature
        kd_weight = float(ctx.kd_weight)
        z_alpha = float(ctx.z_loss_alpha)
        vocab_size = self.submodel.config.vocab_size
        kd_type = getattr(ctx, 'kd_loss_type', 'forward')
        if kd_type not in ('forward', 'reverse'):
            raise ValueError(f"kd_loss_type must be forward|reverse, got {kd_type!r}")

        if stage == "train":
            opt = self.optimizers()
            opt.zero_grad()

        # Optional micro-batching (ctx.micro_batch_size, default None = whole batch at once):
        # the batch is cut into pieces that go through the model one after the other and their
        # gradients are summed, weighted by piece size. All pieces have the same length, so the
        # result equals the full-batch gradient. Used to run the 49,152-token step on ONE GPU.
        B = input_ids.shape[0]
        micro = getattr(ctx, 'micro_batch_size', None)
        chunks = input_ids.split(int(micro)) if micro and int(micro) < B else (input_ids,)
        levels = self._select_levels(stage)
        agg = {i: {'loss': 0.0, 'ce': 0.0, 'z': 0.0, 'kl': 0.0, 'ta': 0.0} for i in levels}
        ta_scale = self._ta_scale()
        ta_lvl = self._ta_level() if ta_scale > 0 else None
        ta_students = [i for i in levels if ta_lvl is not None and i < ta_lvl]
        T_ta = float(getattr(ctx, 'ta_temperature', 1.0))

        for chunk in chunks:
            frac = chunk.shape[0] / B
            # Teacher: one forward pass per piece, no gradients; its (temperature) softmax is
            # computed once and reused for every level of this step.
            log_t = p_t = None
            if self._uses_teacher():
                with torch.no_grad():
                    t_logits = self._teacher(chunk).logits[:, :-1].float()   # [b, S-1, V]
                    log_t = F.log_softmax(t_logits / T, dim=-1)
                    p_t = log_t.exp() if kd_type == 'forward' else None

            # TA (MatTA): the in-place TA level's distribution, no gradients (stop-gradient), one
            # extra forward pass per piece, only when a narrower level is trained this step.
            log_ta = None
            if ta_students:
                with torch.no_grad():
                    self.submodel.set_level_use(ta_lvl)
                    log_ta = F.log_softmax(self(chunk)[:, :-1].float() / T_ta, dim=-1)

            targets = chunk[:, 1:].reshape(-1)
            for i in levels:
                self.submodel.set_level_use(i)
                s = self(chunk)[:, :-1].float()                              # [b, S-1, V]

                ce_loss = F.cross_entropy(s.reshape(-1, vocab_size), targets)
                # z-loss (PaLM): keeps the log-normaliser of the logits near 0
                z_loss = torch.logsumexp(s, dim=-1).pow(2).mean()
                loss = ce_loss + z_alpha * z_loss

                kl_loss = None
                if self._uses_teacher():
                    log_s = F.log_softmax(s / T, dim=-1)
                    if kd_type == 'forward':   # KL(teacher || student), as in HydraLLM Eq. 1
                        kl_loss = (p_t * (log_t - log_s)).sum(-1).mean() * (T ** 2)
                    else:                      # KL(student || teacher), thesis variant
                        kl_loss = (log_s.exp() * (log_s - log_t)).sum(-1).mean() * (T ** 2)
                    loss = loss + kd_weight * kl_loss
                    agg[i]['kl'] = agg[i]['kl'] + frac * kl_loss.detach()

                if i in ta_students:           # MatTA L_D: KL(TA || student), TA detached
                    log_s_ta = F.log_softmax(s / T_ta, dim=-1)
                    ta_loss = (log_ta.exp() * (log_ta - log_s_ta)).sum(-1).mean() * (T_ta ** 2)
                    loss = loss + ta_scale * ta_loss
                    agg[i]['ta'] = agg[i]['ta'] + frac * ta_loss.detach()

                if stage == "train":
                    self.manual_backward(loss * frac)
                agg[i]['loss'] = agg[i]['loss'] + frac * loss.detach()
                agg[i]['ce'] = agg[i]['ce'] + frac * ce_loss.detach()
                agg[i]['z'] = agg[i]['z'] + frac * z_loss.detach()

        total_loss = 0.0
        for i in levels:
            a = agg[i]
            if self._uses_teacher():
                self.log(f"{stage}_level{i}_kl_loss", a['kl'], prog_bar=False, sync_dist=True)
            if i in ta_students:
                self.log(f"{stage}_level{i}_ta_loss", a['ta'], prog_bar=False, sync_dist=True)
            self.log(f"{stage}_level{i}_loss", a['loss'], prog_bar=False, sync_dist=True)
            self.log(f"{stage}_level{i}_ce_loss", a['ce'], prog_bar=False, sync_dist=True)
            self.log(f"{stage}_level{i}_z_loss", a['z'], prog_bar=False, sync_dist=True)
            self.log(f"{stage}_level{i}_ppl", torch.exp(a['ce']),
                     prog_bar=(stage != "train"), sync_dist=True)
            total_loss += a['loss'].clone()

        self.log(f"{stage}_loss", total_loss, prog_bar=(stage != "train"), sync_dist=True)
        if stage == "train" and float(getattr(ctx, 'ta_weight', 0.0) or 0.0) > 0:
            self.log("train_ta_scale", torch.tensor(ta_scale), prog_bar=False, sync_dist=False)

        if stage == "train":
            clip = getattr(ctx, 'gradient_clip_val', None)
            if clip:
                self.clip_gradients(opt, gradient_clip_val=clip, gradient_clip_algorithm="norm")
            opt.step()

    # ---- teacher handling: skip it entirely for the no-KD baseline ------------------------

    def _load_teacher(self):
        return super()._load_teacher() if self._uses_teacher() else None

    def _ensure_teacher(self):
        if self._uses_teacher():
            super()._ensure_teacher()

    # ---- warm start: smaller levels' output heads from the full head -----------------------

    def handle_pretrained_hf(self):
        super().handle_pretrained_hf()
        if (getattr(self.model_config, 'pretrained_hf_model', None) is not None
                and getattr(self.training_context, 'head_init', 'slice') == 'slice'):
            self._init_level_heads_from_slice()

    @torch.no_grad()
    def _init_level_heads_from_slice(self) -> int:
        """Level i's output head <- first d_i input columns of the (pretrained) full head.
        Returns the number of heads set. No-op for tied embeddings (nothing to set)."""
        layers = getattr(self.submodel.lm_head, 'layers', None)
        if layers is None or len(layers) < 2:
            return 0
        top = layers[-1].weight                       # [vocab, d_max]
        for head in layers[:-1]:
            head.weight.copy_(top[:, :head.weight.shape[1]])
        return len(layers) - 1


torch.serialization.add_safe_globals([HydraLLMTrainingContext, HydraLLMKDTrainer,
                                      utils.load_fineweb_edu_memmap])
