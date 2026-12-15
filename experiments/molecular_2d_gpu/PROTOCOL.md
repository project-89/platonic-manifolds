# M2D-I4 scale pilot · Qwen2.5 base checkpoints

**HYPOTHESIS** · A larger model within one family may distinguish
2D donors more reliably than its smaller siblings. Check recognition
in state space and the model's actual answer preference separately.

**PRELIMINARY / EXPLORATORY** · These 21 matched triples have been
examined before. I4's post hoc all-role endpoint motivated this assay.
This is a portability and scaling pilot. It cannot confirm transfer on
fresh compounds or isolate the causal effect of parameter count. Data
from the ChEMBL Database via the I4 panel. The three-way test covers
drug names. It omits the five mechanism sets.

## Freeze the inputs

Use [I4](../molecular_2d_triples/PROTOCOL.md)'s 63 drugs, 768 fit rows,
Qwen tokenizer and 256D chart throughout. Serialize 831 six-slot prompts,
the anonymous host, answer token IDs, lengths, source coordinates and
the I4 shuffle and unrelated donor controls. Check exact equality against
I4 states and geometry when applying the portable projection to the old
reference and query states. Do not ship old logits, model weights, old
target states, full datasets, credentials or the source checkout.

The live 100k × 512D insertion includes eight CLR updates and uses the
recorded I4 queries. The fixed-edge and ECFP4 routes are controls. The
ZeroNN route uses the 1,024D name atlas on the reference side. Its matched
Gaussian bridge uses the same molecular queries. The privileged spelling
and actual-name controls receive held-out names. Predictions from molecules
use no held-out text. Only the target PCA, radius and final Procrustes
rotations are re-estimated per recipient, exclusively on fit rows.

## One family, one site rule

Use pinned base checkpoints in models.json. The pilot set is 0.5, 1.5,
3 and 7 billion nominal parameters. Include 14 or 32 only as separately
identified extensions with sufficient memory. Run 1.5 first as the
bridge to I4. No quantization, gradients, prompt search or layer search.
Use BF16 throughout the frozen decoder, FP32 log probabilities and
FP64 chart algebra. Inject after floor((layers + 2)/4) blocks in the
six-token span that follows the prefix. The final vocabulary projection
uses the recipient's own head. Retain all 22 arms including 20 state
maps and two decoder-only baselines. Check native identity, causal
prefix, patch localization, shared rows and likelihood finiteness.

## Descriptive endpoints

Give each drug one turn in the donor role. Which of three candidates has
the highest centered native-state cosine, highest mean teacher-forced
log probability per token, or largest increase over the anonymous host?
Split top ties within 1e−10 for cosines and 1e−6 for log probabilities.
No end token is scored. The uniform reference is one third. Keep the 21
triples intact in 10,000 paired percentile resamples, seed 891584. Report
each route against its own shuffled targets and unrelated donor. Compare
live with fixed and ECFP4, and ZeroNN with Gaussian. Estimate the largest
minus smallest direct live change and the change in its advantage over
unrelated donors. Declare the completed size range and any skipped or
failed checkpoints. No significance gate, model selection or monotonicity
claim. Architecture, pretraining, and tokenizer-independent capacity may
all vary. No mechanism, clinical or isomorphism claim is supported.

## Portability checks

First verify the 1.5B checkpoint locally against I4 on unchanged inputs.
Record differences in predicted state scores, native states and per-token
probabilities. Across MLX and PyTorch, BF16 kernels and low-margin
rankings can differ. Never mix scores from those two implementations in
one size comparison. Run every size on the same PyTorch device type and
precision. Preserve raw tables and runtimes per checkpoint. Reject any
failed causal checks or model, token or bundle mismatch.
