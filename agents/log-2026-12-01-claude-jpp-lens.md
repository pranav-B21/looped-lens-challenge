# 2026-12-01, Claude: jpp-lens

This branch (`idea/jpp-lens`, worktree `.claude/worktrees/jpp-lens`) explores **Stage 3 (J++: Jacobian filtering and readout filtering)** of
`agents/neuron-basis.md`. It starts from `idea/neuron-basis` @ 41ec9d4.
Shared notes change on `idea/neuron-basis`; this log records only this family's work.
Sub-ideas get their own branches named `idea/jpp-lens/<idea>`.

## Status

Set up only. Nothing built or measured yet.

## First step

Read `github.com/safety-research/jpp_lens` and recover the combination equations (2a–2c). Meanwhile, collect states at the candidate visits and fit the per-visit k-means (E = 8, PCA-64), which needs no gradients. Merge `idea/r-lens` once its rules land.
