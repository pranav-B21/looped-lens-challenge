# 2026-12-01, Claude: j-lens

This branch (`idea/j-lens`, worktree `.claude/worktrees/j-lens`) explores **Stages 0 and 1 (NDIF gradient smoke test, J-lens at all 48 visits)** of
`agents/neuron-basis.md`. It starts from `idea/neuron-basis` @ 41ec9d4.
Shared notes change on `idea/neuron-basis`; this log records only this family's work.
Sub-ideas get their own branches named `idea/j-lens/<idea>`.

## Status

Set up only. Nothing built or measured yet.

## First step

Stage 0: a backward from `final_input` to one visit's output inside `tracer.iter[2]` on 2–4 prompts. Measure gradient sanity, memory and runtime per backward against the 120 min/hour budget, then choose the full or low-rank J. Read `github.com/anthropics/jacobian-lens` first and settle the target-layer question.
