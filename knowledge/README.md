# ToMA Knowledge Base

Everything another Claude (or engineer) needs to understand and port the ToMA mechanism to a new project.

## Files

| File | What it covers |
|------|---------------|
| `01_overview.md` | High-level summary — what ToMA does, why it works, measured results |
| `02_math.md` | Full mathematical derivation — facility location, merge matrix, unmerge approximation, locality optimization |
| `03_code_tour.md` | Code architecture walkthrough — every file, every key function, data flow diagram |
| `04_porting_guide.md` | Step-by-step guide for applying ToMA to a new model — decisions, pitfalls, checklist |
| `05_core_code.py` | Self-contained reference implementation — all core algorithms extracted from Flux-specific code, runnable smoke test at bottom |
| `06_adaptive_ratio.md` | The adaptive branch extension — dynamic ratio that varies by timestep and layer depth |

## Quick Start for Porting

1. Read `01_overview.md` (5 min) — understand what you're building
2. Read `02_math.md` (10 min) — understand the math before touching code
3. Run `05_core_code.py` (1 min) — verify the algorithms work standalone
4. Read `04_porting_guide.md` — make the key design decisions for your architecture
5. Use `03_code_tour.md` as reference when reading the full Flux implementation

## One-Paragraph Summary

ToMA reduces transformer compute during diffusion inference by merging redundant image tokens into a smaller representative set before attention, then restoring the full sequence after. Token selection uses greedy facility location (a submodular algorithm with provable quality guarantees). Merging and unmerging are implemented as plain matrix multiplications (`A @ x` and `Aᵀ @ x`), making them compatible with FlashAttention and other GPU-optimized kernels. The merge matrix `A` is built via column-softmax attention between destination tokens (query) and all tokens (key). Locality is exploited by operating within spatial tiles rather than globally, reducing cost by O(1/k²). Results are cached across denoising steps to amortize the facility location cost.
