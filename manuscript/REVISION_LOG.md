# Complete manuscript revision — December 2, 2026

This is a full revised manuscript reconstructed from the supplied eight-page PDF, not a companion memo. The original PDF remains unchanged. The editable source is `revised_manuscript.tex`; upload that file to Overleaf and select it as the main document. It uses standard LaTeX packages and an embedded bibliography, so no separate `.bib` file is needed.

The delivered PDF was rendered separately from the same manuscript source and visually checked. A local LaTeX compilation could not be completed because the installed compiler was unavailable in this environment. Overleaf pagination and typography will differ. The PDF uses image-rendered mathematics; the LaTeX file retains editable mathematical source.

## Preservation inventory

| Original material | Revised treatment |
| --- | --- |
| Title and research problem | Retained; marked as a revised manuscript. No authorship was invented. |
| Abstract, introduction, contributions, related work | Rewritten for clarity and corrected scope; retained the original subject and comparisons. |
| Model equations (1) and (2) | Retained, with independence, known-noise, and nondegeneracy assumptions stated explicitly. |
| Results 1–6 | Retained the original sequence, lower-bound constants, and proof arguments; corrected edge cases and explanatory claims. |
| Question 7 | Retained the operator-norm question, specifying the noisy Gaussian setting and distinguishing direct observation. |
| Conjecture 8 | Retained as a conjecture about a suitably constrained reweighted estimator; corrected its saturation cap and identified the estimator covered by the separate upper theorem. |
| Remark 9 | Retained its reported Monte Carlo check: p=9, n=3, 200,000 draws, 0.12881 versus 0.12879. |
| Table 1 | Updated the rate comparison to include the team's Gaussian moment upper bound. Separated expected risk from an in-probability scale and avoided pairing bounds under different design assumptions. |
| Table 2 | Preserved all four original numerical rows and missing-value entries. |
| Table 3 | Preserved all fourteen original numerical rows, including errors, budgets, and normalized errors. |
| References 1–14 | Preserved all fourteen original works and their ordering. Cleaned bibliographic metadata and specified the cited Jin et al. arXiv version. |
| Appendix A | Preserved every original proof, with the corrections below. |
| Appendix B | Preserved simulation description and reported uncertainty, adding computational qualifications and a repository link. |
| New Appendix C | Incorporated and credited the team's existing Gaussian moment upper-bound argument, as Theorem 10 with proof. |

Preservation means retention of scholarly content and provenance, not verbatim retention of mistakes or the original layout. All material mathematical changes are listed below.

## William's comments and editorial updates

| Comment or issue | Action and status |
| --- | --- |
| Make the abstract understandable before introducing technical machinery | Rewritten around the statistical problem, principal bounds, and implications. Addressed. |
| Introduce the model and its connection to generalized ridge regression | Added the coefficient scaling and covariance role, then stated the complete observation model before the loss and proof tools. Addressed. |
| Identify the previous theorem and explain its assumptions | Cited Jin et al., arXiv:2403.19720v1, Theorem 3.1 and Assumption 3.1.1. Explained the nonvanishing fraction of sufficiently sampled tasks and the distinction between O_P and expected squared error. Addressed for that version. |
| Consolidate contributions and distinguish upper and lower results | Three contribution paragraphs distinguish lower bounds, the existing Gaussian moment upper bound, and numerical evidence. Addressed. |
| Explain rotation invariance | Clarified that it concerns random row spaces, not isotropy of the unknown covariance. Addressed. |
| Give standard tools and explain their roles | Added unnumbered Gaussian-divergence, Gilbert–Varshamov, and Fano statements without renumbering results 1–9. Addressed. |
| Broaden related work to about forty papers | Organized the literature by model and observation mechanism, retained all fourteen original references, and added two directly relevant compressed-covariance papers. The requested forty-paper review is not complete. |
| Include reproducible code | Added the repository, validation branch, commands, and a distinction between new validation checks and original table values. Addressed as documentation; a full rerun of all original rows remains outstanding. |

## Mathematical corrections and qualifications

1. **Visibility equality:** one full-rank task does not imply average visibility equals one. Every full-rank task is sufficient; the general equality condition requires a common preserved direction. Included a two-task counterexample.
2. **Degenerate cases:** explicitly handled zero visibility and zero design at positive noise; stated the full-row-rank condition needed for nondegenerate zero-noise response laws.
3. **Random-projection endpoint:** treated n=p directly instead of invoking a beta law with a zero parameter.
4. **Fano proof:** used the correct inequality relating divergence to the logarithm of packing cardinality. Retained the original 2^-14 constant and packing construction.
5. **Saturation:** replaced the conjectured dimension-free upper cap with an order-p cap for unnormalized squared Frobenius loss. The original constant-cap lower bound does not match this global cap; the revision claims matching dependence only in the small-risk regime.
6. **Consistency:** replaced fixed order inequalities with the ratios tending to zero. The incorporated Gaussian upper theorem supplies sufficiency under its additional design assumptions.
7. **Direct observation:** clarified that n=p alone is insufficient when observation noise is positive. Exact recovery of latent coefficients requires noiseless, full-column-rank designs.
8. **Operator loss:** kept expected squared operator risk separate from a squared O_P guarantee. A Frobenius theorem does not establish all operator-norm claims.
9. **Fisher benchmark:** specified a Frobenius-orthonormal symmetric basis. The inverse-information trace is a local unbiased benchmark, not a general minimax lower bound for biased estimators.
10. **Least squares:** restored the model's 1/p normalization in the design operator and explained the n=1 skew-symmetric null space in redundant p² coordinates. Recommended a rank-aware solve or symmetric coordinates.
11. **Empirical scope:** retained original numerical values and uncertainty claims as source-reported evidence. Did not present them as newly regenerated results or as a uniform theorem.
12. **Prior team work:** incorporated the Gaussian moment estimator and proof from `gaussian_moments_theory.md`. This is an integration of existing work, not a claim that this revision originated it. Stronger lower bounds and other repository extensions were not silently substituted into the original theorem.
13. **Bibliography:** removed malformed publisher metadata for Cover–Thomas, identified V. Zaiats as translator of Tsybakov, fixed the Jin arXiv version for theorem attribution, and added Azizyan–Krishnamurthy–Singh and Pourkamali-Anaraki as references 15–16.

## Checks and remaining work

- Checked all delivered PDF pages for readable text, equations, tables, and references; repaired overlapping inline mathematics.
- Checked that LaTeX references resolve to declared labels and all citations map to bibliography entries; preserved the fourteen original reference keys.
- Checked the complete fourteen-row Table 3 and the four-row Table 2 against the source values.
- The earlier validation contribution passed eleven unit tests (six new and five existing). Those tests validate computational identities, not every theorem or original experiment.
- The roughly forty-reference review, a proof for the reweighted estimator, a full independent rerun of original tables, and final mathematical review by the research team remain open.
- This is a complete revised draft for team review, not a claim of publication acceptance or completion of every research direction.

## Provenance

Original: `Minimax_Rates_for_Hyper_covariance_Estimation_from_Underdetermined_Tasks.pdf`, supplied by Ava Hsueh, dated December 2, 2026.

Repository: https://github.com/avahsueh1/hyper-covariance-minimax-rates

Team material inspected on main at `6b63ea0f7a55c8b7be92c2e852ef2978e4e33128`; prior validation contribution on `codex/manuscript-validation` at `6005b35cb7e293c9e14e66fd00b74d3fc6e1c507`. The original Overleaf project was not supplied, so this source reconstructs the paper from the PDF rather than editing its original LaTeX files.
