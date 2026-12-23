# E1 seed 1237 chart contract

- Analytical question: Does the completed E1 causal-EM UNO reproduce COMSOL on the frozen unknown-structure test set, and where does it improve or degrade relative to the formal Dimension and formal SDF controls?
- Scope: one fixed seed (`1237`), 75 frozen unknown structures, with three pre-declared representative cases. No test case is used for training or checkpoint selection.
- Primary evidence: plasma-masked physical relative-L2 error for `ni`; wafer-near Bohm-flux profile relative-L2 error using 10 grid layers and 20 equal-area radial bins.
- Secondary evidence: all four predicted fields, family-stratified median/p90, paired case wins, and the 200-epoch learning history.
- Renderer and delivery: reproducible static Matplotlib; PNG for chat/inspection and SVG for conference editing.
- Palette: COMSOL black; Dimension neutral grey; formal SDF blue; E1 orange. Line style and marker shape duplicate color distinctions.
- Outputs:
  - `00_e1_unknown_structure_field_comparison`: coil geometry, COMSOL `ni`, E1 `ni`, and absolute error for three fixed cases.
  - `01_e1_bohm_profiles`: direct COMSOL/Dimension/formal-SDF/E1 Bohm-profile comparison for the same cases.
  - `02_e1_unknown75_error_distribution`: full 75-case error distributions with median and p90.
  - `03_e1_unknown_family_accuracy`: median and p90 separated by structural-change family.
  - `04_e1_paired_case_comparison`: paired per-case E1 versus each control, with the equality line and win rate.
  - `05_e1_learning_history`: train/validation losses and validation checkpoint-selection score.
- QA: common field scales within Figure 00; zero-based error axes where applicable; physical units on every axis; fixed case counts stated; exact summary CSV/JSON retained; PNGs inspected after rendering.
- Claim boundary: this is a single-seed interim evaluation. It can establish the measured E1 result for seed 1237, but it cannot establish three-seed superiority or optimization performance.
