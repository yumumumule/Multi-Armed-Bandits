# Verification record

The default study was executed on 28 October 2026 (Asia/Shanghai), using Python 3.12.9, NumPy 2.2.6, and Matplotlib 3.10.3 on Windows. See the committed metadata and dependency lock file for the resolved environment.

- `python -m unittest discover -s tests -v`: **13 tests passed**.
- `python -m pip check`: no broken requirements.
- `python -m experiments.run_all`: all five experiments completed at the full configured sizes, including 300 trials per bandit setting, horizons up to 20,000, and 42 Hoeffding cells with 100,000 replications each.
- Each of the five individual `python -m experiments.<module>` commands was rerun to a separate temporary output directory. All **16 simulation CSVs reproduced byte for byte**. The derived paired-contrast CSV was checked independently against trial differences.
- The README example with seed 42, 20 trials, and a separate output directory completed successfully.
- `python -m tools.replot`: regenerated all five PNG and five PDF figures from saved CSVs. All five PNG figures were visually inspected; a concentration-plot annotation was moved above the panels to avoid covering data.
- `python -m tools.build_report --check`: all generated tables in the report and README match the saved results.
- `python -m tools.audit_results`: checked **376 checkpoint metric summaries**, every trial's final count/regret identity, all 42 exact binomial comparisons, paired uncertainty intervals, ten figure artifacts, local documentation links, and the numerical-evidence checksums.

The October study is available in Markdown. Its simulations document finite-horizon performance.

## December follow-up

The default study was rerun with the pinned dependencies after adding three diminishing exploration schedules. The follow-up used 300 trials in each of six settings, including the five-arm run through 20,000 rounds and five two-arm runs through 5,000 rounds.

- All 14 unit tests passed, including the diminishing schedule's cap and one-based decision round.
- The 18 follow-up CSVs matched byte for byte in a separate replay. The 17 baseline CSVs retained their original bytes.
- The evidence audit checked 1,300 checkpoint summaries, final pull counts and regret identities, 42 binomial tail calculations, paired contrasts, 12 figures, and 35 CSV checksums.

## Final revision

- All 15 unit tests passed. The new diagnostic test verifies that recording regret components leaves action paths unchanged and correctly attributes loss at the extreme exploration probabilities.
- In a separate replay, all 34 earlier simulation CSVs and six new mechanism CSVs matched byte for byte. The paired contrast CSV was checked against checkpoint trials.
- The evidence audit verified 1,740 checkpoint summaries, regret component identities and exploration expectations, recommendation diagnostics, 42 Hoeffding cells, 14 figure artifacts, generated LaTeX tables, and all 41 CSV checksums.
