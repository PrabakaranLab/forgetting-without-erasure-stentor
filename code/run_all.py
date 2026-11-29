"""Run every analysis in order and check outputs against the supplied tables.
Usage (from code/):  python run_all.py            # everything except the slow fits and raw Eckert sweeps
                     python run_all.py --full     # also re-run the Eckert sweeps (slow)
"""
import os, sys, subprocess, time
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
os.makedirs("../results/logs", exist_ok=True)
steps = [["eckert_run.py", "CIFF"], ["eckert_run.py", "CNF"]]
if "--full" in sys.argv: steps += [["eckert_sweep.py", "200"], ["eckert_mu1.py"]]
steps += [[s] for s in ["eckert_summary.py", "corrections_code.py", "values.py", "extinction.py", "figS1_extinction.py",
    "fig1_memory_models.py", "table_s2_fit_results.py", "validation_and_divergence.py", "fig3_switching_fit.py",
    "fig4_capacity_keys.py", "make_matched_savings.py", "make_pooled_sessions.py", "make_pooled_keys.py",
    "make_pooled_exhaustion.py", "fig6_division.py", "make_division_generations.py", "make_division_localization.py",
    "make_division_exhaustion.py", "stentor_roeselii_data_test.py"]]
for st in steps:
    t0 = time.time()
    log = "../results/logs/%s.log" % ("_".join(st).replace(".py", "").lower() if st[0] == "eckert_run.py" else st[0][:-3])
    if st[0] == "eckert_run.py": log = "../results/logs/%s.log" % st[1].lower()
    if st[0] == "stentor_roeselii_data_test.py" and not os.path.exists("../data/raw/Dexter_2019_DataS1.xlsx"):
        print("skip", st[0], "(raw spreadsheets missing)"); continue
    r = subprocess.run([sys.executable] + st, capture_output=True, text=True)
    with open(log, "w") as fh:
        fh.write(r.stdout + r.stderr)
    print("%-32s exit %d  %5.0f s" % (" ".join(st), r.returncode, time.time() - t0), flush=True)
checks = {"eckert_sweep_mu1": "eckert_sweep_mu1.csv", "decay_rate_check": "decay_rate_check.csv",
          "key_sweep": "sweeps/key_sweep.csv", "long_sweep": "sweeps/long_sweep.csv", "fit_results": "fit_results.csv"}
for n in ["theorem2_degenerate_rates", "sweep_all_delays_counts", "hierarchy_v2_summary", "hierarchy_gamma_shape_sweep",
          "division_share_curve", "extinction_results", "matched_savings", "pooled_sessions", "pooled_keys", "pooled_exhaustion",
          "division_generations", "division_localization", "division_exhaustion", "hazard_pulsed", "hazard_continuous",
          "rsif_gate_fit", "dexter2019_pulse_responses", "dexter2019_organisms"]:
    checks[n] = n + ".csv"
print("\nOutput checks against ../data:")
for n, ref in checks.items():
    try:
        pd.testing.assert_frame_equal(pd.read_csv(f"../results/{n}.csv"), pd.read_csv(f"../data/{ref}"), check_dtype=False, rtol=1e-6)
        print("  %-28s identical" % n)
    except FileNotFoundError: print("  %-28s not produced" % n)
    except AssertionError as e: print("  %-28s DIFFERS: %s" % (n, str(e).splitlines()[0][:120]))
