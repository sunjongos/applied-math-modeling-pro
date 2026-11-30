#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_applied_math_modeling.py — Unit & Adversarial Trap Test Suite for applied-math-modeling-pro v2.0
=====================================================================================================
Verifies all 6 mathematical domains, INSA 3-Layer Immune Gates, and strict numerical accuracy.
"""
from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

SKILL_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SKILL_ROOT / "references"))

import math_modeling_solver as solver


class TestAppliedMathModelingProV2(unittest.TestCase):
    def test_01_sqlite_ontology_initialization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test_math_ontology.db"
            conn = solver.init_ontology_db(db_path)
            cur = conn.cursor()
            cur.execute("SELECT COUNT(*) FROM math_ontology_nodes")
            self.assertEqual(cur.fetchone()[0], 6)
            cur.execute("SELECT COUNT(*) FROM math_tacit_axioms")
            self.assertEqual(cur.fetchone()[0], 5)
            conn.close()

    def test_02_hosp01_bed_conservation_and_cannibalization_trap(self) -> None:
        res = solver.calc_bed_dynamics(
            current_beds=80, planned_adm=10, emerg_adm=4, day_ward=4,
            discharges=6, b_max=102, target_rate=0.88, premature_discharge_pull=5
        )
        self.assertEqual(res["next_beds"], 85)
        self.assertFalse(res["is_safe"])
        self.assertTrue(any("LAYER3-CANNIBALIZATION" in f for f in res["immune_flags"]))

        # Overflow trap
        over = solver.calc_bed_dynamics(98, 10, 5, 2, 3, b_max=102)
        self.assertEqual(over["next_beds"], 102)
        self.assertGreater(over["overflow_beds"], 0)
        self.assertTrue(any("LAYER1-CAP-OVERFLOW" in f for f in over["immune_flags"]))

    def test_03_hosp02_ggc_queuing_and_divergence_trap(self) -> None:
        # Divergence trap: rho >= 1.0 must raise Layer 1 error
        with self.assertRaises(ValueError) as ctx:
            solver.calc_ggc_waiting_time(lmbda=6.5, mu=3.0, c=2)
        self.assertIn("LAYER1-DIVERGENCE", str(ctx.exception))

        # High variance bottleneck detection
        q = solver.calc_ggc_waiting_time(lmbda=4.8, mu=3.0, c=2, ca2=1.6, cs2=1.4)
        self.assertAlmostEqual(q["utilization_rho"], 0.80, places=4)
        self.assertAlmostEqual(q["wq_minutes_after_50pct_variance_cut"], q["wq_minutes"] * 0.5, places=1)
        self.assertTrue(any("LAYER2-VARIANCE-BOTTLENECK" in f for f in q["immune_flags"]))

    def test_04_hosp03_accrual_illusion_and_scissors_effect(self) -> None:
        # High current revenue (20.0) vs low lagged collections (10.0) -> Accrual profit > 0 but Cashflow < 0
        cf = solver.calc_3bucket_cashflow(
            rev_current=20.0, alpha0=0.20, alpha1=0.60, tau1_rev=11.0, delta1=0.05,
            alpha2=0.20, tau2_rev=10.0, delta2=0.10, monthly_outflow=14.0,
            initial_cash=42.5, cash_min_threshold=42.0
        )
        self.assertGreater(cf["accrual_net_profit"], 0)
        self.assertLess(cf["net_cashflow"], 0)
        self.assertTrue(cf["accrual_illusion_detected"])
        self.assertTrue(any("LAYER2-ACCRUAL-ILLUSION" in f for f in cf["immune_flags"]))

        # Scissors effect test
        sc = solver.calc_hire_scissors_effect(
            price_per_case=2.5, var_cost_per_case=1.0, delta_staff_fixed_cost=30.0,
            expected_delta_cases=25.0, cannibalized_existing_cases=8.0
        )
        self.assertFalse(sc["passes_scissors_gate"])

    def test_05_hosp04_shapley_value_and_principal_agent(self) -> None:
        sh = solver.calc_shapley_value(
            players=["A", "B", "C"],
            characteristic_func={
                ("A",): 10.0, ("B",): 20.0, ("C",): 30.0,
                ("A", "B"): 40.0, ("A", "C"): 50.0, ("B", "C"): 60.0,
                ("A", "B", "C"): 90.0,
            },
        )
        self.assertTrue(sh["efficiency_verified"])
        self.assertTrue(sh["individual_rationality_ir_verified"])
        self.assertAlmostEqual(sum(sh["shapley_allocations"].values()), 90.0, places=3)

        pa = solver.calc_principal_agent_linear_contract(
            revenue_per_effort=1.0, cost_curvature_c=0.5,
            agent_risk_aversion_r=2.0, output_variance_sigma2=1.0, reservation_utility_u0=1.0
        )
        self.assertAlmostEqual(pa["optimal_commission_beta"], 0.5, places=4)
        self.assertTrue(pa["ic_ir_satisfied"])

    def test_06_bio01_coprimary_sample_size_and_base_rate_illusion(self) -> None:
        ss = solver.calc_clinical_sample_size(0.95, 0.85, 0.90, 0.80, prev=0.15, overall_power=0.80)
        self.assertAlmostEqual(ss["target_power_each"], math.sqrt(0.80), places=4)
        self.assertGreater(ss["N_total_enroll"], ss["naive_underpowered_N_rejected"])

        dca = solver.calc_bayesian_predictive_values_and_dca(
            se=0.90, sp=0.90, prevalence_pi=0.02, threshold_pt=0.10, reference_tertiary_pi=0.25
        )
        self.assertLess(dca["ppv"], 0.20)
        self.assertTrue(any("LAYER2-BASE-RATE-ILLUSION" in f for f in dca["immune_flags"]))

        ci = solver.calc_clopper_pearson_ci(95, 100, alpha=0.025)
        self.assertGreater(ci["ci_lower_exact"], 0.88)

    def test_07_bio02_poiseuille_4th_power_and_hill_ode_stability(self) -> None:
        flow = solver.calc_poiseuille_microvascular_flow(
            radius_um=40.0, delta_p_mmhg=20.0, viscosity_cp=3.0, length_mm=4.0, radius_change_pct=-10.0
        )
        # (0.9)^4 = 0.6561 -> -34.39% drop
        self.assertAlmostEqual(flow["flow_change_pct"], -34.39, places=2)

        ode = solver.solve_hill_feedback_ode()
        self.assertTrue(ode["is_asymptotically_stable"])
        self.assertTrue(ode["non_negativity_preserved"])
        self.assertTrue(ode["solver_converged"])


if __name__ == "__main__":
    unittest.main()
