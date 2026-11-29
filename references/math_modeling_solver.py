import numpy as np
from scipy import stats, optimize, integrate
import math
from typing import Dict, List, Any

# [1] 확증임상 공동 일차평가변수(민감도·특이도) 표본수 및 정확 신뢰구간 하한 검증
def calc_clinical_sample_size(se_exp: float, se_goal: float, sp_exp: float, sp_goal: float, prev: float, alpha: float = 0.025, overall_power: float = 0.80, dropout: float = 0.10) -> Dict[str, Any]:
    indiv_power = math.sqrt(overall_power)  # Co-primary 검정력 보정
    z_a = stats.norm.ppf(1 - alpha)
    z_b = stats.norm.ppf(indiv_power)

    n_se = ((z_a * math.sqrt(se_goal * (1 - se_goal)) + z_b * math.sqrt(se_exp * (1 - se_exp))) / (se_exp - se_goal)) ** 2
    n_sp = ((z_a * math.sqrt(sp_goal * (1 - sp_goal)) + z_b * math.sqrt(sp_exp * (1 - sp_exp))) / (sp_exp - sp_goal)) ** 2

    n_raw = max(math.ceil(n_se) / prev, math.ceil(n_sp) / (1 - prev))
    n_total = math.ceil(n_raw / (1 - dropout))
    return {
        "n_disease_req": math.ceil(n_se),
        "n_normal_req": math.ceil(n_sp),
        "N_total_enroll": n_total,
        "target_power_each": round(indiv_power, 4),
        "overall_power": overall_power
    }

# [2] G/G/c 대기행렬(Erlang-C + Kingman 근사) 병목 시뮬레이터
def calc_ggc_waiting_time(lmbda: float, mu: float, c: int, ca2: float = 1.0, cs2: float = 1.0) -> Dict[str, Any]:
    rho = lmbda / (c * mu)
    if rho >= 1.0:
        raise ValueError(f"발산 경고: 시스템 이용률(rho={rho:.3f})이 1 이상으로 대기열이 무한 증식합니다.")
    a = lmbda / mu
    sum_terms = sum((a ** k) / math.factorial(k) for k in range(c))
    last_term = ((a ** c) / math.factorial(c)) * (1 / (1 - rho))
    p0 = 1.0 / (sum_terms + last_term)
    p_wait = last_term * p0  # Erlang-C 대기 확률
    wq_mmc = p_wait / (c * mu - lmbda)
    wq_ggc = ((ca2 + cs2) / 2.0) * wq_mmc
    return {
        "utilization_rho": round(rho, 4),
        "prob_wait": round(p_wait, 4),
        "wq_hours": round(wq_ggc, 4),
        "wq_minutes": round(wq_ggc * 60, 2)
    }

# [3] 병상 운영 및 재원일수 보존방정식 (Little의 법칙 & 주말절벽 방어)
def calc_bed_dynamics(current_beds: int, planned_adm: int, emerg_adm: int, day_ward: int, discharges: int, b_max: int = 102, target_rate: float = 0.88) -> Dict[str, Any]:
    next_beds = current_beds + planned_adm + emerg_adm + int(round(day_ward * 0.5)) - discharges
    next_beds = max(0, min(b_max, next_beds))
    target_beds = int(round(b_max * target_rate))
    deficit = max(0, target_beds - next_beds)
    return {
        "current_beds": current_beds,
        "next_beds": next_beds,
        "occupancy_rate_pct": round(next_beds / b_max * 100, 1),
        "target_beds": target_beds,
        "admission_deficit": deficit,
        "is_safe": deficit == 0
    }

# [4] 3-Bucket 시차 현금흐름 시뮬레이터 (발생주의 착시 차단)
def calc_3bucket_cashflow(rev_current: float, alpha0: float, alpha1: float, tau1_rev: float, delta1: float, alpha2: float, tau2_rev: float, delta2: float, monthly_outflow: float) -> Dict[str, Any]:
    cf_in = alpha0 * rev_current + (1 - delta1) * alpha1 * tau1_rev + (1 - delta2) * alpha2 * tau2_rev
    net_cf = cf_in - monthly_outflow
    return {
        "cash_inflow": round(cf_in, 2),
        "monthly_outflow": round(monthly_outflow, 2),
        "net_cashflow": round(net_cf, 2),
        "is_positive": net_cf >= 0
    }

if __name__ == "__main__":
    res_sample = calc_clinical_sample_size(0.95, 0.85, 0.90, 0.80, 0.15)
    print("Clinical Sample Size:", res_sample)
    res_queue = calc_ggc_waiting_time(lmbda=5.0, mu=3.0, c=2, ca2=0.8, cs2=0.6)
    print("G/G/c Queue:", res_queue)
    res_bed = calc_bed_dynamics(current_beds=75, planned_adm=10, emerg_adm=4, day_ward=4, discharges=8)
    print("Bed Dynamics:", res_bed)
