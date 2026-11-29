import math
from itertools import combinations
import numpy as np
from scipy import stats, optimize, integrate


# [0] 민감도 표와 임계점 역산 (Step 3 공통)
def sensitivity(f, base, keys, deltas=(-0.2, -0.1, 0.1, 0.2)):
    """f(**params) -> 스칼라. 파라미터를 하나씩 흔든 (이름, 변동률, 결과) 목록."""
    rows = []
    for k in keys:
        for d in deltas:
            rows.append((k, d, f(**{**base, k: base[k] * (1 + d)})))
    return rows


def threshold(f, base, key, lo, hi, target=0.0):
    """f = target 이 되는 key 값. lo~hi 사이에서 f - target 의 부호가 바뀌어야 한다."""
    return optimize.brentq(lambda v: f(**{**base, key: v}) - target, lo, hi)


def mc_propagate(f, dists, n=5000, seed=0):
    """dists: {이름: (최소, 최빈, 최대) 또는 고정값}. 입력을 한꺼번에 흔들어 결과 분포와
    어떤 입력이 결과를 좌우하는지(순위상관, 절댓값이 클수록 영향이 크다)를 낸다."""
    rng = np.random.default_rng(seed)
    draws = {k: rng.triangular(*v, n) if isinstance(v, tuple) else np.full(n, float(v))
             for k, v in dists.items()}
    out = np.array([f(**{k: d[i] for k, d in draws.items()}) for i in range(n)])
    infl = {k: float(stats.spearmanr(draws[k], out)[0]) for k, v in dists.items() if isinstance(v, tuple)}
    return {"p5": float(np.quantile(out, 0.05)), "p50": float(np.median(out)),
            "p95": float(np.quantile(out, 0.95)), "prob_below_zero": float((out < 0).mean()),
            "influence": dict(sorted(infl.items(), key=lambda kv: -abs(kv[1])))}


def rate_and_cv2(intervals):
    """간격 표본(도착 간격 또는 소요 시간) -> (율, 변동계수 제곱)."""
    x = np.asarray(intervals, float)
    return 1 / x.mean(), x.var(ddof=1) / x.mean() ** 2


# [1] 대기행렬: Erlang-C(정확) + Allen-Cunneen(G/G/c 근사)
def queue_wait(lmbda, mu, c, ca2=1.0, cs2=1.0, wait_limit=None):
    """lmbda, mu 는 같은 시간단위(예: 건/시간). 대기시간도 그 단위로 나온다."""
    rho = lmbda / (c * mu)
    if rho >= 1.0:  # 발산: 정상상태 공식 대신 적체 증가율을 돌려준다
        return {"utilization": rho, "stable": False,
                "backlog_growth_per_unit_time": lmbda - c * mu}
    a, b = lmbda / mu, 1.0
    for k in range(1, c + 1):          # Erlang-B 점화식(서버가 많아도 넘치지 않는다)
        b = a * b / (k + a * b)
    p_wait = b / (1 - rho * (1 - b))   # Erlang-C 대기확률
    wq_mmc = p_wait / (c * mu - lmbda)
    wq = (ca2 + cs2) / 2.0 * wq_mmc
    out = {"utilization": rho, "stable": True, "prob_wait": p_wait,
           "wq_mmc": wq_mmc, "wq": wq, "lq": lmbda * wq}
    if wait_limit is not None:         # 기다린 사람의 대기시간을 지수분포로 본다(M/M/c 에서는 정확)
        out["prob_wait_over_limit"] = p_wait * math.exp(-wait_limit * p_wait / wq) if wq > 0 else 0.0
    return out


def servers_needed(lmbda, mu, wait_limit, prob=0.10, ca2=1.0, cs2=1.0, c_max=500):
    """P(대기 > wait_limit) <= prob 를 만족하는 최소 서버 수와 그때의 지표."""
    for c in range(int(lmbda / mu) + 1, c_max + 1):
        q = queue_wait(lmbda, mu, c, ca2, cs2, wait_limit)
        if q["stable"] and q["prob_wait_over_limit"] <= prob:
            return c, q
    raise ValueError("c_max 안에서 목표를 만족하는 서버 수가 없다")


def des_wait(arrive, service, c):
    """도착 시각(오름차순)과 소요 시간 배열 -> 환자별 대기시간(선착순, 서버 c대).
    실측 타임스탬프를 그대로 넣으면 분포 가정 없는 자료 기반 시뮬레이션이 된다."""
    free, wait = np.zeros(c), np.empty(len(arrive))
    for i in range(len(arrive)):
        j = free.argmin()
        start = max(arrive[i], free[j])
        wait[i], free[j] = start - arrive[i], start + service[i]
    return wait


def des_wq(lmbda, mu, c, ca2=1.0, cs2=1.0, n=200000, seed=0):
    """감마 분포로 도착·소요 시간을 만들어 근사식을 교차검증한다. 평균과 90백분위를 함께 본다."""
    rng = np.random.default_rng(seed)

    def draw(mean, cv2):
        return np.full(n, mean) if cv2 == 0 else rng.gamma(1 / cv2, mean * cv2, n)

    w = des_wait(np.cumsum(draw(1 / lmbda, ca2)), draw(1 / mu, cs2), c)[n // 10:]   # 앞 10%는 버린다
    return {"wq": float(w.mean()), "p90": float(np.quantile(w, 0.9)), "prob_wait": float((w > 0).mean())}


# [2] 병상: 재원일수 분포 기반 요일별 재원 수, 슬롯 최적화, 확률 시뮬레이션, 날짜별 보존식
def los_survival(los_samples):
    """재원일수(박) 표본 -> surv[j] = 입원 j일 뒤에도 병상을 쓰고 있을 확률(surv[0] = 1)."""
    los = np.asarray(los_samples)
    return np.array([(los > j).mean() for j in range(int(los.max()))])


def weekly_census(adm_by_weekday, surv):
    """요일별 입원 수(길이 7)와 생존곡선 -> (주기 정상상태의 요일별 평균 재원 수, 변환행렬)."""
    m = np.zeros((7, 7))
    for j, s in enumerate(surv):
        for d in range(7):
            m[d, (d - j) % 7] += s
    return m @ np.asarray(adm_by_weekday, float), m


def optimize_admission_slots(surv_plan, emerg_by_weekday, surv_emerg, b_max, slot_cap,
                             weekly_demand=None, z=1.645, smooth_weight=1.0):
    """요일별 예정입원 슬롯(정수)을 정한다. 목적: 병상-일 최대화 + 가장 비는 요일 끌어올리기.
    제약: 평균 재원 + z * 표준편차 <= b_max. 분산 = 응급 재원(포아송) + 예정 환자의 퇴원 시점 변동.
    풀고 나면 census_mc 로 병상 부족 확률을 확인하고, 높으면 z 를 올려 다시 푼다."""
    surv_plan = np.asarray(surv_plan, float)
    _, mp = weekly_census(np.zeros(7), surv_plan)
    _, vp = weekly_census(np.zeros(7), surv_plan * (1 - surv_plan))
    emerg, _ = weekly_census(emerg_by_weekday, surv_emerg)
    col, slots = np.zeros((7, 1)), np.zeros(7)
    for _ in range(2):   # 1차 해의 분산으로 여유 병상을 다시 잡아 2차로 푼다
        room = b_max - emerg - z * np.sqrt(emerg + vp @ slots)
        cons = [optimize.LinearConstraint(np.hstack([mp, col]), -np.inf, room),
                optimize.LinearConstraint(np.hstack([-mp, col + 1]), -np.inf, emerg)]   # t <= 요일별 재원
        if weekly_demand is not None:
            cons.append(optimize.LinearConstraint(np.append(np.ones(7), 0.0)[None, :], 0, weekly_demand))
        res = optimize.milp(c=-np.append(mp.sum(axis=0), smooth_weight), constraints=cons,
                            integrality=np.append(np.ones(7), 0),
                            bounds=optimize.Bounds(np.zeros(8), np.append(slot_cap, np.inf)))
        assert res.success, res.message
        slots = np.round(res.x[:7])
    census = mp @ slots + emerg
    return {"slots": slots.astype(int), "census_mean": census, "occupancy": census / b_max}


def census_mc(plan_by_weekday, surv_plan, emerg_by_weekday, surv_emerg, b_max, weeks=2000, seed=0):
    """예정입원(확정 인원) + 응급입원(포아송)의 재원 수를 모사한다.
    반환: 요일별 평균·95백분위 재원 수, 필요한 병상이 상한을 넘을 확률."""
    rng = np.random.default_rng(seed)
    burn = 7 * ((max(len(surv_plan), len(surv_emerg)) // 7) + 2)
    days = burn + 7 * weeks
    diff = np.zeros(days + max(len(surv_plan), len(surv_emerg)) + 1)
    for surv, counts in ((surv_plan, np.tile(np.asarray(plan_by_weekday, int), days // 7)),
                         (surv_emerg, rng.poisson(np.tile(emerg_by_weekday, days // 7)))):
        pmf = -np.diff(np.append(surv, 0.0))            # P(재원 = j+1박)
        day = np.repeat(np.arange(days), counts)
        los = rng.choice(len(surv), size=len(day), p=pmf / pmf.sum()) + 1
        np.add.at(diff, day, 1)
        np.subtract.at(diff, day + los, 1)
    census = np.cumsum(diff)[burn:days].reshape(-1, 7)
    return {"mean": census.mean(axis=0), "p95": np.quantile(census, 0.95, axis=0),
            "p_over": (census > b_max).mean(axis=0)}


def simulate_beds(b0, adm_plan, adm_emerg, discharges, b_max, net_transfer=None):
    """요일별 재원 수. 상한을 넘는 입원은 blocked(수용 불가)로 따로 집계한다."""
    b, census, blocked = float(b0), [], 0.0
    net_transfer = net_transfer or [0.0] * len(adm_plan)
    for a_p, a_e, x, tr in zip(adm_plan, adm_emerg, discharges, net_transfer):
        b = b - min(x, b) + tr
        admit = min(a_p + a_e, max(b_max - b, 0.0))
        blocked += (a_p + a_e) - admit
        b += admit
        census.append(b)
    return {"census": census, "occupancy": [v / b_max for v in census], "blocked": blocked}


def weekend_cliff_plan_needed(b_thu, adm_emerg_4d, discharges_4d, b_max, eta_mon):
    """월요일 아침 목표 가동률을 지키는 데 필요한 목~일 예정입원 합계."""
    need = eta_mon * b_max - b_thu - (sum(adm_emerg_4d) - sum(discharges_4d))
    return max(need, 0.0)


# [3] 3-Bucket 현금흐름 몬테카를로와 진료 믹스 최적화
def cash_breach_mc(r_mean, r_cv, alpha, tau, delta_mean, delta_sd, outflow, cash0, cash_min,
                   months=12, season=None, rho=0.0, history=None, n_sim=20000, seed=0):
    """alpha=(본인부담, 공단, 자보) 비중, tau=(공단, 자보) 입금 시차(월), delta=삭감률.
    season: 월별 계절지수 12개(평균 1), rho: 월 매출 충격의 자기상관(나쁜 달이 이어지는 정도),
    history: 직전 max(tau)개월의 실제 수익(오래된 달부터). 없으면 평균으로 채운다."""
    a0, a1, a2 = alpha
    t1, t2 = tau
    assert abs(a0 + a1 + a2 - 1) < 1e-9, "수납 비중의 합은 1이어야 한다"
    rng = np.random.default_rng(seed)
    lag = max(t1, t2)
    shock = rng.standard_normal((n_sim, months))
    for t in range(1, months):                         # AR(1): 분산을 1로 유지한다
        shock[:, t] = rho * shock[:, t - 1] + math.sqrt(1 - rho ** 2) * shock[:, t]
    s = np.resize(np.ones(12) if season is None else np.asarray(season, float), months)
    future = (r_mean * s * (1 + r_cv * shock)).clip(min=0)
    past = np.full(lag, float(r_mean)) if history is None else np.asarray(history, float)[-lag:]
    r = np.hstack([np.tile(past, (n_sim, 1)), future])
    d1 = rng.normal(delta_mean[0], delta_sd[0], (n_sim, months)).clip(0, 1)
    d2 = rng.normal(delta_mean[1], delta_sd[1], (n_sim, months)).clip(0, 1)
    inflow = (a0 * r[:, lag:]
              + (1 - d1) * a1 * r[:, lag - t1: lag - t1 + months]
              + (1 - d2) * a2 * r[:, lag - t2: lag - t2 + months])
    cash = cash0 + np.cumsum(inflow - np.asarray(outflow, float), axis=1)
    min_cash = cash.min(axis=1)
    p5 = float(np.quantile(min_cash, 0.05))
    return {"p_breach": float((min_cash < cash_min).mean()), "min_cash_p5": p5,
            "buffer_needed": max(cash_min - p5, 0.0),   # 침범 확률을 5%로 낮추는 데 필요한 추가 자금·한도
            "worst_month": int(np.bincount(cash.argmin(axis=1), minlength=months).argmax()) + 1,
            "mean_cash_in": float(inflow.mean()), "mean_accrual": float(future.mean())}


def product_mix_lp(margin, usage, capacity, demand_max):
    """공헌이익이 최대인 진료 믹스. usage[r][i] = 서비스 i 한 건이 자원 r 을 쓰는 양.
    value_of_one_more[r] = 자원 r 을 한 단위 늘려 다시 풀었을 때 늘어나는 공헌이익.
    증설·증원 한 단위의 비용이 이 값보다 크면 늘리지 않는다."""
    def solve(cap):
        res = optimize.linprog(-np.asarray(margin, float), A_ub=usage, b_ub=cap,
                               bounds=[(0, d) for d in demand_max], method="highs")
        assert res.success, res.message
        return res
    base, cap = solve(capacity), np.asarray(capacity, float)
    gain = [float(base.fun - solve(cap + np.eye(len(cap))[r]).fun) for r in range(len(cap))]
    return {"volume": base.x, "contribution": float(-base.fun),
            "value_of_one_more": np.array(gain), "unused": base.ineqlin.residual}


# [4] 샤플리 밸류, 배분 안정성, 유인 반응 균형
def shapley(players, v):
    """v: frozenset -> 연합의 가치. v(frozenset()) = 0 이 되게 정의한다. 참여자 12 이하."""
    n, phi = len(players), {}
    for i in players:
        others = [p for p in players if p != i]
        total = 0.0
        for k in range(n):
            w = math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)
            for s in combinations(others, k):
                s = frozenset(s)
                total += w * (v(s | {i}) - v(s))
        phi[i] = total
    assert abs(sum(phi.values()) - v(frozenset(players))) < 1e-9, "효율성 공리 위반"
    return phi


def shapley_mc(players, v, n_perm=20000, seed=0):
    """참여자가 많을 때 무작위 순열 표본으로 근사한다. 반환: {참여자: (추정값, 표준오차)}."""
    rng = np.random.default_rng(seed)
    contrib = np.zeros((n_perm, len(players)))
    for r in range(n_perm):
        s, prev = frozenset(), 0.0
        for i in rng.permutation(len(players)):
            s = s | {players[i]}
            cur = v(s)
            contrib[r, i], prev = cur - prev, cur
    return {p: (float(contrib[:, i].mean()), float(contrib[:, i].std(ddof=1) / math.sqrt(n_perm)))
            for i, p in enumerate(players)}


def core_violations(phi, v):
    """배분 phi 보다 따로 움직이는 편이 유리한 연합과 그 이득. 비어 있으면 배분이 안정적이다."""
    players = list(phi)
    return [(set(s), v(frozenset(s)) - sum(phi[p] for p in s))
            for k in range(1, len(players)) for s in combinations(players, k)
            if v(frozenset(s)) > sum(phi[p] for p in s) + 1e-9]


def best_response_nash(payoff, x0, bounds, iters=200, tol=1e-8):
    """payoff(i, x) -> 참여자 i 의 보수. 각자 자기 보수를 최대화하는 반응을 반복해 균형을 찾는다.
    새 보상안에서 구성원이 어떻게 움직일지(공유자원 과용 등)를 수치로 본다. 반환: (균형, 수렴 여부)."""
    x = np.array(x0, float)
    for _ in range(iters):
        x_old = x.copy()
        for i in range(len(x)):
            def neg(val, i=i):
                y = x.copy()
                y[i] = val
                return -payoff(i, y)
            x[i] = optimize.minimize_scalar(neg, bounds=bounds[i], method="bounded",
                                            options={"xatol": 1e-10}).x
        if np.abs(x - x_old).max() < tol:
            return x, True
    return x, False


# [5] 진단 성능: PPV/NPV, 순편익, 정확 신뢰구간
def ppv_npv(se, sp, prev):
    ppv = se * prev / (se * prev + (1 - sp) * (1 - prev))
    npv = sp * (1 - prev) / ((1 - se) * prev + sp * (1 - prev))
    return ppv, npv


def net_benefit(se, sp, prev, pt):
    """임계확률 pt 에서 모델, 전원 양성 처리, 전원 음성 처리(0)의 순편익."""
    w = pt / (1 - pt)
    model = se * prev - (1 - sp) * (1 - prev) * w
    treat_all = prev - (1 - prev) * w
    return {"model": model, "treat_all": treat_all, "useful": model > max(treat_all, 0.0)}


def clopper_pearson(k, n, conf=0.95):
    """정확 양측 신뢰구간. 단측 alpha=0.025 하한은 conf=0.95 의 하한과 같다."""
    a = (1 - conf) / 2
    lo = stats.beta.ppf(a, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(1 - a, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


# [6] 확증임상 표본수: 정규근사 -> 정확 이항검정 -> 임상 전체 성공 확률로 등록 인원 확정
def n_normal_approx(p0, p1, alpha, power):
    za, zb = stats.norm.ppf(1 - alpha), stats.norm.ppf(power)
    return math.ceil(((za * math.sqrt(p0 * (1 - p0)) + zb * math.sqrt(p1 * (1 - p1))) / (p1 - p0)) ** 2)


def exact_power(n, p0, p1, alpha):
    """기각역: Clopper-Pearson 단측 하한 > p0  <=>  P(X >= k | p0) <= alpha."""
    k = int(stats.binom.isf(alpha, n, p0)) + 1
    return float(stats.binom.sf(k - 1, n, p1)), k   # (정확 검정력, 합격에 필요한 최소 정답 수)


def n_exact(p0, p1, alpha, power, window=15):
    """이후 window 구간 내내 목표 검정력을 유지하는 최소 n (톱니 현상 방어)."""
    n = max(10, int(0.7 * n_normal_approx(p0, p1, alpha, power)))
    while not all(exact_power(m, p0, p1, alpha)[0] >= power for m in range(n, n + window)):
        n += 1
    return n


def trial_success_prob(n_enroll, prev, se_true, sp_true, se_goal, sp_goal, alpha=0.025, dropout=0.10):
    """연속 등록 임상이 성공할 확률(정확 계산). 탈락, 환자 수의 우연 변동, Clopper-Pearson 판정을
    모두 반영한다. 참 성능을 기대보다 낮춰 넣으면 기대가 빗나갔을 때의 성공 확률을 볼 수 있다."""
    m = np.arange(n_enroll + 1)

    def power(p0, p1):                               # 평가 인원이 m 명일 때의 정확 검정력
        return stats.binom.sf(stats.binom.isf(alpha, m, p0), m, p1)

    pw_se, pw_sp = power(se_goal, se_true), power(sp_goal, sp_true)
    q_d = (1 - dropout) * prev                       # 등록자가 평가 가능한 환자일 확률
    q_h = (1 - dropout) * (1 - prev) / (1 - q_d)     # 그 밖의 등록자가 평가 가능한 정상인일 확률
    lo, hi = int(stats.binom.ppf(1e-10, n_enroll, q_d)), int(stats.binom.isf(1e-10, n_enroll, q_d))
    total = 0.0
    for d in range(lo, hi + 1):
        rest = n_enroll - d
        total += (stats.binom.pmf(d, n_enroll, q_d) * pw_se[d]
                  * (stats.binom.pmf(m[:rest + 1], rest, q_h) @ pw_sp[:rest + 1]))
    return float(total)


def clinical_sample_size(se_goal, se_exp, sp_goal, sp_exp, prev, alpha=0.025,
                         overall_power=0.80, dropout=0.10):
    """할당 등록: 군별 정확 표본수(공동 일차평가변수이므로 개별 검정력을 제곱근으로 올림).
    연속 등록: 임상 전체의 성공 확률이 목표 이상이 되는 최소 등록 인원."""
    indiv = math.sqrt(overall_power)
    n_dis, n_norm = n_exact(se_goal, se_exp, alpha, indiv), n_exact(sp_goal, sp_exp, alpha, indiv)

    def ok(n):
        return trial_success_prob(n, prev, se_exp, sp_exp, se_goal, sp_goal, alpha, dropout) >= overall_power

    lo, hi = 1, 64
    while not ok(hi):
        lo, hi = hi, hi * 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if ok(mid) else (mid, hi)
    while not all(ok(n) for n in range(hi, hi + 10)):   # 남은 톱니 방어
        hi += 1
    return {"n_disease": n_dis, "n_normal": n_norm,
            "N_enroll_quota": math.ceil((n_dis + n_norm) / (1 - dropout)),   # 할당 등록
            "N_enroll_consecutive": hi,                                      # 연속 등록
            "success_prob": trial_success_prob(hi, prev, se_exp, sp_exp, se_goal, sp_goal, alpha, dropout)}


# [7] ODE: 평형점, 야코비안 고유값, 강성 적분, 지연, 파라미터 적합
def equilibrium_and_stability(f, x_guess, eps=1e-6):
    """f(t, x) -> dx/dt. 평형점과 야코비안 고유값으로 국소 안정성을 판정한다."""
    x_star = optimize.fsolve(lambda x: f(0.0, x), x_guess, xtol=1e-12)
    n = len(x_star)
    jac = np.zeros((n, n))
    for j in range(n):
        h = eps * max(1.0, abs(x_star[j]))
        up, dn = x_star.copy(), x_star.copy()
        up[j] += h
        dn[j] -= h
        jac[:, j] = (np.array(f(0.0, up)) - np.array(f(0.0, dn))) / (2 * h)
    eig = np.linalg.eigvals(jac)
    return {"x_star": x_star, "eigenvalues": eig, "stable": bool(eig.real.max() < 0)}


def integrate_stiff(f, y0, t_end, n_points=2000):
    sol = integrate.solve_ivp(f, (0, t_end), y0, method="Radau", rtol=1e-8, atol=1e-10,
                              t_eval=np.linspace(0, t_end, n_points))
    assert sol.success, sol.message
    assert sol.y.min() > -1e-8, f"비음수 조건 위반(min={sol.y.min():.3e}): y = ln x 로 다시 정식화한다"
    return sol


def critical_delay(a, b):
    """선형화한 지연 되먹임 dx/dt = -a x - b x(t - tau) 가 진동을 시작하는 지연(Hopf 임계값).
    a: 자체 소멸률, b: 평형점에서의 지연 되먹임 세기(-dg/dx_지연). b <= a 면 지연이 길어도 안정."""
    return math.inf if b <= a else math.acos(-a / b) / math.sqrt(b * b - a * a)


def dde_solve(g, tau, x0, t_end, steps_per_tau=200, nonneg=True):
    """dx/dt = g(x(t), x(t - tau)), t <= 0 에서는 x = x0. 고정 간격 Heun 법(구간별 적분).
    steps_per_tau 를 두 배로 늘려도 결과가 유지되는지 확인한다. 반환: (t, x)."""
    h, n = tau / steps_per_tau, int(round(t_end / tau * steps_per_tau))
    x = np.empty((n + 1,) + np.shape(x0))
    x[0] = x0
    for i in range(n):
        lag0 = x[i - steps_per_tau] if i >= steps_per_tau else x0
        lag1 = x[i + 1 - steps_per_tau] if i + 1 >= steps_per_tau else x0
        k1 = np.asarray(g(x[i], lag0))
        k2 = np.asarray(g(x[i] + h * k1, lag1))
        x[i + 1] = x[i] + h * (k1 + k2) / 2
    assert not nonneg or x.min() > -1e-8, f"비음수 조건 위반(min={x.min():.3e})"
    return np.arange(n + 1) * h, x


def fit_ode(make_f, t_obs, y_obs, p0, y0, obs_index=0, bounds=(0, np.inf)):
    """make_f(params) -> f(t, y). 관측 시계열에 최소제곱 적합한다.
    rel_stderr(표준오차/추정값)가 1 을 넘는 파라미터는 이 자료로 식별되지 않는 것이다."""
    def resid(p):
        sol = integrate.solve_ivp(make_f(p), (t_obs[0], t_obs[-1]), y0, method="Radau",
                                  t_eval=t_obs, rtol=1e-10, atol=1e-12)
        return sol.y[obs_index] - y_obs
    res = optimize.least_squares(resid, p0, bounds=bounds, diff_step=1e-4)  # 적분 오차보다 큰 차분 간격
    s2 = (res.fun @ res.fun) / max(len(y_obs) - len(p0), 1)
    try:
        stderr = np.sqrt(np.abs(np.diag(np.linalg.inv(res.jac.T @ res.jac) * s2)))
    except np.linalg.LinAlgError:
        stderr = np.full(len(res.x), np.inf)
    return {"params": res.x, "stderr": stderr, "rel_stderr": stderr / np.abs(res.x),
            "rmse": float(np.sqrt(np.mean(res.fun ** 2)))}
