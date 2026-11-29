---
name: applied-math-modeling-pro
description: 병원 경영 최적화(병상·대기행렬·손익·보상 설계) 및 의료 바이오 AI(임상 표본수·베이지안 진단·생체 동역학 ODE) 전용 Tier 3 신경-기호(INSA) 수리모델링 스킬. 데이터에서 문제의 본질을 정의하고 기호 정식화 및 Python 결정론적 솔버 검증을 거쳐 실행 가능한 의사결정 솔루션을 도출할 때 사용한다.
version: 1.0.0
tier: 3 (Neuro-Symbolic Architecture)
---

# Applied Math Modeling Pro (`applied-math-modeling-pro`)

## 1. 핵심 철학 및 작동 원칙 (Core Philosophy)
1. **인과적 투명성 우선:** 블랙박스식 추측이나 직관적 어림짐작을 배제하고, 의사결정자가 원인과 결과를 명확히 추적·집행할 수 있는 응용수학(운용과학, 생물통계학, 수리생물학) 지배방정식을 수립한다.
2. **암산 금지 원칙 (Zero Mental Math):** 모든 방정식 풀이, 최적화, 확률 분포 적분, 민감도 분석은 반드시 Python(`numpy`, `scipy`, `sympy`, `statsmodels`) 결정론적 코드로 연산·검증한다.
3. **현장 제약조건 반영:** 이론적 최적해에 머물지 않고 병상 상한, 심평원·자보 현금 입금 시차, 식약처(MFDS) 확증임상 통계 기준, 물리·생리학적 비음수(Non-negativity) 조건을 강제한다.

---

## 2. 5단계 수리모델링 표준 파이프라인 (5-Step Pipeline)

수리모델링 요청 시 반드시 아래 5단계를 순차적으로 수행하여 출력한다.

### Step 1. 문제의 본질 및 병목 정의 (Essence & Bottleneck Framing)
* 현상(데이터) 이면의 근본 원인을 파악하고 핵심 의사결정 변수(Decision Variables), 외생 파라미터(Parameters), 목적함수(Objective Function)를 정의한다.

### Step 2. 기호 정식화 (Symbolic Formulation)
* 변수 기호와 단위를 명시하고 지배방정식(Governing Equations)과 부등식 제약조건(Constraints)을 LaTeX 수식으로 투명하게 정립한다.

### Step 3. 결정론적 수치 풀이 및 민감도 분석 (Python Solver & Sensitivity)
* Python 솔버 코드를 작성·실행하여 정확해를 도출하고, 핵심 파라미터 변동($\pm 10\% \sim 20\%$)에 따른 임계점(Threshold) 및 시나리오 비교표를 제시한다.

### Step 4. INSA 3계층 면역 감사 (3-Layer Immune Audit)
* **Layer 1 (차원·경계 감사):** 단위 일치성, 확률 범위 $[0, 1]$, 물리량 비음수($\ge 0$), 발산 구간(예: 대기행렬 $\rho \ge 1$) 침범 여부를 검증한다.
* **Layer 2 (도메인 착시 차단):** 기저율 착시(유병률 변화 무시), 발생주의 매출 착시(미수금 시차 무시), 평균의 함정(분산·요일 편차 무시)을 점검한다.
* **Layer 3 (역효과·풍선효과 탐지):** 단기 지표 개선이 익월 재원일수 잠식이나 타 부서 병목 전이를 유발하지 않는지 검증한다.

### Step 5. 실행 처방 및 의사결정 가이드 (Actionable Prescription)
* 수학적 해를 현장에서 즉시 실행할 수 있는 운영 프로토콜(예: 요일별 입원 슬롯 할당량, 임상 목표 등록 인원수, 장비 가동 스케줄)로 번역하여 제안한다.

---

## 3. 6대 핵심 도메인 온톨로지 (`[[WIKI-MATH-ID]]`)

### `[[WIKI-MATH-HOSP01]]` 병상 운영 및 재원일수 동역학
* **핵심 수식:**
  * Little의 법칙(장기 평형): $$\bar{B} = \lambda \cdot ALOS$$
  * 요일별($t$) 병상 보존 방정식: $$B_{t+1} = B_t + A_t^{\text{plan}} + A_t^{\text{emerg}} + D_t^{\text{day}} - X_t \quad (0 \le B_t \le B_{\max})$$
  * 주말 절벽 방어 부등식(월요일 목표 가동률 $\eta_{\text{mon}}$ 달성):
    $$B_{\text{thu}} + \sum_{k \in \{\text{thu, fri, sat, sun}\}} \left(A_k^{\text{plan}} + A_k^{\text{emerg}} - X_k\right) \ge \eta_{\text{mon}} \cdot B_{\max}$$
* **면역 감사 규칙:** 가용 병상 상한($B_{\max}$) 초과 누락을 차단하고, 무리한 월말 조기퇴원이 익월 초 병상 가동률을 잠식하는 현상을 경고한다.

### `[[WIKI-MATH-HOSP02]]` 외래·MRI·수술실 대기행렬 병목 ($M/M/c$ & $G/G/c$)
* **핵심 수식:**
  * 시스템 이용률(서버 $c$대, 도착률 $\lambda$, 서비스율 $\mu$): $$\rho = \frac{\lambda}{c \mu} < 1$$
  * Kingman의 $G/G/c$ 평균 대기시간 근사식(변동계수 $C_a^2 = \sigma_a^2 \lambda^2$, $C_s^2 = \sigma_s^2 \mu^2$ 반영):
    $$W_q \approx \left( \frac{C_a^2 + C_s^2}{2} \right) \cdot W_q^{M/M/c}(\lambda, \mu, c)$$
* **면역 감사 규칙:** $\rho \ge 1$인 비정상 발산 구간에서 정상상태 공식 오용을 즉시 차단하고, 고가 장비 증설 전에 도착 간격 및 촬영·준비시간의 분산($C_a^2, C_s^2$)을 줄이는 스케줄링 해법을 우선 검토한다.

### `[[WIKI-MATH-HOSP03]]` 원가·손익분기점(BEP) 및 현금흐름 리스크
* **핵심 수식:**
  * 다중 센터($i=1 \dots K$) 손익분기점 및 증원 가위효과 방어 부등식:
    $$\sum_{i=1}^K (P_i - V_i) Q_i - F_{\text{total}} \ge \Pi_{\text{target}}, \quad \Delta Q_i \cdot (P_i - V_i) > \Delta F_{\text{staff}}$$
  * 수납수입 기준 3-Bucket(본인부담 즉시수납 $\alpha_0$, 공단/심평원 지연 $\alpha_1$·시차 $\tau_1$, 자보/산재 지연 $\alpha_2$·시차 $\tau_2$ 및 삭감률 $\delta$) 현금흐름:
    $$CF_t = \alpha_0 R_t + (1-\delta_1)\alpha_1 R_{t-\tau_1} + (1-\delta_2)\alpha_2 R_{t-\tau_2} - Outflow_t$$
* **면역 감사 규칙:** 발생주의 의업수익과 실제 통장 입금 현금흐름을 엄격히 분리하며, 몬테카를로 시뮬레이션을 통해 안전운전자금 하한선($Cash_{\min}$) 침범 확률(Cash-out VaR)을 산출한다.

### `[[WIKI-MATH-HOSP04]]` 의료진 보상 및 메커니즘 디자인 (아메바·협진)
* **핵심 수식:**
  * 주인-대리인 최적화(유인합치 제약 $IC$ 및 참여 제약 $IR$):
    $$\max_{\beta} \; E[\Pi - W(y)], \quad \text{s.t.} \quad e^* \in \arg\max_e \{E[U(W(y)) - C(e)]\} \;\;(IC), \quad E[U(W(y)) - C(e^*)] \ge \bar{U} \;\;(IR)$$
  * 다학제 협진 기여도 배분(샤플리 밸류, 참여 센터 집합 $N$):
    $$\phi_i(v) = \sum_{S \subseteq N \setminus \{i\}} \frac{|S|!(|N|-|S|-1)!}{|N|!} \left( v(S \cup \{i\}) - v(S) \right)$$
* **면역 감사 규칙:** 개인 인센티브 과열로 인한 공유자원(수술실·MRI·병상) 독점 및 과잉진료 부작용을 검증하고, 개인 성과와 센터·병원 전체 이익 간 연동 계수 균형을 확인한다.

### `[[WIKI-MATH-BIO01]]` 의료 AI(닥터아이 등) 임상시험 및 식약처 인허가 통계
* **핵심 수식:**
  * 유병률($\pi$) 연동 베이지안 양성·음성 예측도(민감도 $Se$, 특이도 $Sp$):
    $$PPV(\pi) = \frac{Se \cdot \pi}{Se \cdot \pi + (1 - Sp)(1 - \pi)}, \quad NPV(\pi) = \frac{Sp \cdot (1 - \pi)}{(1 - Se)\pi + Sp \cdot (1 - \pi)}$$
  * 임상적 의사결정 곡선 순편익(Net Benefit, 임계확률 $p_t$):
    $$NB(p_t) = \frac{TP}{N} - \frac{FP}{N} \left( \frac{p_t}{1 - p_t} \right)$$
  * 확증임상 단일군 성능목표($p_0$ 대비 기대성능 $p_1$, 유의수준 $\alpha$, 검정력 $1-\beta$, 탈락률 $d$) 최소 표본수:
    $$n_{\text{pos}} = \left( \frac{z_{1-\alpha}\sqrt{p_0(1-p_0)} + z_{1-\beta}\sqrt{p_1(1-p_1)}}{p_1 - p_0} \right)^2, \quad N_{\text{total}} = \left\lceil \frac{\max\left(\frac{n_{\text{Se}}}{\pi}, \frac{n_{\text{Sp}}}{1-\pi}\right)}{1 - d} \right\rceil$$
* **면역 감사 규칙:** 3차 상급병원 유병률을 1차 검진기관 환경에 단순 외삽하는 기저율 착시를 차단한다. 민감도와 특이도를 공동 일차평가변수(Co-primary endpoints)로 설정할 경우 전체 검정력 보존($(1-\beta_{\text{total}}) = (1-\beta_1)(1-\beta_2) \ge 0.80$ 또는 $0.90$) 및 Clopper-Pearson 정확 신뢰구간 하한 통과 여부를 반드시 검증한다.

### `[[WIKI-MATH-BIO02]]` 수리생물학·안저 혈류 및 생체 동역학 (ODE)
* **핵심 수식:**
  * 비선형 생체 조절 Hill 음성 피드백 상미분방정식(자극 $I(t)$, 반포화 상수 $K$, Hill 계수 $n$):
    $$\frac{dx}{dt} = \frac{V_{\max}}{1 + (z/K)^n} - k_d x + I(t)$$
  * 미세혈관 Poiseuille 혈류 방정식(혈관 반경 $r$, 점성도 $\mu$, 압력차 $\Delta P$, 길이 $L$):
    $$Q = \frac{\pi \Delta P \cdot r^4}{8 \mu L}$$
  * 평형점($\mathbf{x}^*$) 국소 안정성 분석(야코비안 행렬 고유값):
    $$J = \left. \frac{\partial \mathbf{f}}{\partial \mathbf{x}} \right|_{\mathbf{x}=\mathbf{x}^*}, \quad \max_k \operatorname{Re}(\lambda_k(J)) < 0 \implies \text{점근적 안정}$$
* **면역 감사 규칙:** 농도·혈관 반경·혈류량 등 물리적 양수 변수가 수치 적분 과정에서 음수($<0$)로 떨어지지 않도록 강성(Stiff) 솔버(`Radau`, `BDF`) 및 비음수 제약을 적용하며, 지연시간($\tau$) 존재 시 한계주기진동(Limit Cycle, Hopf 분기) 발생 가능성을 점검한다.

---

## 4. 결정론적 Python 솔버 표준 템플릿 (Reference Snippets)

모델링 수행 시 아래 검증된 수치 연산 패턴을 기반으로 정확한 값을 산출한다.

```python
import numpy as np
from scipy import stats, optimize, integrate
import math

# [1] 확증임상 공동 일차평가변수(민감도·특이도) 표본수 및 정확 신뢰구간 하한 검증
def calc_clinical_sample_size(se_exp, se_goal, sp_exp, sp_goal, prev, alpha=0.025, overall_power=0.80, dropout=0.10):
    indiv_power = math.sqrt(overall_power)  # Co-primary 검정력 보정
    z_a = stats.norm.ppf(1 - alpha)
    z_b = stats.norm.ppf(indiv_power)

    n_se = ((z_a * math.sqrt(se_goal * (1 - se_goal)) + z_b * math.sqrt(se_exp * (1 - se_exp))) / (se_exp - se_goal)) ** 2
    n_sp = ((z_a * math.sqrt(sp_goal * (1 - sp_goal)) + z_b * math.sqrt(sp_exp * (1 - sp_exp))) / (sp_exp - sp_goal)) ** 2

    n_raw = max(math.ceil(n_se) / prev, math.ceil(n_sp) / (1 - prev))
    n_total = math.ceil(n_raw / (1 - dropout))
    return {"n_disease_req": math.ceil(n_se), "n_normal_req": math.ceil(n_sp), "N_total_enroll": n_total}

# [2] G/G/c 대기행렬(Erlang-C + Kingman 근사) 병목 시뮬레이터
def calc_ggc_waiting_time(lmbda, mu, c, ca2=1.0, cs2=1.0):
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
    return {"utilization": rho, "prob_wait": p_wait, "wq_hours": wq_ggc, "wq_minutes": wq_ggc * 60}
```

---

## 5. 최종 응답 포맷 체크리스트
- [ ] 입력 데이터에서 표면적 현상과 근본 원인을 분리하여 정의했는가?
- [ ] 모든 수식이 LaTeX 표준 문법(`$...$`, `$$...$$`)으로 오류 없이 작성되었는가?
- [ ] 어림짐작 없이 Python 솔버 연산 결과를 기반으로 수치를 제시했는가?
- [ ] INSA 3계층 면역 감사(단위·기저율·풍선효과) 통과 여부를 명시했는가?
- [ ] 경영진이나 연구팀이 내일 당장 실행할 수 있는 구체적 수치 기준(Action Plan)으로 마무리했는가?