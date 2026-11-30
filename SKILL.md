---
name: applied-math-modeling-pro
description: 병원 경영 최적화(병상·대기행렬·손익·보상 설계) 및 의료 바이오 AI(임상 표본수·베이지안 진단·생체 동역학 ODE) 전용 Tier 3 신경-기호(INSA) 수리모델링 스킬. 데이터에서 문제의 본질을 정의하고 기호 정식화, 0-Dependency SQLite 온톨로지 검증 및 Python 결정론적 솔버를 거쳐 실행 가능한 의사결정 솔루션을 도출할 때 사용한다.
version: 2.0.0
tier: 3 (Neuro-Symbolic Architecture + 0-Dependency SQLite Fact DB + 3-Layer Immune Gate)
references:
  - references/llmwiki_applied_math_ontology.md
  - references/math_modeling_solver.py
  - tests/test_applied_math_modeling.py
---

# Applied Math Modeling Pro (`applied-math-modeling-pro` v2.0.0)

## 0. JEV 3초 직관 브리핑 (3-Second Intuitive Briefing Standard)
수리모델링 결과 보고 시 최상단에 반드시 아래 3요소를 선제 제시한다.
1. **AI 추천 행동 ($M=1$)**: Python 솔버 및 민감도 분석을 통과한 최적 실행안 (예: $G/G/c$ 스케줄 분산 50% 축소로 장비 추가 없이 대기시간 반감, Co-primary 검정력 보정 표본수 $N$ 적용)
2. **AI 버린 행동 ($M=0$)**: INSA 3계층 면역 게이트가 차단한 착시·역효과 안 (예: 발생주의 흑자 착시에 기반한 무리한 증원, 3차 병원 유병률의 1차 검진 단순 외삽, 월말 조기퇴원 당겨쓰기)
3. **결정 신뢰도 점수**: NDB Value Index (100점 만점 환산점 및 12/12 적대적 함정 벤치마크 통과 여부)

---

## 1. 핵심 철학 및 작동 원칙 (Core Philosophy)
1. **인과적 투명성 우선:** 블랙박스식 추측이나 직관적 어림짐작을 배제하고, 의사결정자가 원인과 결과를 명확히 추적·집행할 수 있는 응용수학(운용과학, 생물통계학, 수리생물학) 지배방정식을 수립한다.
2. **암산 금지 원칙 (Zero Mental Math):** 모든 방정식 풀이, 최적화, 확률 분포 적분, 민감도 분석은 반드시 `references/math_modeling_solver.py` 및 Python(`numpy`, `scipy`) 결정론적 코드로 연산·검증한다.
3. **현장 제약조건 & SQLite 팩트 온톨로지 반영:** 이론적 최적해에 머물지 않고 `data/applied_math_ontology.db`에 수록된 병상 상한, 심평원·자보 현금 입금 시차, 식약처(MFDS) 확증임상 통계 기준, 물리·생리학적 비음수(Non-negativity) 조건을 강제한다.

---

## 2. 5단계 수리모델링 표준 파이프라인 (5-Step Pipeline)

### Step 1. 문제의 본질 및 병목 정의 (Essence & Bottleneck Framing)
* 현상(데이터) 이면의 근본 원인을 파악하고 핵심 의사결정 변수(Decision Variables), 외생 파라미터(Parameters), 목적함수(Objective Function)를 정의한다.

### Step 2. 기호 정식화 (Symbolic Formulation)
* 변수 기호와 단위를 명시하고 지배방정식(Governing Equations)과 부등식 제약조건(Constraints)을 LaTeX 수식으로 투명하게 정립한다.

### Step 3. 결정론적 수치 풀이 및 민감도 분석 (Python Solver & Sensitivity)
* `python -X utf8 references/math_modeling_solver.py --json` 또는 맞춤형 솔버 함수를 실행하여 정확해를 도출하고, 핵심 파라미터 변동($\pm 10\% \sim 20\%$)에 따른 임계점(Threshold) 및 시나리오 비교표를 제시한다.

### Step 4. INSA 3계층 면역 감사 (3-Layer Immune Audit)
* **Layer 1 (차원·경계 감사):** 단위 일치성, 확률 범위 $[0, 1]$, 물리량 비음수($\ge 0$), 발산 구간(예: 대기행렬 $\rho \ge 1$) 침범 여부를 검증한다.
* **Layer 2 (도메인 착시 차단):** 기저율 착시(유병률 변화 무시), 발생주의 매출 착시(미수금 시차 무시), 평균의 함정(분산·요일 편차 무시)을 점검한다.
* **Layer 3 (역효과·풍선효과 탐지):** 단기 지표 개선이 익월 재원일수 잠식(`premature_discharge_pull`)이나 타 부서 병목 전이를 유발하지 않는지 검증한다.

### Step 5. 실행 처방 및 의사결정 가이드 (Actionable Prescription)
* 수학적 해를 현장에서 즉시 실행할 수 있는 운영 프로토콜(요일별 입원 슬롯 할당량, 임상 목표 등록 인원수, 샤플리 다학제 인센티브 배분율)로 번역하여 제안한다.

---

## 3. 6대 핵심 도메인 온톨로지 (`[[WIKI-MATH-ID]]`) & 솔버 매핑

| 온톨로지 노드 | 핵심 지배방정식 | 결정론적 솔버 함수 (`math_modeling_solver.py`) | 핵심 면역 게이트 |
| :--- | :--- | :--- | :--- |
| `[[WIKI-MATH-HOSP01]]` 병상·재원일수 동역학 | $\bar{B} = \lambda \cdot ALOS$, $B_{t+1} = B_t + A_t - X_t$ | `calc_bed_dynamics()`, `calc_little_law_equilibrium()` | `[LAYER1-CAP-OVERFLOW]`, `[LAYER3-CANNIBALIZATION]` |
| `[[WIKI-MATH-HOSP02]]` 외래·MRI·수술실 대기행렬 | $\rho = \frac{\lambda}{c\mu} < 1$, $W_q \approx \frac{C_a^2+C_s^2}{2} W_q^{M/M/c}$ | `calc_ggc_waiting_time()` | `[LAYER1-DIVERGENCE]`, `[LAYER2-VARIANCE-BOTTLENECK]` |
| `[[WIKI-MATH-HOSP03]]` 다중센터 BEP & 3-Bucket 현금흐름 | $CF_t = \alpha_0 R_t + \sum (1-\delta_k)\alpha_k R_{t-\tau_k} - Outflow_t$ | `calc_3bucket_cashflow()`, `calc_hire_scissors_effect()` | `[LAYER2-ACCRUAL-ILLUSION]`, `[LAYER1-LIQUIDITY-BREACH]` |
| `[[WIKI-MATH-HOSP04]]` 의료진 보상 & 샤플리 메커니즘 | $\beta^* = \frac{b}{1 + c r \sigma^2}$, $\phi_i(v)$ 샤플리 배분 | `calc_shapley_value()`, `calc_principal_agent_linear_contract()` | 개인 합리성($IR$), 유인합치($IC$), 전체 효율성($\sum \phi_i = v(N)$) |
| `[[WIKI-MATH-BIO01]]` 의료 AI 임상통계 & 베이지안 DCA | $PPV(\pi)$, $NB(p_t) = \frac{TP}{N} - \frac{FP}{N}\frac{p_t}{1-p_t}$, Co-primary $N$ | `calc_clinical_sample_size()`, `calc_bayesian_predictive_values_and_dca()`, `calc_clopper_pearson_ci()` | `[LAYER2-BASE-RATE-ILLUSION]`, Co-primary $\sqrt{1-\beta}$ 보정 |
| `[[WIKI-MATH-BIO02]]` 수리생물학 혈류 & 비선형 Hill ODE | $Q = \frac{\pi \Delta P r^4}{8\mu L}$, $\frac{dx}{dt} = \frac{V_{\max}}{1+(z/K)^n} - k_d x + I$ | `calc_poiseuille_microvascular_flow()`, `solve_hill_feedback_ode()` | `[LAYER1-NON-NEGATIVITY]`, 야코비안 $\max \operatorname{Re}(\lambda_k) < 0$ |

---

## 4. CLI 실행 및 자동 검증 명령어

```powershell
# 1. 6대 도메인 통합 결정론적 솔버 & 3초 직관 브리핑 실행
python -X utf8 references/math_modeling_solver.py

# 2. JSON 전체 검증 리포트 출력
python -X utf8 references/math_modeling_solver.py --json

# 3. 7대 유닛 & 적대적 함정(Adversarial Trap) 테스트 스위트 실행
python -X utf8 -m unittest discover -s tests -p "test_*.py" -v
```
