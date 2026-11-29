---
name: applied-math-modeling-pro
description: 병원 경영(병상·대기행렬·손익분기·현금흐름·보상 배분·자원 최적화)과 의료 AI(닥터아이 임상 표본수·PPV/NPV·생체 ODE) 문제를 수식으로 정식화하고 Python으로 풀어 검증한 실행 기준을 낸다. 가동률·대기시간·BEP·표본수·민감도처럼 숫자로 결정해야 하는 질문이면 '수리모델링'이라는 말이 없어도 사용한다.
---

# Applied Math Modeling Pro

병원 경영과 의료 바이오 AI의 의사결정 문제를 응용수학(운용과학·생물통계·수리생물학) 모델로 바꾸고, Python 결정론적 솔버로 풀고, INSA 3계층 면역 감사를 거쳐, 내일 실행할 수 있는 수치 기준으로 번역한다.

## 1. 작동 원칙

1. **인과적 투명성.** 직관적 어림짐작 대신 지배방정식을 세운다. 의사결정자가 "어떤 입력이 어떤 경로로 이 결론을 만들었는지" 따라갈 수 있어야 결과를 집행할 수 있다.
2. **암산 금지.** 본문에 쓰는 모든 숫자는 실제로 실행한 코드의 출력에서 가져온다. 언어모델의 암산은 틀려도 티가 나지 않고, 코드는 다시 돌려 확인할 수 있기 때문이다. 코드를 실행할 수 없는 환경이면 수식과 코드만 제시하고 "미실행"이라고 밝힌다. 숫자를 추정해 채우지 않는다.
3. **현장 제약조건.** 이론적 최적해에 머물지 않고 병상 상한, 심평원·자보 입금 시차, 임상 통계 기준, 물리·생리량의 비음수 조건을 제약식으로 넣는다.
4. **입력의 출처 구분.** 모든 입력값을 `사용자 제공 / 가정 / 문헌·규정` 셋 중 하나로 표시한다. 식약처 성능목표, 유의수준, 수가, 삭감률 같은 규제·제도 수치는 기억으로 지어내지 않는다. 사용자가 준 값이나 확인한 원문에서 가져오고, 없으면 "가정"으로 표시해 확인을 요청한다.
5. **독립 검증.** 중요한 결과는 서로 다른 두 방법(해석해와 시뮬레이션, 근사식과 정확 계산)으로 구해 대조한다. 한 방법으로만 얻은 숫자는 코드가 돌아갔다는 것을 보여 줄 뿐, 모델이 옳다는 근거가 되지 못한다.
6. **범위로 말하기.** 입력이 불확실하면 결과도 불확실하다. 숫자 하나가 아니라 범위(5~95%)와, 어떤 입력이 결과를 좌우하는지를 함께 낸다.

## 2. 시작 전 점검

- **빠진 입력.** 결론을 뒤집을 수 있는 핵심 값 1~2개만 묻는다. 나머지는 합리적 가정값으로 진행하고 가정표에 적는다. 사용자가 자리에 없으면 묻지 말고 가정으로 끝까지 풀되, 맨 위에 어떤 가정을 썼는지 적는다.
- **실행 환경.** `numpy`, `scipy`(1.9 이상. 정수계획 `milp`를 쓴다)를 확인하고 기호 계산이 필요하면 `sympy`를 설치한다(`pip install sympy`).
- **문제 크기에 맞추기.** PPV 한 번 계산 같은 단순 질문은 5단계를 다 펼치지 않는다. 수식 한 줄, 코드 결과, 해당 감사 한 줄이면 충분하다. 5단계 전체는 의사결정이 걸린 모델링에 쓴다.
- **인접 스킬.** 계약·제도 설계의 서사는 `ndb-mechanism-design-architect`, 위기 대응은 `crisis-management`, 경영실적 보고서는 `hospital-financial-analysis`가 맡는다. 이 스킬은 그 안에서 필요한 수식과 수치 해를 담당한다.

### 모델 선택표

질문을 받으면 먼저 아래에서 출발점을 고른다. 꼭 필요한 데이터가 없으면 그것부터 묻거나 가정으로 표시한다.

| 이런 질문이면 | 먼저 쓸 모델 | 꼭 필요한 데이터 |
|---|---|---|
| 주말·월요일에 병상이 비고 주중에 넘친다 | HOSP01 `optimize_admission_slots` → `census_mc` | 요일별 예정·응급 입원 수, 재원일수 분포 |
| 대기가 길다, 장비나 인력을 늘려야 하나 | HOSP02 `queue_wait` → `des_wq` | 시간대별 도착 수, 소요 시간의 평균과 분산 |
| 어느 진료를 늘려야 이익이 커지나, 증설할 가치가 있나 | HOSP03 `product_mix_lp` | 서비스별 공헌이익, 자원 사용량, 자원 한도 |
| 통장이 마르는 달이 있나, 운전자금 한도는 얼마가 필요한가 | HOSP03 `cash_breach_mc` | 월 수익·지출, 수납 비중, 입금 시차, 삭감률 |
| 성과급이나 협진 수익을 어떻게 나누나 | HOSP04 `shapley` → `core_violations`, `best_response_nash` | 조합별 실적, 현재 보상 규칙 |
| 임상에 몇 명이 필요한가, 실패할 위험은 | BIO01 `clinical_sample_size` → `trial_success_prob` | 성능목표, 기대성능과 그 근거, 유병률, 등록 방식 |
| 검진 현장에서 양성이 얼마나 맞나, 쓸 가치가 있나 | BIO01 `ppv_npv`, `net_benefit` | 민감도·특이도, 사용 환경의 유병률 |
| 생체 신호가 진동하나, 파라미터를 추정하려면 | BIO02 `equilibrium_and_stability`, `critical_delay`, `fit_ode` | 시계열, 기전 가설 |

## 3. 5단계 파이프라인

응답 맨 위에 **결론 2~3줄**(무엇을, 얼마나, 언제까지)을 먼저 쓰고 아래 단계를 근거로 붙인다.

### Step 1. 문제의 본질과 병목 정의
표면 현상(데이터)과 근본 원인을 분리한다. 결정할 것을 한 문장으로 쓰고("무엇을 얼마로 정할 것인가") 비교할 대안을 2~3개 세운다. 현행 유지도 대안에 넣는다. 모델의 가치는 절대 수치보다 대안 사이의 차이에서 나오기 때문이다. 의사결정 변수, 외생 파라미터, 목적함수를 정의하고 가정표(기호·값·단위·출처)를 만든다.

### Step 2. 기호 정식화
변수 기호와 단위를 명시하고 지배방정식과 부등식 제약조건을 LaTeX(`$...$`, `$$...$$`)로 쓴다.

### Step 3. 추정, 풀이, 검증, 불확실성
5장의 템플릿을 바탕으로 코드를 작성·실행한다. 순서는 다음과 같다.

1. **입력 추정.** 데이터가 있으면 파라미터를 데이터에서 뽑는다(`rate_and_cv2`, `los_survival`, `fit_ode`). 평균만이 아니라 분산과 요일·시간대별 차이를 함께 뽑는다.
2. **풀이.** 대안마다 같은 모델을 돌려 결과를 나란히 놓는다. 최적화 문제면 대안을 짐작으로 고르지 말고 솔버로 푼다(`optimize_admission_slots`, `product_mix_lp`).
3. **검증.** 현행 조건을 넣었을 때 모델이 실제 실적(가동률, 대기시간, 월말 잔고)을 재현하는지 먼저 본다. 과거를 재현하지 못하는 모델로 미래를 처방하지 않는다. 이어서 독립된 두 번째 방법으로 대조하고(근사식과 시뮬레이션), 극단값(수요 0, 용량 무한)을 넣어 상식과 맞는지 확인한다.
4. **불확실성.** 핵심 파라미터를 하나씩 $\pm 10\% \sim 20\%$ 흔든 표(`sensitivity`), 결론이 뒤집히는 임계점(`threshold`), 여러 입력을 한꺼번에 흔든 결과 범위와 영향력 순위(`mc_propagate`)를 낸다. 임계점은 "이 값이 얼마를 넘으면 결정이 바뀐다"는 형태로 쓴다.

### Step 4. INSA 3계층 면역 감사
- **Layer 1 (차원·경계).** 단위 일치, 확률 $[0,1]$, 물리량 $\ge 0$, 발산 구간($\rho \ge 1$) 침범 여부. 가능한 한 코드의 `assert`로 넣어 실행 시 자동으로 걸리게 한다.
- **Layer 2 (도메인 착시).** 기저율 착시(유병률 변화 무시), 발생주의 매출 착시(입금 시차 무시), 평균의 함정(분산·요일 편차·피크 시간대 무시), 근사식의 적용 범위 이탈.
- **Layer 3 (역효과·풍선효과).** 단기 지표 개선이 익월 재원일수 잠식이나 타 부서 병목 전이를 만들지 않는지 본다. 규칙을 바꾸면 사람들도 그에 맞춰 행동을 바꾼다. 새 규칙에서 각자에게 유리한 행동이 병원 전체에 불리하지 않은지 따진다.

각 층마다 `통과 / 경고 / 실패`와 근거 한 줄을 적는다. 실패가 있으면 Step 2로 돌아가 모델을 고친다.

### Step 5. 실행 처방
수학적 해를 운영 프로토콜로 번역한다(요일별 입원 슬롯, 임상 목표 등록 인원, 장비 가동 스케줄 등). 숫자, 담당, 시점, 그리고 재점검 기준(어떤 지표가 얼마가 되면 모델을 다시 돌릴지)을 포함한다. 결론마다 확신 등급을 붙이고, 이 모델이 답하지 못하는 것을 한두 줄로 밝힌다.

**확신 등급.**
- `A`: 입력을 실측 데이터에서 추정했고 모델이 과거 실적을 재현했다.
- `B`: 일부 입력이 가정이지만 독립된 방법으로 대조했고, 민감도 범위 안에서 결론이 유지된다.
- `C`: 가정 위주의 탐색적 계산이다. 방향만 참고하고, 실행 전에 확보할 데이터를 적는다.

## 4. 6대 도메인 온톨로지

### `[[WIKI-MATH-HOSP01]]` 병상 운영과 재원일수 동역학
- Little의 법칙(장기 평형, $\lambda$: 일평균 입원 수): $$\bar{B} = \lambda \cdot ALOS$$
- 요일별 병상 보존식($T_t$: 순전입, $X_t$: 퇴원): $$B_{t+1} = B_t + A_t^{\text{plan}} + A_t^{\text{emerg}} + T_t - X_t \quad (0 \le B_t \le B_{\max})$$
- 주말 절벽 방어($B_{\text{thu}}$: 목요일 아침 재원 수):
  $$B_{\text{thu}} + \sum_{k \in \{\text{thu, fri, sat, sun}\}} \left(A_k^{\text{plan}} + A_k^{\text{emerg}} - X_k\right) \ge \eta_{\text{mon}} \cdot B_{\max}$$
- 재원일수 분포로 본 요일별 평균 재원 수($S_j$: 입원 $j$일 뒤에도 재원 중일 확률):
  $$\bar{B}_d = \sum_{j \ge 0} A_{(d-j) \bmod 7} \, S_j$$
- 병상 부족 위험 제약(응급 입원이 포아송이면 응급 재원 수도 포아송이라 평균이 곧 분산이다):
  $$\bar{B}_d + z \, \sigma_d \le B_{\max}$$
- **감사 규칙.** 상한 초과 입원은 조용히 버리지 말고 "수용 불가 건수"로 집계해 보고한다. 월말 조기퇴원이 익월 초 가동률을 잠식하는지 확인한다. Little의 법칙상 입원 수가 그대로면 재원일수 단축은 곧 가동률 하락이므로, ALOS 목표는 입원 증가 계획과 묶어서 본다. 평균 가동률만 보면 주중 초과를 놓친다. 가상 데이터 검증 예: 200병상에서 입원을 주초에 몰았더니 평균 가동률은 91%인데 목요일에 병상이 모자랄 확률이 63%였다. 슬롯을 다시 배분하자 모든 요일에서 그 확률이 5% 이하로 내려가고 최저 가동률은 75.5%에서 80.0%로 올랐다(주간 예정입원은 160명에서 153명으로 줄었다. 위험을 5%로 묶었을 때 받을 수 있는 최대치다).
- 템플릿: `los_survival`, `weekly_census`, `optimize_admission_slots`, `census_mc`, `simulate_beds`, `weekend_cliff_plan_needed`

### `[[WIKI-MATH-HOSP02]]` 외래·MRI·수술실 대기행렬
- 이용률(서버 $c$, 도착률 $\lambda$, 서비스율 $\mu$): $$\rho = \frac{\lambda}{c\mu} < 1$$
- $G/G/c$ 평균 대기시간, Allen–Cunneen 근사($C_a^2 = \sigma_a^2\lambda^2$, $C_s^2 = \sigma_s^2\mu^2$):
  $$W_q \approx \left(\frac{C_a^2 + C_s^2}{2}\right) W_q^{M/M/c}(\lambda, \mu, c)$$
  (Kingman 공식은 서버 1대인 $G/G/1$용이다. 다중 서버에는 위 식을 쓴다.)
- 대기시간 꼬리($M/M/c$에서 정확, 그 밖에는 근사): $$P(W_q > t) = P_{\text{wait}} \, e^{-(c\mu - \lambda)t}$$
- **감사 규칙.** $\rho \ge 1$이면 정상상태 공식을 쓰지 않고 적체 증가율 $\lambda - c\mu$로 본다. $\lambda$는 하루 평균이 아니라 피크 시간대 값을 쓴다. 위 식은 근사다. 검증 시 $\rho = 0.83$, $c = 2$, $C_a^2 = C_s^2 = 0.25$(예약제처럼 변동이 작은 조건)에서 대기시간을 15~25% 과대추정했다. 결정이 임계점 근처이거나 변동계수가 작으면 `des_wq` 시뮬레이션으로 교차검증한다. 고가 장비 증설보다 도착 간격·촬영 시간의 분산을 줄이는 스케줄링을 먼저 검토한다. 평균 대기만 보고하지 않는다. 환자가 겪는 것은 꼬리이므로 90백분위와 "t분 넘게 기다릴 확률"을 함께 낸다(검증 예: 평균 21분인 조건에서 90백분위는 60분). 실측 도착 시각과 소요 시간이 있으면 분포를 가정하지 말고 `des_wait`에 그대로 넣는다.
- 템플릿: `rate_and_cv2`, `queue_wait`, `servers_needed`, `des_wait`, `des_wq`

### `[[WIKI-MATH-HOSP03]]` 원가·손익분기점과 현금흐름
- 다중 센터 손익분기와 증원 가위효과 방어:
  $$\sum_{i=1}^K (P_i - V_i) Q_i - F_{\text{total}} \ge \Pi_{\text{target}}, \quad \Delta Q_i \cdot (P_i - V_i) > \Delta F_{\text{staff}}$$
- 3-Bucket 현금흐름(본인부담 즉시 $\alpha_0$, 공단·심평원 $\alpha_1$·시차 $\tau_1$·삭감 $\delta_1$, 자보·산재 $\alpha_2$·$\tau_2$·$\delta_2$, $\alpha_0 + \alpha_1 + \alpha_2 = 1$):
  $$CF_t = \alpha_0 R_t + (1-\delta_1)\alpha_1 R_{t-\tau_1} + (1-\delta_2)\alpha_2 R_{t-\tau_2} - Outflow_t$$
- 병목 자원이 있을 때의 진료 믹스($u_{ri}$: 서비스 $i$ 한 건이 쓰는 자원 $r$의 양, $K_r$: 자원 한도, $D_i$: 수요 상한):
  $$\max_{Q} \sum_i (P_i - V_i) Q_i \quad \text{s.t.} \quad \sum_i u_{ri} Q_i \le K_r, \quad 0 \le Q_i \le D_i$$
- **감사 규칙.** 발생주의 의업수익과 통장 입금을 분리한다. 센터가 여럿이면 손익분기는 한 점이 아니라 $Q_i$들의 조합(초평면)이므로 진료 믹스 가정을 밝힌다. 몬테카를로로 안전운전자금 하한 $Cash_{\min}$ **침범 확률**과 **최저 잔고의 하위 5% 분위**를 둘 다 낸다(서로 다른 지표다). 시차 구간의 과거 수익은 실제 실적을 넣는다. 계절성과 자기상관(나쁜 달이 이어지는 정도)을 넣는다. 검증 예: 다른 조건은 그대로 두고 월 매출 충격의 자기상관을 0에서 0.6으로 올리자 하한 침범 확률이 23%에서 37%로, 필요한 추가 자금이 2.8배로 늘었다. 병목 자원이 있으면 건당 공헌이익이 아니라 병목 자원 한 단위당 공헌이익으로 우선순위를 정한다. 증원·증설은 계단식 고정비이므로, 한 단위를 늘렸을 때의 가치(`value_of_one_more`)가 그 비용보다 클 때만 늘린다.
- 템플릿: `cash_breach_mc`, `product_mix_lp`, `sensitivity`, `threshold`, `mc_propagate`

### `[[WIKI-MATH-HOSP04]]` 의료진 보상과 메커니즘 디자인
- 주인-대리인 문제(유인합치 $IC$, 참여 $IR$):
  $$\max_{\beta} \; E[\Pi - W(y)] \quad \text{s.t.} \quad e^* \in \arg\max_e \{E[U(W(y))] - C(e)\}, \quad E[U(W(y))] - C(e^*) \ge \bar{U}$$
- 선형계약 $W = a + \beta y$, $y = e + \varepsilon$, $\varepsilon \sim N(0, \sigma^2)$, 노력비용 $C(e) = ce^2/2$, 위험회피도 $r$일 때 최적 성과 연동 강도: $$\beta^* = \frac{1}{1 + r c \sigma^2}$$
  성과 측정이 흔들릴수록($\sigma^2 \uparrow$) 인센티브 비중을 낮춰야 한다는 뜻이다.
- 다과업 원리: 건수처럼 측정되는 일과 진료의 질·협진·교육처럼 측정이 어려운 일이 함께 있으면, 건수에 보상을 강하게 걸수록 측정되지 않는 일이 줄어든다. 측정이 어려운 과업이 중요할수록 건수 연동 강도를 낮춘다.
- 팀 보상의 무임승차: $N$명이 성과를 똑같이 나누면 각자가 자기 노력에서 얻는 몫은 $1/N$이다. 팀 단위는 서로의 기여가 보이는 크기로 잡는다.
- 다학제 협진 기여도 배분(샤플리 밸류):
  $$\phi_i(v) = \sum_{S \subseteq N \setminus \{i\}} \frac{|S|!(|N|-|S|-1)!}{|N|!} \left( v(S \cup \{i\}) - v(S) \right)$$
- **감사 규칙.** 개인 인센티브 과열이 공유자원(수술실·MRI·병상) 독점과 과잉진료를 부르지 않는지, 개인 성과와 센터·병원 이익의 연동 계수가 균형인지 본다. 샤플리 값의 합이 $v(N)$과 같은지 확인하고, 연합 가치 $v(S)$를 어떤 데이터로 추정했는지 밝힌다. $v(S)$는 다음 순서로 추정한다. (1) 실제 협진 조합별 환자 실적에서 조합별 공헌이익을 구한다. (2) 관측되지 않은 조합은 단독 실적의 합에 관측된 조합에서 추정한 시너지를 더해 채우고 가정으로 표시한다. (3) 단독 실적과 전체 실적만 알면 샤플리 값은 시너지를 똑같이 나눈 것과 같아지므로 그 한계를 밝힌다. 배분이 나오면 어느 센터 조합도 따로 움직이는 편이 유리하지 않은지 확인한다(`core_violations`). 보상 규칙을 바꿀 때는 각자가 자기 보상을 최대화하도록 움직인 뒤의 균형을 구해(`best_response_nash`) 병원 전체 최적과 비교한다.
- 템플릿: `shapley`, `shapley_mc`, `core_violations`, `best_response_nash`

### `[[WIKI-MATH-BIO01]]` 의료 AI(닥터아이 등) 임상시험·인허가 통계
- 유병률 $\pi$ 연동 예측도:
  $$PPV(\pi) = \frac{Se \cdot \pi}{Se \cdot \pi + (1 - Sp)(1 - \pi)}, \quad NPV(\pi) = \frac{Sp(1 - \pi)}{(1 - Se)\pi + Sp(1 - \pi)}$$
- 의사결정 곡선 순편익(임계확률 $p_t$): $$NB(p_t) = \frac{TP}{N} - \frac{FP}{N}\left(\frac{p_t}{1 - p_t}\right)$$
- 단일군 성능목표($p_0$) 대비 기대성능($p_1$) 표본수, 정규근사 출발값:
  $$n = \left(\frac{z_{1-\alpha}\sqrt{p_0(1-p_0)} + z_{1-\beta}\sqrt{p_1(1-p_1)}}{p_1 - p_0}\right)^2$$
- **감사 규칙.**
  - 3차 병원 유병률을 1차 검진 환경에 외삽하지 않는다. 사용 환경별 $\pi$로 PPV·NPV를 다시 계산한다. 순편익이 "전원 양성 처리"와 "전원 음성 처리(0)"보다 큰 임계확률 구간에서만 모델이 쓸모 있으므로 그 구간을 밝힌다(`net_benefit`).
  - 민감도·특이도가 공동 일차평가변수면 개별 검정력을 $\sqrt{1-\beta_{\text{total}}}$로 올린다(환자군과 정상군이 분리되어 두 검정이 독립). 군별 인원을 미리 정하는 할당 등록에서 쓰는 방식이다. 둘 다 통과해야 하므로 유의수준은 나누지 않고 각각 $\alpha$로 검정한다.
  - 정규근사 $n$은 출발값일 뿐이다. 합격 기준이 Clopper–Pearson 정확 신뢰구간 하한 $> p_0$이면 정확 이항검정력으로 확정한다(`n_exact`). 검증 예: $p_0 = 0.80$, $p_1 = 0.90$, 단측 $\alpha = 0.025$, 개별 검정력 0.894에서 정규근사 135명은 정확 검정력이 0.873에 그치고 143명이 필요했다. 정확 검정력은 $n$에 따라 톱니처럼 오르내리므로 이후 구간에서도 목표를 유지하는 $n$을 고른다.
  - 등록 방식에 따라 계산이 다르다. **할당 등록**(질환 여부를 알고 군별로 모집)은 군별 정확 표본수를 쓴다. 인원은 가장 적지만 그 표본으로는 PPV·NPV를 직접 추정할 수 없고 스펙트럼 편향을 점검해야 한다. **연속 등록**은 환자 수가 확률변수이므로 군별 인원을 유병률로 나누지 말고, 임상 전체의 성공 확률을 직접 계산해 등록 인원을 정한다(`trial_success_prob`). 한쪽 군이 넉넉하면 검정력을 제곱근으로 나누는 방식은 필요 이상으로 보수적이다. 검증 예(유병률 20%, 탈락 10%, 전체 검정력 80%): 제곱근 배분과 정규근사로는 750명이 나오지만 정확 계산으로는 619명이면 충분했다.
  - 기대성능이 빗나갈 때를 반드시 본다. 같은 예에서 참 민감도가 0.90이 아니라 0.88이면 619명 설계의 성공 확률은 80%에서 56.5%로, 0.86이면 32%로 떨어진다. 기대성능의 근거(탐색임상 추정치와 그 신뢰구간)를 묻고, 신뢰구간 하한 쪽 값으로도 성공 확률을 계산해 등록 인원을 정한다.
  - 성능목표·유의수준·탈락률은 프로토콜과 최신 식약처 가이드라인 원문 값을 쓴다.
- 템플릿: `ppv_npv`, `net_benefit`, `clopper_pearson`, `n_exact`, `clinical_sample_size`, `trial_success_prob`

### `[[WIKI-MATH-BIO02]]` 수리생물학·안저 혈류·생체 동역학 (ODE)
- Hill 음성 피드백($z$: 되먹임 고리의 최종 산물, 자극 $I(t)$): $$\frac{dx}{dt} = \frac{V_{\max}}{1 + (z/K)^n} - k_d x + I(t)$$
- Poiseuille 혈류: $$Q = \frac{\pi \Delta P \cdot r^4}{8 \mu L}$$
- 평형점 국소 안정성: $$J = \left.\frac{\partial \mathbf{f}}{\partial \mathbf{x}}\right|_{\mathbf{x}=\mathbf{x}^*}, \quad \max_k \operatorname{Re}(\lambda_k(J)) < 0 \implies \text{점근적 안정}$$
- 지연 되먹임 $\dot{x} = -a x - b \, x(t - \tau)$가 진동을 시작하는 지연($a$: 자체 소멸률, $b$: 지연 되먹임 세기): $$\tau_c = \frac{\arccos(-a/b)}{\sqrt{b^2 - a^2}} \quad (b > a)$$
  $b \le a$이면 지연이 아무리 길어도 안정하다.
- 혈관 분지의 Murray 법칙(모혈관 $r_0$, 가지 $r_1, r_2$): $$r_0^3 = r_1^3 + r_2^3$$
- **감사 규칙.**
  - 강성 솔버(`Radau`, `BDF`)를 쓰는 것만으로는 비음수가 보장되지 않는다(검증 시 `BDF`, `rtol=1e-3`에서 음수 발생). 허용오차를 조이고(`rtol=1e-8`), 그래도 음수가 나오면 $y = \ln x$로 변환해 다시 정식화한다. 결과를 0으로 잘라내 덮지 않는다.
  - $Q \propto r^4$이므로 혈관 반경 측정오차가 4제곱으로 증폭된다. 반경의 측정 불확실성을 반드시 민감도 분석에 넣는다. 지름이 약 0.3 mm보다 가는 혈관에서는 겉보기 점성도가 지름에 따라 달라지므로(Fåhræus–Lindqvist 효과) $\mu$를 상수로 두지 말고 지름 의존 모형의 문헌 값을 쓴다.
  - 지연시간 $\tau$가 있으면 Hopf 분기(한계주기진동) 가능성을 점검한다. 임계지연은 `critical_delay`로 구하고 시간 경로는 `dde_solve`로 적분한다. 지연을 여러 단의 1차 과정으로 바꾸는 선형 사슬 근사는 한 시점의 지연이 아니라 퍼진 지연이 되어 실제보다 안정적으로 나온다(검증 시 10단 사슬은 임계지연의 1.5배에서도 안정으로 판정했다). 지연이 실제로 퍼져 있을 때만 쓴다.
  - 파라미터를 자료에 맞췄다면 식별 가능성을 확인한다(`fit_ode`의 `rel_stderr`). 곱이나 비로만 나타나는 파라미터는 따로 추정할 수 없다. 식별되지 않는 파라미터 값으로 기전을 해석하지 않는다.
  - 자가 점검: 분해율이 같은 3단 음성 피드백은 Hill 계수 $n > 8$에서만 진동한다.
- 템플릿: `equilibrium_and_stability`, `integrate_stiff`, `critical_delay`, `dde_solve`, `fit_ode`

## 5. 검증된 Python 솔버 템플릿

아래 코드는 실행 검증을 마친 것이다. 그대로 복사해 쓰고, 문제에 맞게 고쳤다면 맨 아래 자가 점검 값으로 다시 확인한다.

```python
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
```

### 자가 점검 값
템플릿을 고친 뒤 아래 값이 재현되는지 확인한다.

| 호출 | 기대 결과 |
|---|---|
| `queue_wait(5, 3, 2)` | `prob_wait` 0.7576, `wq` 0.7576시간(45.5분) |
| `n_normal_approx(0.80, 0.90, 0.025, 0.8**0.5)` | 135 |
| `n_exact(0.80, 0.90, 0.025, 0.8**0.5)` | 143 |
| `clinical_sample_size(0.80, 0.90, 0.80, 0.90, 0.20)` | 환자 143, 정상 143, 할당 등록 318, 연속 등록 619(성공 확률 0.800) |
| `ppv_npv(0.90, 0.90, 0.05)` | PPV 0.321, NPV 0.994 |
| `shapley`에 $v(A)=10, v(B)=20, v(C)=30, v(AB)=50, v(AC)=60, v(BC)=70, v(ABC)=120$ | A 30, B 40, C 50 |
| `trial_success_prob(750, 0.20, 0.90, 0.90, 0.80, 0.80)` | 0.882 |
| `clopper_pearson(119, 137)` | (0.8003, 0.9202) |
| `net_benefit(0.90, 0.90, 0.05, 0.10)` | 모델 0.0344, 전원 양성 처리 -0.0556 |
| `queue_wait(5, 3, 2, wait_limit=0.5)` | `prob_wait_over_limit` 0.4595 |
| `servers_needed(5, 3, 0.5, prob=0.10)` | 서버 3대 |
| `product_mix_lp([300, 250, 60], [[3, 2, 0.5], [6, 5, 1]], [400, 1200], [80, 120, 400])` | 건수 0, 120, 320 / 공헌이익 49200 / 한 단위 가치 120, 0 |
| `best_response_nash(lambda i, x: x[i] * (10 - x.sum()), [1.0] * 4, [(0, 10)] * 4)` | 각자 2.0으로 수렴(전체 최적은 합계 5) |
| `critical_delay(1.0, 2.0)` | 1.2092 |

## 6. 응답 포맷

1. **결론** 2~3줄
2. **Step 1** 본질·병목, 비교할 대안, 가정표(기호, 값, 단위, 출처)
3. **Step 2** 수식(LaTeX)
4. **Step 3** 대안별 결과표(범위 포함), 검증 결과(실적 재현, 독립 방법 대조), 민감도와 임계점
5. **Step 4** 감사 3계층별 `통과 / 경고 / 실패`와 근거
6. **Step 5** 실행 처방(숫자, 담당, 시점, 재점검 기준), 확신 등급, 이 모델이 답하지 못하는 것

결론은 이런 식으로 쓴다(가상 사례):

> **결론.** MRI는 증설하지 않는다. 예약 간격을 고르게 하면 평균 대기가 51분에서 21분으로 줄어, 3호기 없이 목표 30분을 맞춘다. 시간당 도착이 3.5건을 넘으면 증설을 다시 검토한다. (확신 등급 B: 도착 간격과 촬영 시간의 분산이 가정값이다.)

보내기 전 확인:
- 표면 현상과 근본 원인을 분리했는가?
- 본문의 모든 숫자가 실행한 코드 출력과 일치하는가?
- 가정과 규제 수치의 출처를 표시했는가?
- 근사식을 썼다면 적용 범위를 확인했는가?
- 현행 조건에서 모델이 실제 실적을 재현하는지 확인했거나, 확인할 수 없었다고 밝혔는가?
- 독립된 두 번째 방법으로 대조했는가?
- 결과를 범위로 제시하고 확신 등급을 붙였는가?
- 감사 3계층 결과를 명시했는가?
- 내일 실행할 수 있는 구체적 수치 기준으로 끝났는가?
