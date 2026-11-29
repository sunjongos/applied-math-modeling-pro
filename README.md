# Applied Math Modeling Pro (applied-math-modeling-pro) v1.0.0

병원 경영 최적화(병상·대기행렬·손익·보상 설계) 및 의료 바이오 AI(임상 표본수·베이지안 진단·생체 동역학 ODE) 전용 Tier 3 신경-기호(INSA) 수리모델링 스킬.

데이터에서 문제의 본질을 정의하고 기호 정식화 및 Python 결정론적 솔버 검증을 거쳐 실행 가능한 의사결정 솔루션을 도출합니다.

---

## 1. 핵심 철학 (3대 원칙)
1. **인과적 투명성 우선:** 운용과학, 생물통계학, 수리생물학 지배방정식을 수립한다.
2. **암산 금지 원칙 (Zero Mental Math):** numpy, scipy, sympy, statsmodels 결정론적 코드로 연산·검증한다.
3. **현장 제약조건 강제:** 병상 상한(102병상), 심평원·자보 현금 입금 시차(3-Bucket), 식약처 확증임상 통계 기준, 비음수 조건을 강제한다.

---

## 2. 5단계 수리모델링 표준 파이프라인
- Step 1. 문제의 본질 및 병목 정의: 의사결정 변수, 외생 파라미터, 목적함수 정의
- Step 2. 기호 정식화: LaTeX 지배방정식 및 제약조건 수립
- Step 3. 결정론적 수치 풀이 & 민감도 분석: Python 솔버 연산 및 임계치 도출
- Step 4. INSA 3계층 면역 감사: 차원/경계 감사, 도메인 착시 차단, 역효과/풍선효과 탐지
- Step 5. 실행 처방 & 의사결정 가이드: 현장 즉시 집행 프로토콜 번역

---

## 3. 6대 핵심 도메인 온톨로지
- [[WIKI-MATH-HOSP01]] 병상 운영 및 재원일수 동역학 (Little Law, 요일별 보존식, 주말절벽 방어)
- [[WIKI-MATH-HOSP02]] 외래·MRI·수술실 대기행렬 병목 (Erlang-C, Kingman G/G/c 근사)
- [[WIKI-MATH-HOSP03]] 원가·손익분기점(BEP) 및 3-Bucket 시차 현금흐름 리스크
- [[WIKI-MATH-HOSP04]] 의료진 보상 및 메커니즘 디자인 (주인-대리인 IC/IR, 샤플리 밸류 다학제 배분)
- [[WIKI-MATH-BIO01]] 의료 AI(닥터아이 등) 임상시험 및 식약처 인허가 통계 (Co-primary 표본수, Net Benefit)
- [[WIKI-MATH-BIO02]] 수리생물학·안저 혈류 및 생체 동역학 (Hill 음성피드백 ODE, Poiseuille 혈류식)

---

## 4. Owner
최선종 (SUNJONG Choi)
남양주백병원 대표원장 / LCK Lab 대표
Chief Mechanism Architect & Spine Surgeon
