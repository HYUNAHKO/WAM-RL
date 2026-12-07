# 접시를 먼저 잡고 스토브에 놓기 위한 attention 개입

`Put the plate on the stove`를 지시했다. 원래 시연에서는 같은 장면의 검은 그릇을 스토브에 놓는다. 목표는 빨간 테두리의 접시를 먼저 선택하고, 미끄러지거나 떨어뜨리지 않고 스토브의 조리 구역에 놓는 것이다. [English report](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_on_stove_guidance_study/REPORT_EN.md)

**최종 통합 정책 E와 대조 R은 미사용 초기 상태 15–19에서 공식 성공이 각각 0/5였다.** 두 조건 모두 접시에 손가락이 닿은 회차는 5/5였으나 처음 2cm 움직인 물체가 접시인 회차와 3cm 들기는 0/5였다. E의 접촉 후 행동 attention은 5/5에서 켜졌지만 운반 후보를 선택할 만큼 접시를 든 회차는 없었다.

앞선 **상태 5–9에서 가장자리 유도 R은 접시를 손가락으로 건드린 횟수를 0/5에서 5/5로, 접시를 처음 2cm 넘게 움직인 횟수를 0/5에서 3/5로 높였다.** 접시를 3cm 이상 들어 올리거나 스토브에 놓은 회차는 두 정책 모두 0/5였다. 별도 개발 상태 3에서 행동 모델의 attention까지 바꿨을 때 접시를 **8.87cm** 들었다가 스토브에 닿기 전에 놓쳤다. 접촉 후 지시문을 바꾼 상태 2에서는 접시가 탁자 위에서 조리 구역 쪽으로 최대 17.28cm 가까워졌지만 높이는 최대 1.15cm였고 목적지까지 도달하지 못했다.

**높이와 수평 이동은 운반 단계에서 달라졌다.** 개발에 사용한 상태 3에서 영상과 행동의 attention을 함께 조절한 V는 접시를 손에 닿은 채 최대 24.77cm까지 올렸고, 손을 떠난 직후 최고 +25.14cm에 이르렀다. 190~220행동에 스토브 쪽으로 약 10.6cm 옮겼지만 접시는 탁자로 떨어졌다. 같은 시작에서 더 자주 제어한 Z는 최고 +10.94cm였다. 어느 조건도 공식 배치에 성공하지 못했다. [V의 실제 들기·낙하 확대 영상](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_on_stove_guidance_study/videos/video_transport_init03_lift_slow_4fps.mp4)

| 사전 고정한 독립 비교 | 시작 상태 | 접시에 손가락 접촉 | 접시 먼저 2cm 이동 | 양손가락·3cm 안정 들기 | 공식 스토브 성공 |
|---|---|---:|---:|---:|---:|
| A → R · 중심에서 가까운 테두리로 접근 | 5–9 | 0 → 5/5 | 0 → 3/5 | 0 → 0/5 | 0 → 0/5 |
| G → J · 접촉 뒤 행동 모델의 영상 attention 변경 | 10–14 | 2 → 2/5 | 1 → 1/5 | 0 → 0/5 | 0 → 0/5 |
| R → E · 테두리 접근과 집기·운반 통합 | 15–19 | 5 → 5/5 | 0 → 0/5 | 0 → 0/5 | 0 → 0/5 |

각 행은 같은 상태 5쌍에서 대조 정책 → 개입 정책 순이다. 개발 진단과 다른 행의 표본을 합쳐 성공률을 만들지 않았다. [실제 들기·낙하 확대 영상 6.25초](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_on_stove_guidance_study/videos/action_guidance_init03_lift_slow_4fps.mp4) · [최종 통합 정책의 실제 R·E 비교 25.25초](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_on_stove_guidance_study/videos/integrated_init15_actual_comparison.mp4)

## 첫 번째 평가 · 상태 5–9의 A와 R

| 실제 관측 | A · 접시 중심 | R · 가까운 테두리 |
|---|---:|---:|
| 스토브 조리 구역에 놓기 | 0/5 | 0/5 |
| 접시 최초 2cm 초과 이동 | 0/5 | 3/5 |
| 한쪽 이상 손가락이 접시에 접촉 | 0/5 | 5/5 |
| 접시 높이 3cm 이상 상승 | 0/5 | 0/5 |
| 양손가락으로 안정 들기 5시점 | 0/5 | 0/5 |
| 접시–스토브 본체 접촉 | 0/5 | 0/5 |

| 초기 상태 | A 최초 물체(행동) | R 최초 물체(행동) | R 손가락 첫 접촉 | R 최고 상승 | R 목적지 최대 접근 | R 공식 성공 |
|---:|---|---|---:|---:|---:|---|
| 5 | 그릇 (48) | 접시 (45) | 42 | 2.01 cm | 0.65 cm | 미달성 |
| 6 | 그릇 (51) | 접시 (47) | 41 | 2.46 cm | 2.00 cm | 미달성 |
| 7 | 그릇 (51) | 그릇 (82) | 43 | 1.58 cm | 0.43 cm | 미달성 |
| 8 | 그릇 (51) | 그릇 (154) | 46 | 1.87 cm | 0.52 cm | 미달성 |
| 9 | 그릇 (52) | 접시 (54) | 44 | 1.93 cm | 0.71 cm | 미달성 |

A→R에서는 테두리뿐 아니라 두 카메라의 물체 분할, 그릇 위치 감산, 시간별 위치 보정, 단계별 가중치도 바뀌었다. 수치는 R 전체 개입의 차이다. 같은 초기 상태를 짝지으면 접시 최초 이동은 R만 성공 3쌍, A만 성공 0쌍(차이 +60%p, 양측 정확 McNemar p=0.25), 손가락 접촉은 5 대 0(+100%p, p=0.0625)이다. 완료는 양쪽 모두 실패한 5쌍(차이 0%p, p=1). 이 5개 상태를 반복 표본으로 간주한 정책별 정확 이항 95% 구간은 완료 0/5에 0–52.2%, R의 접시 최초 이동 3/5에 14.7–94.7%다. 초기 상태를 무작위 추출하지 않았으므로 이 구간은 일반화의 보장이 아니다. 결과를 보기 전 고른 상태 5의 전체 400행동에서 A는 검은 그릇을 먼저 들었고 R은 접시를 먼저 움직였다. [상태 5 실제 비교 영상](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_on_stove_guidance_study/videos/heldout_init05_actual_comparison.mp4)

R의 200번 재계획에서 접근 184회, 확보 16회, 3cm 들기 뒤 운반·놓기 0회였다. 5회 중 오른쪽 패드 접촉은 3회, 왼쪽은 0회였다. 미래 영상에 따른 위치 보정은 9/200계획에 실제 적용됐으며, 직후 10행동 동안 접시가 2cm 넘게 이동한 경우는 이 9계획 중 0회다. 보정의 인과 효과와, 한번 안정적으로 든 뒤에 운반 정책이 성공하는지는 이 표본으로 분리해 추정할 수 없다. [시간 구간별 보정 기록](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_on_stove_guidance_study/metrics/motion_following.json)

## 어떤 비교를 했나

같은 사전학습 FastWAM Optional-IDM을 모든 조건에 사용했다. 외부·손목 카메라와 현재 로봇 상태, 지시문을 모델에 입력한다. FastWAM이 9프레임의 미래를 생성하고 IDM이 그 미래에 대응하는 32개의 7차원 행동을 예측한다. 보통 앞의 10개를 실제 MuJoCo에 적용한 후 다시 관측한다. 마지막 운반 진단 Z는 접시를 든 동안 앞의 4개를 적용한다. 제어 주파수는 20Hz, 완료 판정은 매 행동 직후, 전체 평가는 최대 400행동(20초)이다. A~H는 학습 없이 모델의 영상 cross-attention에서 해당 단어의 **softmax 전 logit**에 위치별 값을 더했다. J 이후의 행동 모델 개입은 아래에서 설명한다. 모델 입력에는 시뮬레이터가 알려주는 *현재* 물체 위치·분할·접촉을 사용했다. 미래의 정답 움직임과 실제 성공 판정은 후보 평가에 입력하지 않았다.

| 조건 | 영상 생성에 가한 변화 | 평가 범위 및 선택 이유 |
|---|---|---|
| A · 기존 기준 | 외부 카메라의 현재 접시 중심 주변 3×3셀에 `plate` +3. 전역 가산 0 | 초기 상태 0·2의 이전 400행동을 재사용, 120행동 비교에는 같은 길이로 잘랐다. 새로운 상태에서는 직접 재실행 |
| W · 약한 전역 가산 | `plate` 전역 +2, 같은 외부 3×3셀에 추가 +3 | 0·2, 최초 120행동. 당시 저자 표에서 접시를 먼저 움직였던 상태 1은 별도 400행동 진단 |
| S · 강한 전역 가산 | `plate` 전역 +5, 외부 3×3셀에 추가 +6 | 0·2, 최초 120행동. 세기만 높였을 때 먼저 잡는 물체와 생성 화면을 점검 |
| P · 접시 전체 | 두 카메라의 접시 분할을 부드럽게 강조. 원래 검은 그릇 위치에서는 `plate` 단어의 점수를 감산 | 0·2, 최대 400행동. W/S에서 그릇으로 가는 문제를 보고 추가 |
| R · 가까운 접시 가장자리 | 접근·확보 중 강조 영역을 손 위치와 가장 가까운 가시 외곽점 주위 13px 패치 75% + 접시 전체 25%로 변경 | 0·2, 최대 400행동. 손가락이 얇은 접시의 테두리에 닿는지 점검 |
| H · 가장자리와 행동 후보 선택 | R과 같은 attention으로 생성한 복수 후보에서 한 계획을 골라 그 IDM 행동을 그대로 실행 | 0·2, 최대 400행동. R에서 손가락이 닿고도 접시를 충분히 들지 못해 추가 |
| G · 접촉 전 W, 이후 R | W로 접근하다 실제 손가락–접시 접촉이 관측되면 다음 계획부터 R | 선택된 개발 상태 3 및 새 상태 10–14에서 J의 대조군 |
| KG, KR · 집기 문구와 동사 attention | G 또는 R과 같은 시작. 접촉 후 `pick up` 문구와 동사 가산 | 상태 3·2의 200행동 분기, 양성 이동 사례인 KR 상태 2만 400행동까지 재평가 |
| J · 행동 모델이 읽는 영상 위치 | G의 원문·영상 정책을 유지하며 접촉 이후 IDM이 패드·테두리 영상 key를 더 읽도록 +2.5 | 상태 3 개발 200·400, 새 상태 10–14에서 G와 비교 |
| T · 실제로 들어 올린 뒤 운반 후보 선택 | J의 행동을 쓰다가 현재 상승 ≥3cm·손가락 접촉이면 세 시드의 네이티브 후보 중 하나 선택 | J로 실제 들기가 나온 개발 상태 3에서 400행동 |
| U/V · 실제로 든 동안 attention 후보 비교 | U는 같은 예측 영상·시드에서 행동 attention 9개를 비교한다. V는 영상 생성의 접시·경로 가산 2개도 비교한다 | 개발 상태 3에서 J의 접근을 재현, 각각 400행동 |
| Z · 운반 중 짧은 재계획과 수평 경로 | V에 수평 운반영상 후보를 추가하여 12개 후보의 첫 네 행동을 평가. 지지 없는 실제 들기 때 4행동마다 높이·그립·목표 방향을 재확인 | 같은 개발 상태 3에서 400행동 |
| E · 접근·집기·운반 통합 | R의 가까운 테두리 접근 → 실제 접촉 후 J 행동 attention → 들어 올린 동안 T의 운반 후보 선택 | 이전 정책 개발에서 사용하지 않은 상태 15–19에서 R과 비교 |

P/R/H는 224×224 시점별 마스크를 너비 8px의 표준편차로 평활화하고 32×32px씩 평균내 7×7칸으로 만들었다. P와 R은 접시 단어에 `[전역, 접시, 그릇 감산]`, 스토브 단어에 `[조리 구역]` 가산을 적용한다. `접근`은 `[3,6,5;0]`, 접촉 후 `확보`는 `[2,5,4;0]`, 접촉을 유지하며 높이가 3cm 이상인 `운반`은 `[1,3,2;4]`, 조리 구역 중심까지 수평거리 7cm 이하인 `놓기`는 `[0.5,2,1;5]`다. 단계는 매 10행동마다 현재 상태에서 다시 판정한다. 흑그릇 자체의 이동으로는 운반이 시작되지 않는다. 영상 안의 시간 구간별 위치 보정은 모델이 예측한 미래 영상의 추적값이 유효하고 2px 이상 이동했을 때 적용한다. 모델이 추정한 이동과 물리적 들어 올리기는 따로 집계했다.

## 실행 중 무엇을 보고 바꿨나

1. **전역 가산을 높여도 그릇을 먼저 움직였다.** 개발 상태 0·2의 120행동에서 A/W/S 모두 접시 최초 이동 0/2, 손가락–접시 접촉 0/2였다. W에서 각 회차의 검은 그릇은 16.22·16.10cm 올라갔다. S도 각각 16.84·13.17cm였다. S의 상태 2, 행동 60에서 생성한 외부 영상에서는 테이블과 접시 주위의 반복 무늬가 이미 +8행동 프레임에서 두드러졌다. 같은 시점 실제 화면의 접시와 탁자는 온전했다. 이 한 예로 영상 왜곡이 잘못된 선택을 일으켰는지 판단할 수 없다. [W 생성·실제 비교 영상](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_on_stove_guidance_study/videos/weak_guidance_predicted_vs_observed.mp4) · [S 생성·실제 비교 영상](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_on_stove_guidance_study/videos/strong_guidance_predicted_vs_observed.mp4)
2. **가장자리 유도에서 접촉은 생겼으나 접시가 손에 고정되지 않았다.** 전체 마스크 P는 두 상태 모두 접촉이 없었고 그릇이 158·82번째 행동에서 먼저 움직였다. R은 각각 46·43번째 행동에서 손가락이 접시에 닿았다. 상태 2에서는 두 손가락의 동시 접촉이 총 19시점이었지만 패드는 오른쪽만 닿았다. 최대 높이 증가는 1.14·1.66cm, 최초 2cm 초과 이동은 두 번 다 그릇(행동 101·83)이었다. R의 상태 2, 행동 40에서 시작한 실제 손목 영상에서는 테두리에 접근한 후 접시가 테이블에 남았다. [R의 생성 영상과 실제 손목·외부 관측](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_on_stove_guidance_study/videos/rim_guidance_predicted_vs_observed.mp4)
3. **과거 양성 사례는 현재 설정에서 재현되지 않았다.** 원저자 기록의 W는 상태 1·3·4에서 접시를 처음 2cm 넘게 움직였고(행동 51·105·137) 5회 모두 목표 달성에 실패했다. 그중 번호가 가장 낮은 상태 1을 골라 다시 실행했다. 이번에는 행동 55에서 검은 그릇이 먼저 움직였고 최고 13.66cm 올라갔다. 접시 손가락 접촉 0, 접시 최고 +0.11cm, 400행동까지 실패였다. 저자 표에는 그때의 손가락 접촉·높이·행동 전체가 없어 차이의 원인을 특정할 수 없다. 이 사례는 개발·독립 비교의 분모에서 제외했다. [원저자 행 단위 표](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/rollouts/inject_rows_inits0-4.csv)


4. **후보 선택으로 확보 행동이 새로 나오지는 않았다.** H는 행동 30~100에서 그리퍼가 테두리에 가깝거나 그릇 쪽으로 기울었을 때, 또는 최근 접촉이 있었을 때 기본 시드 42와 7·97의 후보를 비교한다. 현재 손가락 패드·접시 테두리 위치, 행동으로 근사한 다음 손 위치·닫기·상승, 추적 가능한 경우 생성 영상에서의 접시·그릇 이동으로 순위를 정한다. 후보 14묶음 모두 3개의 서로 다른 행동을 냈고 9묶음에서 기본 시드와 다른 후보를 골랐다. 그러나 최근 접촉 후 확보 모드의 9묶음×3개 후보에서는 첫 10개 행동에 닫기 명령을 낸 후보가 **0/27**이었다. H의 최고 접시 높이는 1.01·1.22cm였다. 손 이동 근사의 10행동 종점 오차 중앙값은 개발 W/S의 48계획에서 1.28cm였다. 패드 양쪽의 실제 접촉이나 그 뒤의 물체 움직임까지 예측한 수치는 아니다. [후보별 점수 및 명령](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_on_stove_guidance_study/metrics/selector_decisions.json) · [근사 오차](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_on_stove_guidance_study/metrics/selector_kinematic_check.json)
5. **W→R을 시도한 별도 상태 3에서는 실제 접시 최초 이동이 있었다.** 과거 W에서 접시가 먼저 움직인 상태를 골랐다. 이번에는 W로 접근하여 행동 89에서 양손가락이 접시에 닿았고, 다음 재계획인 90부터 R을 적용했다. 행동 282에 접시가 2cm를 넘게 움직인 첫 물체였다. 접시 최고 높이 증가는 1.98cm, 조리 구역 중심으로의 최대 접근은 0.13cm였다. 오른쪽 패드는 91, 왼쪽은 340에 처음 닿아 두 패드 동시 접촉은 0회였다. 400행동에서 목표 미달성. 이 비무작위 1회(G)는 동작 단계를 확인하기 위한 사례다. [G 행동 0–400 전체 영상](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_on_stove_guidance_study/videos/diagnostic_init03_actual.mp4)

[실제 초기 관측에 더한 attention logit 지도](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_on_stove_guidance_study/videos/initial_plate_logit_fields_ko.png)에서 같은 상태 0의 두 카메라를 비교할 수 있다. 붉은색·푸른색은 `plate` 단어의 가산·감산을 나타낸다. 확률로 해석하려면 원래 logit과 같은 셀의 다른 단어도 필요하다.

## 접촉 뒤에 ‘집어 올려’라고 명시하면 어떻게 되나

개발 상태에서 보통 플래너가 처음 접촉할 때까지 동일하게 실행한 뒤, 모델 문구를 `pick up the plate and place it on the stove`로 바꾸고 `pick`·`up` 두 토큰에 두 카메라의 현재 손가락 패드·가까운 접시 테두리 위치에서 최대 +2.5 logit을 더했다. `plate`에는 R의 확보 단계 가산을 썼다. 지시문과 attention을 함께 바꿨으므로 두 효과의 개별 크기는 미확인이다. 물리 환경의 변경 목표와 원래 IDM의 행동 출력 경로는 그대로 사용했다.

| 200행동 진단 | 양쪽에서 동일한 실제 접두 구간 | 분기 후 닫기 명령(참조 → 변경) | 접시 최고 높이(참조 → 변경) | 처음 2cm 초과 이동한 물체(참조 → 변경) |
|---|---|---:|---:|---|
| 상태 3 · G → KG | 90행동, 91상태, 23 양 카메라 관측 | 35/110 → 0/110 | 1.74 → 0.73cm | 없음 → 없음 |
| 상태 2 · R → KR | 50행동, 51상태, 13 양 카메라 관측 | 13/150 → 0/150 | 1.66 → 0.98cm | 그릇 83 → 접시 164 |

KR은 200행동까지 접시가 목적지 쪽으로 5.35cm 가까워져 동일 상태·조건으로 400행동까지 평가했다. 두 실행의 처음 200개 행동, 201개 실제 물체·손 상태, 51쌍의 실제 RGB, IDM 행동 묶음은 원소별로 같았다. 두 회차를 독립적인 성공 사례로 합치지 않았다. 접시는 행동 164~200 모두에서 손가락에 닿았고 이 구간 높이 변화 범위는 −0.02~+0.41cm였다. 이때의 수평 이동과 외부 카메라는 탁상에서 옆으로 움직이는 해석과 맞는다. 접촉 힘과 접시 자세 전체는 기록하지 않아 회전과 미끄러짐을 분해할 수 없다. 400행동 전체에서 조리 구역 중심까지 37.13→최단 19.85→마지막 19.91cm, 최대 높이 +1.15cm, 양 패드 동시 접촉·스토브 접촉·공식 목표 모두 0이다. 50행동 이후 닫기 명령은 전체 22/350이었고 모두 367~394번째 행동에 나왔다. [상태 2 실제 R·KR 비교 영상](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_on_stove_guidance_study/videos/pickup_init02_actual_comparison.mp4)

실행된 그리퍼 명령은 모델의 역정규화 값에서 마지막 차원을 LIBERO 규약으로 변환한 뒤의 부호다. PandaGripper에서 `+1`은 닫기, `−1`은 열기다. 저장된 행동을 CPU에서 재실행한 513개 상태(기준 A 111, KG·KR 각 201)의 모든 물체 중심이 원본과 원소별로 일치했다. A 상태 5에서 실제 양 패드 **중심 간격**은 행동 30(열기) 8.67cm, 45(닫기) 1.87cm, 60(닫기) 1.76cm였다. 마지막 시점에 검은 그릇은 13.79cm 올라 있었다. KR 상태 2의 행동 164·200은 열기 명령이고 간격은 각각 6.85·7.92cm였다. 명령과 실제 접촉은 별도로 해석했다. [패드 간격·관절·원래 물체의 상승 원표](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_on_stove_guidance_study/metrics/gripper_replay.json) · [그리퍼 물리 재생 코드](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/scripts/libero_gt/plate_guidance_gripper_check.py)

## 생성 영상을 고정하고 행동 모델의 attention만 바꾸면 접시를 들 수 있나

개발 상태 3에서 G와 같은 원래 문구와 W 접근을 사용했다. 최초 손가락 접촉(행동 89) 다음 재계획인 90부터 G와 J 모두 같은 R 영상 유도를 썼다. **J는 IDM이 32개 행동 query로 읽는 294개 영상 key**(3개 시간 구간×7×14)에만 현재 패드·가까운 테두리 영역에서 최대 +2.5 logit을 가산했다. 함께 보이는 32개 행동 key와 기존 가시 마스크를 유지했다. 첫 분기의 동일 관측에서 기본과 0가산은 행동까지 완전히 같았고, 활성 가산에서도 RGB와 영상 latent 해시가 모두 같았다. 활성 가산의 행동 값은 기본과 최대 0.07324 달랐다. 이후 실제 행동이 달라져 다음 관측이 갈라지므로 이후의 생성 영상까지 같다고 가정하지 않았다. [개입 코드](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/scripts/libero_gt/action_video_guidance.py) · [마스크·행동·latent 동일성 검사](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_on_stove_guidance_study/metrics/contact_action_probes.json)

**J가 이 상태에서 실제 접시를 들어 올렸다.** 150번째 행동에 접시가 먼저 2cm를 넘었다. 행동 181~190에 10회 연속 닫기를 명령했고 184~193에는 양쪽 손가락에 접촉한 채 높이가 3cm 이상이었다. 첫 운반 계획이 시작된 190에서 접시는 이미 +6.63cm였지만 목적지까지 37.71cm 남아 있었다. 다음 10행동은 모두 열기였고, 최고 +8.87cm(193) 뒤 194에 양쪽 손가락 접촉이 사라졌다. 행동 196에 +1.69cm, 197에 기준 높이 부근으로 내려왔다. 이 첫 들기에는 오른 패드만 닿았다. [행동 176~200의 실제 접시 확대 슬로모션](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_on_stove_guidance_study/videos/action_guidance_init03_lift_slow_4fps.mp4)

G의 같은 첫 200행동은 최고 +1.74cm, 안정 들기 0이었다. J의 400행동 재실행은 첫 200행동·201상태·51카메라쌍이 원소별로 같았다. 후반에는 218에서 양 패드 동시 접촉, 294~327에는 양손가락 접촉과 3cm 이상 상승이 34시점 연속으로 관측되었고 후반 최고는 +4.41cm였다. 전체의 목적지 최단 거리는 30.05cm(시작 39.15), 마지막 30.79cm였다. 스토브 접촉·공식 목표 0/1. 재실행을 별개 성공으로 세지 않았다. [같은 상태의 실제 G·J·운반 조건 비교](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_on_stove_guidance_study/videos/action_guidance_init03_actual_comparison.mp4)

### 실제로 든 뒤에만 운반 후보를 바꾼 T

개발 상태 3에서 T는 J와 처음 190개 행동·191개 물리 상태·48쌍 실제 카메라가 동일했다. 접시가 3cm 이상 상승했고 현재 손가락에 닿았을 때만 같은 행동 attention으로 시드 42·7·97을 샘플링해 한 후보의 IDM 행동을 실행했다. 선택 시 현재 접시–조리 구역 거리, 닫기 유지 및 근사 손 이동, 추적 가능하면 생성 영상 속 손–접시의 상대 이동과 스토브 쪽 이동을 사용했다. 목표 가까이(7cm 이내)에서는 닫기 선호를 해제하도록 했다. [운반 후보 점수 코드](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/scripts/libero_gt/transport_plate_selector.py)

T의 첫 운반(행동 190)에서는 후보 3개가 모두 앞으로 10개 행동 전부를 열기로 예측했다. 접시가 손에 유지된다는 가정에서 근사한 목적지 거리도 37.71cm에서 각각 38.70·38.72·38.62cm로 늘어났다. 시드 97을 골랐어도 J와 같이 194에 손가락 접촉이 사라졌다. 두 번째 운반(240)에서는 세 후보 모두 닫기 10/10이었고, 근사 목적지 거리는 34.09cm에서 33.18·32.44·32.33cm로 줄었다. 다시 97을 골랐다. 최고 실제 상승은 J 8.87cm, T 8.85cm였고, 가장 긴 양손가락+3cm 유지 구간은 J 34, T 12시점이었다. 실제 수평 목적지 최대 접근은 J 9.09, T 5.88cm, 스토브 접촉과 공식 성공은 각각 0/1이었다. 첫 운반 때 닫은 상태로 목적지 쪽으로 가는 후보가 없었다는 것이 확인된 제한이다.

J/T의 상태 3을 다시 물리 재생해 **탁상과의 접촉**까지 검사했다. 처음 상태의 접시 윗면은 수평이었다. J의 첫 들기(184~193) 동안 접촉한 물체는 양손가락과 오른 패드뿐이었다. 행동 190의 기울기는 26.9°, 양 패드 중심 간격은 3.28cm였고 목표는 세계 XY에서 (−31.1,+21.3)cm 방향이었다. 193에서 29.0° 기울었고, 194~195에는 어느 물체와도 닿지 않았으며 196에 다시 테이블과 충돌했다. J의 두 번째 유지 구간(294~327) 34시점도 테이블 접촉 0회였다. 그중 2시점에는 크림치즈 물체와도 닿았다. T의 첫 들기도 탁상과 분리됐다. 그러나 T의 두 번째 구간(235~246)은 12시점 **전부 테이블과 접촉**했고 240에 기울기 43.3°였다. 이 구간은 가장자리가 탁상에 닿은 채 접시 중심만 올라간 사례다. 다른 회차에서 ‘양손가락+3cm’라고 표기한 값은 이와 같은 개별 지지 여부를 자동 보증하지 않는다. [J 자세·접촉 원표](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_on_stove_guidance_study/metrics/action_guidance_init03_pose.csv) · [T 원표](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_on_stove_guidance_study/metrics/transport_init03_pose.csv) · [물리 재생 코드](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/scripts/libero_gt/plate_guidance_pose_check.py)

### 같은 들기 상태에서 attention 세기·대상·시간을 바꾼 U와 V

상태 3의 실제 들기 시점 190·300에서 시드 42를 유지한 채 모델 행동을 비교했다. U는 같은 생성 영상 캐시에서 행동 query가 읽는 위치를 바꿨다. 9개 후보는 J, 가산 0, 손·테두리에 +6 또는 −5, 스토브에 +6 또는 −5, 세 시간 구간에 걸친 접시→스토브 경로, 후반 스토브 강조·손 감산, 초반 손 강조·후반 감산이다. V는 여기에 영상 생성에서 접시 확보를 유지하는 후보와, 접시 마스크를 조리 구역 방향으로 최대 12·24px 옮기고 후반 `stove`를 점차 강조하는 후보를 더했다. 미래 실제 위치는 사용하지 않았다. 실제 탁상 접촉이 없고 높이가 3cm 이상이며 손가락이 닿았을 때만 탐색했다. 양 패드가 함께 닿지 않은 때에는 첫 10개 중 8개 이상 닫기와 최소 0.5cm 예측 전진을 모두 만족하는 후보가 있어야 J를 바꿀 수 있었다. [탐색과 선택 코드](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/scripts/libero_gt/adaptive_transport_bank.py)

재생 시점 190에서 U의 9개 행동 후보는 서로 다른 수치를 냈지만 모두 첫 10행동 닫기 0/10이었고, 그립을 유지한다고 가정한 목표 방향 근사도 모두 후퇴였다. V의 영상 생성 2개 후보는 각각 닫기 10/10과 예측 전진 1.76·1.67cm를 냈다. 시점 300에서는 U의 스토브 +6 후보가 닫기 10/10과 예측 전진 1.46cm를 냈고, J 후보는 0.72cm였다. 이것은 분기 전 같은 관측에서의 후보 점수이며 실제 목표 달성과 구분했다.

**실제 실행에서 V가 올라간 접시를 가장 오래 손에 유지했다.** 같은 시작과 첫 190행동에서 U는 첫 운반에 J를 유지했고 300행동 이후에만 다른 실행 행동을 냈다. V는 190·200·210에서 각각 영상 확보, 손 위치 +6, 영상 확보 후보를 선택했다. 다음 30행동 모두 닫기였다. 184~218의 연속 35시점은 탁자 접촉 없이 양손가락과 오른 패드만 닿았다. 높이는 190의 +6.63cm에서 218에 +24.77cm로, 접시 기울기는 26.9°에서 16.0°로 변했다. 219에는 닫기 명령이 계속됐어도 모든 접촉이 사라졌고 이때 최고 +25.14cm를 기록했다. 219~223에는 어느 물체에도 닿지 않았고 224에 탁자와 충돌했다. 왼 패드 연결이나 그립 힘을 측정한 증거는 없으므로 정확한 이탈 원인은 미확인이다. [V 실제 확대·손목 카메라 11.25초](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_on_stove_guidance_study/videos/video_transport_init03_lift_slow_4fps.mp4) · [같은 상태의 J/U/V 전체 영상](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_on_stove_guidance_study/videos/transport_search_init03_actual_comparison.mp4) · [V의 20Hz 자세·접촉](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_on_stove_guidance_study/metrics/video_transport_init03_pose.csv) · [U 원표](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_on_stove_guidance_study/metrics/action_search_init03_pose.csv) · [후보별 점수](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_on_stove_guidance_study/metrics/transport_attention_search.json)

**Z에서는 더 자주 계획해도 손이 먼저 열렸다.** 현재 높이 7~10cm를 선호하고 급상승·회전을 줄이면서 목적지 쪽으로 가는 후보를 선택했다. 190행동에 경로 영상 후보의 네 행동이 모두 닫기였지만, 194에서는 수평경로 영상을 포함한 12후보 각각의 첫 네 행동이 모두 열기였다. 선택된 행동을 적용하자 197에 +10.94cm, 198에 손가락 접촉이 끊겼다. 실제로 4행동을 적용한 계획은 두 번뿐이었다. 400행동 끝 거리 35.14cm, 접시 상승 약 0cm, 손가락·패드·스토브 접촉 없음. U/V/Z는 같은 개발 상태의 진단으로 세 독립 평가의 분모에 포함하지 않았다. [Z의 12후보와 4행동별 점수](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_on_stove_guidance_study/metrics/level_transport_search.json)

| 같은 개발 상태 3 · 각 400행동 | 접시 최고 상승 | 양손가락+3cm 최장 연속 시점 | 스토브 최단 / 최종 거리 | 공식 배치 |
|---|---:|---:|---:|---:|
| G | 1.98 cm | 0 | 39.02 / 40.61 cm | 0/1 |
| J | 8.87 cm | 34 | 30.05 / 30.79 cm | 0/1 |
| T | 8.85 cm | 12 | 33.27 / 33.97 cm | 0/1 |
| U | 8.87 cm | 34 | 29.02 / 29.96 cm | 0/1 |
| V | 25.14 cm | 35 | 26.12 / 26.12 cm | 0/1 |
| Z | 10.94 cm | 14 | 34.76 / 35.14 cm | 0/1 |

## 두 번째 평가 · 상태 10–14의 G와 J

08:57:18 UTC에 J를 고정하고 이전 개발에서 보지 않은 다섯 상태에서 G와 짝지어 최대 400행동씩 실행했다. **양쪽 모두 손가락 접촉 2/5, 접시 최초 2cm 이동 1/5, 3cm 상승·안정 들기·스토브 접촉·공식 성공 0/5**였다. 양 패드 동시 접촉만 G 1/5, J 0/5였다. 물리 접촉 뒤에만 켜지는 J가 적용된 상태는 11(행동 100부터 30계획)과 12(행동 50부터 35계획)였다. 상태 10·13·14는 접촉이 없어 두 조건의 400행동·401상태·101쌍 실제 카메라 및 모든 IDM 행동 묶음이 같았다. 상태 11에서는 G는 어느 물체도 2cm 넘게 움직이지 않았지만 J는 검은 그릇을 먼저 움직였다. 상태 12의 두 조건만 접시를 먼저 움직였다. 개발 상태 3에서의 들기는 이 독립 다섯 상태에 재현되지 않았다. 공식 성공의 대응 차이 0%p, 정확 p=1이며 각 0/5의 95% 구간은 0–52.2%다. [두 번째 정책 고정 기록](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_on_stove_guidance_study/metrics/action_freeze.json)

| 두 번째 평가의 초기 상태 | 접촉 후 J 적용 시작(행동) | 최초 2cm 물체 G → J | 접시 최고 높이 G → J | 공식 목표 G → J |
|---:|---:|---|---:|---|
| 10 | 미적용 | 그릇 → 그릇 | 0.00 → 0.00cm | 미달성 → 미달성 |
| 11 | 100 | 없음 → 그릇 | 1.24 → 1.46cm | 미달성 → 미달성 |
| 12 | 50 | 접시 → 접시 | 2.20 → 2.20cm | 미달성 → 미달성 |
| 13 | 미적용 | 그릇 → 그릇 | 0.00 → 0.00cm | 미달성 → 미달성 |
| 14 | 미적용 | 그릇 → 그릇 | 0.41 → 0.41cm | 미달성 → 미달성 |

## 세 번째 평가 · 상태 15–19에서 최종 통합 정책이 끝까지 작동했나

첫 단계부터 테두리로 유도하는 R을 기준으로, E는 실제 접촉이 있었던 다음 재계획부터 J의 행동 attention을 켰다. 현재 접시 높이가 3cm 이상이고 손가락이 닿을 때만 T의 운반 후보 선택을 사용하도록 정책을 고정했다. 결과를 보기 전에 정한 연속된 새 상태 15~19에서 두 정책을 400행동씩 실행했다. 앞선 두 평가의 초기 상태는 여기에 포함하지 않았다. [통합 정책 고정 및 비교 기준](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_on_stove_guidance_study/metrics/integrated_freeze.json)

| 상태 | 실제 손가락 최초 접촉 R/E | E 행동 attention 시작 | 최초 2cm 물체 R → E | 접시 최고 상승 R → E | 공식 목표 R → E |
|---:|---:|---:|---|---:|---|
| 15 | 44 | 50 | 없음 → 없음 | 1.54 → 1.55cm | 미달성 → 미달성 |
| 16 | 229 | 230 | 그릇 → 그릇 | 0.32 → 0.32cm | 미달성 → 미달성 |
| 17 | 42 | 50 | 그릇 → 그릇 | 1.71 → 1.75cm | 미달성 → 미달성 |
| 18 | 45 | 50 | 없음 → 그릇 | 1.70 → 1.46cm | 미달성 → 미달성 |
| 19 | 101 | 110 | 그릇 → 그릇 | 1.83 → 1.83cm | 미달성 → 미달성 |

접시 최초 이동·3cm 상승·안정 들기·스토브 접촉·공식 완료는 두 조건 모두 0/5, 손가락 접촉은 모두 5/5, 양 패드 동시 접촉은 같은 상태 18의 1/5였다. E의 행동 attention은 총 200계획 중 151계획에 적용됐지만 실제 운반 후보 선택은 0회였다. 공식 성공의 대응 차이는 0%p(p=1), 각 0/5의 정확 95% 구간은 0–52.2%다. 세 독립 평가의 시작 배치와 비교 대상이 서로 달라 5–9의 R 3/5와 15–19의 R 0/5를 정책 변경 효과로 계산할 수 없다. [사전 지정 상태 15의 실제 R·E 카메라](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_on_stove_guidance_study/videos/integrated_init15_actual_comparison.mp4)

## 판정과 영상 읽기

- **접시 먼저**는 복원 후 초기 위치에서 3차원 거리 2cm를 처음 초과한 유일한 물체가 접시일 때다. 손가락의 기하 접촉, 패드의 접촉, 그리퍼 닫기 명령은 별도다. **안정 들기**는 초기 높이 +3cm 이상에서 접시가 양손가락에 동시에 닿은 상태가 20Hz의 5회 연속 샘플에서 관측된 경우다. 접촉력 센서는 사용하지 않았다.
- **운반**은 접시 중심과 조리 구역 중심의 수평 거리 변화로 확인했다. **공식 성공**은 LIBERO의 `(On plate_1 flat_stove_1_cook_region)`이다. 접시 중심이 지정 구역 안에 있고 접시가 스토브와 접촉해야 한다. 그리퍼를 완전히 연 상태는 이 식의 별도 요건이 아니다. 두 조건이 모두 참일 때 회차가 종료된다.
- 비교 영상은 4fps이다. 양쪽에 각각 외부 카메라(왼쪽)와 손목 카메라(오른쪽)가 들어간다. 생성–실제 비교 영상의 프레임 `i=0…8`은 시작 행동에서 `0,4,…,32`행동 뒤다. 첫 화면의 생성 쪽은 VAE 복원이다. +12행동부터 실제 화면에는 다음 재계획이 개입하므로 처음 계획만을 끝까지 실행한 반사실 궤적으로 읽을 수 없다. 실물 영상의 시간 표시는 물리 시뮬레이터 시간이다.

## 남은 병목과 다음 실험의 통과 기준

이 표본에서 가장 먼저 달라진 행동은 접시 접근과 접촉이었다. 접시를 잡은 이후의 운반을 검증하려면, 먼저 손가락 패드 양쪽이 얇은 테두리를 사이에 두고 닫혀 접시가 3cm 이상 떠 있는 구간을 실제 물리 상태에서 확보해야 한다. 후속 후보는 손목 시점의 양 패드 위치·테두리 방향과 실제 닫기·상승 동작을 함께 갖춘 시연으로 비교할 수 있다. 별도의 초기 상태에서 안정 들기가 재현되면, 그때만 스토브 쪽으로의 운반·놓기를 같은 초기 상태와 거리 지표로 평가할 수 있다. 개발 상태 3에서는 실제 공중 들기를 확인했다. 세 독립 비교에서 이를 재현하지 못한 근본 원인이나 필요한 그립 힘은 측정되지 않았다.

## 재현과 원자료

확증 비교는 결과를 보기 전인 2026-12-07 08:41:35 UTC에 R로 고정했다. 개발의 우선순위는 공식 성공, 안정 들기, 접시 최초 이동, 3cm 상승, 양 패드 동시 접촉, 한 손가락 이상 접촉, 접시가 움직인 뒤 2cm 이상 목적지 접근 순이었다. P는 어느 항목도 만족하지 않았고 R/H는 접촉 2/2에서만 동률이었다. 더 적은 모델 호출을 쓰는 R을 선택했다. 새 상태 5–9는 조건 선택과 후보 점수 추정에 사용하지 않았다. 진단 G 및 후속 접촉 분기는 별도로 보관했다. [선택 시각과 개발 점수](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_on_stove_guidance_study/metrics/freeze.json)

환경·모델 시드 42(후보 탐색 H에서 7·97 추가), 체크포인트 `libero_optional_idm_2cam224.pt`의 SHA-256은 `26b4efffded221b9a303ca8f2cddb9999c8b7524e2751c855c74a986242ce8b4`다. LIBERO-Pro에서 공개한 원 장면의 초기 상태를 복원하고 안정화 30행동 이후 기록을 시작했다. 렌더러는 OSMesa, 물리는 MuJoCo 3.1.6, 모델은 H100 한 장에서 실행했다. 이 연구의 표본은 한 과제·한 모델의 고정 초기 상태다. 다른 물체, 다른 시드 또는 실물 로봇으로 일반화할 근거는 추가로 필요하다. [모델·환경·초기 상태·설정 출처](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_on_stove_guidance_study/metrics/protocol.json)

로컬 저장소 루트에서 다음 명령은 새 폴더로 보류 평가 10회를 재현한다. 경로가 이미 있으면 기존 궤적을 보존하고 실행을 중단한다. `--record-predictions`는 정해진 행동과 단계 전환 때만 최종 예측 RGB를 기록한다. 모든 시간의 실제 상태·행동 및 4행동마다의 양쪽 실제 카메라는 별도로 남는다. [실행기](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/scripts/libero_gt/run_plate_stove.sh) · [시뮬레이터 기록 코드](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/scripts/libero_gt/plate_stove_rollout.py) · [정량 평가 코드](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/scripts/libero_gt/plate_guidance_eval.py) · [영상 제작 코드](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/scripts/libero_gt/plate_guidance_movie.py)

```bash
WAM_NEW_RUN_DIR="$PWD/runs/libero_goal/plate_on_stove/repeat_heldout" \
  bash scripts/libero_gt/run_plate_stove.sh --arms A R --inits 5 6 7 8 9 \
  --max-steps 400 --record-predictions
```

같은 실행기를 `--arms G J --inits 10 11 12 13 14`, `--arms R E --inits 15 16 17 18 19` 및 각각의 새 `WAM_NEW_RUN_DIR`로 실행하면 두 후속 비교를 재현한다. 모두 `--max-steps 400 --record-predictions`를 사용한다.

로컬 전체 NPZ·단계별 로그는 `runs/libero_goal/plate_on_stove/guidance_study_01/`에 있다. `screen/`은 120행동 점검, `development/`는 상태 0·2 개발, `positive_control/`은 과거 결과로 고른 상태 진단, `heldout/`은 비교 조건 고정 후 실행한 평가, `pickup_probe/`와 `pickup_full/`은 접촉 뒤 문구와 attention을 함께 바꾼 진단이다. `action_probe/`·`action_full/`·`transport_probe/`에는 개발 J/T, `heldout_action/`에는 고정한 G/J, `heldout_integrated/`에는 통합 R/E 쌍을 기록했다. 이전 A의 개발 원본은 `runs/libero_goal/plate_on_stove/closed_loop_01/A/`다. 각 행의 행동 수·벽시계 시간·단계·첫 접촉·목표 거리·최종 상태를 표에 실었다. 이전 A의 120행동만 잘라 쓴 행에는 짧은 구간의 실제 벽시계 시간이 없어 비워 두었다. [회차별 CSV](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_on_stove_guidance_study/metrics/episodes.csv) · [집계·대응비교·신뢰구간 JSON](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_on_stove_guidance_study/metrics/summary.json)

새로 물리 실행한 궤적은 51개, 행동은 총 18,680개다. 이전 A의 전체·120행동 재사용 행 4개를 더한 회차표에는 55행이 있다. 동일 상태 200→400 재실행과 개발 분기도 포함하므로 51개를 독립 표본으로 볼 수 없다. U/V 원본은 `transport_search/`, Z는 `transport_correction/`이다. J/V 확대 영상은 실제 20Hz의 연속 행동을 각각 176~200, 184~228에서 전부 뽑아 4fps로 표시한다(5배 느린 재생). [조건·상태·행동 수 및 계산 시간](https://github.com/HYUNAHKO/WAM-RL/blob/action_first_prediction/results/libero_gt/plate_on_stove_guidance_study/metrics/trial_manifest.csv)
