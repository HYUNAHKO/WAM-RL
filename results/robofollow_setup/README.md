# RoboFollow 초기 실행 점검과 논문 비교 자료

모델 재학습 전에 시뮬레이터, 정책 호출, 평가 기록 저장이 되는지 확인한 자료다. 각 실행의 `run.json`에는 설정, `results.json`에는 에피소드별 기록, `summary.json`에는 집계가 있다.

| 실행 | 확인할 수 있는 내용 |
|---|---|
| [정지 정책 · L0](l0_hold_policy/run.json) | Scene 2에서 한 과제, 한 에피소드의 초기 평가 설정 |
| [정지 정책 · L1](l1_hold_policy/run.json) | 더 큰 빨간 물체를 고르는 조건에서 정지 정책을 평가한 기록 |
| [정지 정책 · T1](t1_hold_policy/run.json) | 빨간 원기둥 과제를 T1 이름으로 실행한 기록 |
| [시뮬레이터 연결](simulator_connection/sim/run.json) | 지시문을 뒤섞은 L1 설정에서 평가 경로를 확인한 한 에피소드 |
| [논문 수치와 당시 발표 초안](paper_reference/scene2_reported_scores.json) | L0~L3 `reported`는 기존 보고 수치다. 자체 평가 필드 `ours`는 비어 있다. |

공개 체크포인트로 실제 세 과제를 평가한 결과는 [RoboTwin 검증](../phase3/phase3_sanity.json)에서 볼 수 있다.
