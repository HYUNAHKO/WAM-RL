# 접시를 스토브 위에 놓기 · IDM 실제 시뮬레이션

같은 LIBERO-Pro 초기 상태에서 접시만 강조한 A, 접시와 스토브 조리 영역을 각각 강조한 B, 모델이 예측한 접시 이동도 반영한 C를 비교한다. 세 조건 모두 Optional-IDM이 최종 영상으로부터 예측한 행동을 시뮬레이터에 적용한다. 32개 행동 중 앞 10개를 실행한 뒤 재관측한다. 조리 영역에 접시가 놓이면 성공하며, 최대 400개 행동을 실행한다.

| 찾는 자료 | 내용 |
|---|---|
| [실험 설계와 세 조건](../../../notes/plate_stove_idm_request_ko.md) | 각 단어가 어느 공간과 시간에 영향을 주는지와 성공 기준 |
| 시뮬레이션 실행기 · `scripts/libero_gt/plate_stove_rollout.py` | 두 카메라, 매 스텝의 위치·접촉·목표 상태, 실제 실행 행동 저장 |
| 결과 집계 · `scripts/libero_gt/plate_rollout_eval.py` | 같은 초기 상태끼리 성공 비교, 첫 움직임·3cm 상승·목표 거리 |
| 비교 영상 만들기 · `scripts/libero_gt/plate_rollout_movie.py` | 세 조건의 실제 외부·손목 카메라를 같은 시각에 재생 |

`metrics/`에는 완료된 에피소드의 지표, `videos/`에는 초기 상태별 실제 실행 영상을 보관한다. 로컬 원자료와 모델·시뮬레이터 로그는 저장소 루트 기준 `runs/libero_goal/plate_on_stove/closed_loop_01/`에 있다. 예를 들어 `A/init00.npz`는 A의 첫 초기 상태다. 아래의 이전 연구 결과는 이번 재실행과 표본이 다르다. [이전 N4 실험](../rollouts/inject_report_inits0-4.txt) · [한 관측에서 생성한 attention 영상](../attention_video/plate_on_stove_attention_delta_4fps.mp4)
