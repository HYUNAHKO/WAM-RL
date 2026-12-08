# 위치를 바꾼 치즈의 시간·공간 attention

하나의 관측에서 행동과 영상을 추론한 진단. 움직임 차이는 원장에 명시된 기준 조건과의 차이이고, 공식 배치 성공과 별개다.

| 생성 조건 | 비교 기준 | 32행동 최대 차 | 첫 10 XYZ 최대 차 | 첫 10 닫기 |
| --- | --- | --- | --- | --- |
| native | identity | 0.0 | 0.0 | 0 |
| identity | identity | 0.0 | 0.0 | 0 |
| temporal_roi_zero | identity | 0.0 | 0.0 | 0 |
| temporal_roi | identity | 0.02197265625 | 0.0146484375 | 0 |

**공개 원장·비교 자료**

- [원 추론 및 카메라별 수치](../../same_observation_video_controls.json)

**이 체크아웃의 원자료** · 아래 경로는 저장소 루트 기준이다.

- `runs/libero_goal/plate_on_stove/placement_search_01/development/idm_cheese_position_dev0/actual.npz`

같은 공식 치즈 교환 장면에서 물체 이름만 바꾼 별도 진단은 로컬 `runs/libero_goal/plate_on_stove/placement_search_01/development/cheese_language_sensitivity_3obs/metrics.json`에 있다. 세 개의 실제 관측에서 모델 행동을 비교했으며 별도의 400행동 성공률 평가는 하지 않았다.
