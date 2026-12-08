# Optional-IDM의 P&P·15단계·국소 복원·FreeTraj 비교

하나의 관측에서 행동과 영상을 추론한 진단. 움직임 차이는 원장에 명시된 기준 조건과의 차이이고, 공식 배치 성공과 별개다.

| 생성 조건 | 비교 기준 | 32행동 최대 차 | 첫 10 XYZ 최대 차 | 첫 10 닫기 |
| --- | --- | --- | --- | --- |
| native | identity | 0.0 | 0.0 | 0 |
| identity | identity | 0.0 | 0.0 | 0 |
| paper_i2v | identity | 0.1318359225988388 | 0.098876953125 | 0 |
| dense_ode | identity | 0.0128173828125 | 0.0128173828125 | 0 |
| object_motion | identity | 0.003662109375 | 0.003662109375 | 0 |
| trajectory_noise | identity | 0.00732421875 | 0.0054931640625 | 0 |

**공개 원장·비교 자료**

- [원 추론 및 카메라별 수치](../../same_observation_video_controls.json)

**이 체크아웃의 원자료** · 아래 경로는 저장소 루트 기준이다.

- `runs/libero_goal/plate_on_stove/placement_search_01/development/idm_same_obs_3/actual.npz`
