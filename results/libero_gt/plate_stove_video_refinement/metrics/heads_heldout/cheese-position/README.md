# DPO 보류 · 공식 치즈 위치 교환, 상태 6–8

같은 시드 42에서 원본, 1쌍 학습, 5쌍 학습을 비교. 한 상태 안에서 세 정책이 같은 물리 리셋에서 시작한다.

| 상태 | 정책 | 공식 목표 | 행동 | 원본 궤적 |
| --- | --- | --- | --- | --- |
| 6 | head_reference | 실패 | 400 | `original/head_reference/init06/seed42.npz` |
| 6 | head_trained | 실패 | 400 | `original/head_trained/init06/seed42.npz` |
| 6 | head_multi | 실패 | 400 | `original/head_multi/init06/seed42.npz` |
| 7 | head_reference | 실패 | 400 | `original/head_reference/init07/seed42.npz` |
| 7 | head_trained | 실패 | 400 | `original/head_trained/init07/seed42.npz` |
| 7 | head_multi | 실패 | 400 | `original/head_multi/init07/seed42.npz` |
| 8 | head_reference | 실패 | 400 | `original/head_reference/init08/seed42.npz` |
| 8 | head_trained | 실패 | 400 | `original/head_trained/init08/seed42.npz` |
| 8 | head_multi | 실패 | 400 | `original/head_multi/init08/seed42.npz` |

**공개 원장·비교 자료**

- [두 과제의 원장](../episodes.csv)
- [사전등록](../../multi_head_evaluation_preregistration.json)

**이 체크아웃의 원자료** · 아래 경로는 저장소 루트 기준이다.

- `runs/libero_goal/plate_on_stove/placement_search_01/head_heldout/cheese-position`
