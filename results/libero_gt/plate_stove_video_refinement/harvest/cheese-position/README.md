# 공식 위치 교환 · 치즈→바구니

실제 수집 11회 중 공식 성공 7회. 아래 파일은 이 과제의 원자료 폴더 기준이다. 같은 시드·시작에서 서로 다른 정책이 포함될 수 있다.

| 초기 상태 | 행동 모델 | 정책 | 시드 | 행동 | 공식 완수 | 원본 NPZ |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | optional-idm | PP | 42 | 140 | 성공 | `optional-idm/PP/init00/seed42.npz` |
| 1 | optional-idm | PP | 42 | 140 | 성공 | `optional-idm/PP/init01/seed42.npz` |
| 2 | optional-idm | PP | 42 | 141 | 성공 | `optional-idm/PP/init02/seed42.npz` |
| 0 | optional-idm | TSA | 42 | 143 | 성공 | `optional-idm/TSA/init00/seed42.npz` |
| 0 | optional-idm | native | 42 | 144 | 성공 | `optional-idm/native/init00/seed42.npz` |
| 1 | optional-idm | native | 42 | 138 | 성공 | `optional-idm/native/init01/seed42.npz` |
| 2 | optional-idm | native | 42 | 134 | 성공 | `optional-idm/native/init02/seed42.npz` |
| 0 | original | BPP | 42 | 400 | 실패 | `original/BPP/init00/seed42.npz` |
| 0 | original | native | 7 | 400 | 실패 | `original/native/init00/seed07.npz` |
| 0 | original | native | 42 | 400 | 실패 | `original/native/init00/seed42.npz` |
| 0 | original | native | 97 | 400 | 실패 | `original/native/init00/seed97.npz` |

**공개 원장·비교 자료**

- [전체 수집 원장](../../metrics/harvest_episodes.jsonl)

**이 체크아웃의 원자료** · 아래 경로는 저장소 루트 기준이다.

- `runs/libero_goal/plate_on_stove/placement_search_01/preference_candidates/cheese-position`
