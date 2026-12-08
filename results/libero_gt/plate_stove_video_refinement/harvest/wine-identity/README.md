# 이름 변경 · 와인병→접시

실제 수집 7회 중 공식 성공 3회. 아래 파일은 이 과제의 원자료 폴더 기준이다. 같은 시드·시작에서 서로 다른 정책이 포함될 수 있다.

| 초기 상태 | 행동 모델 | 정책 | 시드 | 행동 | 공식 완수 | 원본 NPZ |
| --- | --- | --- | --- | --- | --- | --- |
| 3 | optional-idm | author_schedule | 7 | 107 | 성공 | `optional-idm/author_schedule/init03/seed07.npz` |
| 3 | optional-idm | author_schedule | 42 | 112 | 성공 | `optional-idm/author_schedule/init03/seed42.npz` |
| 3 | optional-idm | native | 42 | 105 | 성공 | `optional-idm/native/init03/seed42.npz` |
| 1 | original | native | 7 | 400 | 실패 | `original/native/init01/seed07.npz` |
| 1 | original | native | 42 | 400 | 실패 | `original/native/init01/seed42.npz` |
| 3 | original | native | 7 | 400 | 실패 | `original/native/init03/seed07.npz` |
| 3 | original | native | 42 | 400 | 실패 | `original/native/init03/seed42.npz` |

**공개 원장·비교 자료**

- [전체 수집 원장](../../metrics/harvest_episodes.jsonl)

**이 체크아웃의 원자료** · 아래 경로는 저장소 루트 기준이다.

- `runs/libero_goal/plate_on_stove/placement_search_01/preference_candidates/wine-identity`
