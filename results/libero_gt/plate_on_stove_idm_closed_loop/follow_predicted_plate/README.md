# C · 생성 영상에서 예측한 접시를 따라 +3

같은 5개 시작의 시뮬레이터 실행. 파일 이름은 아래 원자료 폴더 기준이다.

| 상태 | 행동 | 첫 이동 물체 | 공식 완수 | 미래 셀 변경 계획 | 실행 파일 |
| --- | --- | --- | --- | --- | --- |
| 0 | 400 | akita_black_bowl_1 | 실패 | 0 | `init00.npz` |
| 1 | 400 | akita_black_bowl_1 | 실패 | 0 | `init01.npz` |
| 2 | 400 | akita_black_bowl_1 | 실패 | 35 | `init02.npz` |
| 3 | 400 | akita_black_bowl_1 | 실패 | 0 | `init03.npz` |
| 4 | 400 | akita_black_bowl_1 | 실패 | 0 | `init04.npz` |

**공개 원장·비교 자료**

- [15회 전체 원장](../metrics/episodes.csv)
- [A/B/C 실제 4fps 비교](../videos/init00_abc_4fps.mp4)
- [이동 추적 원장](../metrics/tracking_summary.json)

**이 체크아웃의 원자료** · 아래 경로는 저장소 루트 기준이다.

- `runs/libero_goal/plate_on_stove/closed_loop_01/C`
