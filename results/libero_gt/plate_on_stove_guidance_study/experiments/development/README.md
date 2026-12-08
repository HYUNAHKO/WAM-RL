# A/P/R/H · 접시 전체·테두리·후보 선택 개발

이 표의 원장 필터는 `stage=development`이다. 마지막 열은 `runs/libero_goal/plate_on_stove/` 아래의 물리 기록이다. 같은 상태의 개발 분기와 재사용 행은 독립 시작 횟수와 구분한다.

| 정책 | 초기 상태 | 실행/평가 행동 | 공식 완수 | 첫 움직임 | 원본 궤적 |
| --- | --- | --- | --- | --- | --- |
| A | 0 | 400 | 실패 | akita_black_bowl_1 | `closed_loop_01/A/init00.npz` · 이전 궤적 재사용 |
| A | 2 | 400 | 실패 | akita_black_bowl_1 | `closed_loop_01/A/init02.npz` · 이전 궤적 재사용 |
| H | 0 | 400 | 실패 | akita_black_bowl_1 | `guidance_study_01/development/H/init00.npz` |
| H | 2 | 400 | 실패 | akita_black_bowl_1 | `guidance_study_01/development/H/init02.npz` |
| P | 0 | 400 | 실패 | akita_black_bowl_1 | `guidance_study_01/development/P/init00.npz` |
| P | 2 | 400 | 실패 | akita_black_bowl_1 | `guidance_study_01/development/P/init02.npz` |
| R | 0 | 400 | 실패 | akita_black_bowl_1 | `guidance_study_01/development/R/init00.npz` |
| R | 2 | 400 | 실패 | akita_black_bowl_1 | `guidance_study_01/development/R/init02.npz` |

**공개 원장·비교 자료**

- [전체 물리 원장](../../metrics/episodes.csv)
- [연구의 방법·개발과 보류 구분](../../README.md)
- [신규 실행 및 재사용 목록](../../metrics/trial_manifest.csv)

**이 비교의 세부 측정과 대표 영상**

- [가장자리 유도의 예측과 실제 영상](../../videos/rim_guidance_predicted_vs_observed.mp4)
- [후보 선택 기록](../../metrics/selector_decisions.json)
