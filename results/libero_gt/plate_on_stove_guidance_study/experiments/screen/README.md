# A/W/S · 전역 및 국소 강도 선별

이 표의 원장 필터는 `stage=screen`이다. 마지막 열은 `runs/libero_goal/plate_on_stove/` 아래의 물리 기록이다. 같은 상태의 개발 분기와 재사용 행은 독립 시작 횟수와 구분한다.

| 정책 | 초기 상태 | 실행/평가 행동 | 공식 완수 | 첫 움직임 | 원본 궤적 |
| --- | --- | --- | --- | --- | --- |
| A | 0 | 120 | 실패 | akita_black_bowl_1 | `closed_loop_01/A/init00.npz` · 이전 궤적의 같은 길이 구간 |
| A | 2 | 120 | 실패 | akita_black_bowl_1 | `closed_loop_01/A/init02.npz` · 이전 궤적의 같은 길이 구간 |
| S | 0 | 120 | 실패 | akita_black_bowl_1 | `guidance_study_01/screen/S/init00.npz` |
| S | 2 | 120 | 실패 | akita_black_bowl_1 | `guidance_study_01/screen/S/init02.npz` |
| W | 0 | 120 | 실패 | akita_black_bowl_1 | `guidance_study_01/screen/W/init00.npz` |
| W | 2 | 120 | 실패 | akita_black_bowl_1 | `guidance_study_01/screen/W/init02.npz` |

**공개 원장·비교 자료**

- [전체 물리 원장](../../metrics/episodes.csv)
- [연구의 방법·개발과 보류 구분](../../README.md)
- [신규 실행 및 재사용 목록](../../metrics/trial_manifest.csv)

**이 비교의 세부 측정과 대표 영상**

- [약한 편향의 생성 영상·실제 관측](../../videos/weak_guidance_predicted_vs_observed.mp4)
- [강한 편향의 생성 영상·실제 관측](../../videos/strong_guidance_predicted_vs_observed.mp4)
