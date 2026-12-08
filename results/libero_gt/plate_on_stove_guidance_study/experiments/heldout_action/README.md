# G/J · 접촉 이후 행동 attention 보류 10–14

이 표의 원장 필터는 `stage=heldout_action`이다. 마지막 열은 `runs/libero_goal/plate_on_stove/` 아래의 물리 기록이다. 같은 상태의 개발 분기와 재사용 행은 독립 시작 횟수와 구분한다.

| 정책 | 초기 상태 | 실행/평가 행동 | 공식 완수 | 첫 움직임 | 원본 궤적 |
| --- | --- | --- | --- | --- | --- |
| G | 10 | 400 | 실패 | akita_black_bowl_1 | `guidance_study_01/heldout_action/G/init10.npz` |
| G | 11 | 400 | 실패 |  | `guidance_study_01/heldout_action/G/init11.npz` |
| G | 12 | 400 | 실패 | plate_1 | `guidance_study_01/heldout_action/G/init12.npz` |
| G | 13 | 400 | 실패 | akita_black_bowl_1 | `guidance_study_01/heldout_action/G/init13.npz` |
| G | 14 | 400 | 실패 | akita_black_bowl_1 | `guidance_study_01/heldout_action/G/init14.npz` |
| J | 10 | 400 | 실패 | akita_black_bowl_1 | `guidance_study_01/heldout_action/J/init10.npz` |
| J | 11 | 400 | 실패 | akita_black_bowl_1 | `guidance_study_01/heldout_action/J/init11.npz` |
| J | 12 | 400 | 실패 | plate_1 | `guidance_study_01/heldout_action/J/init12.npz` |
| J | 13 | 400 | 실패 | akita_black_bowl_1 | `guidance_study_01/heldout_action/J/init13.npz` |
| J | 14 | 400 | 실패 | akita_black_bowl_1 | `guidance_study_01/heldout_action/J/init14.npz` |

**공개 원장·비교 자료**

- [전체 물리 원장](../../metrics/episodes.csv)
- [연구의 방법·개발과 보류 구분](../../README.md)
- [신규 실행 및 재사용 목록](../../metrics/trial_manifest.csv)

**이 비교의 세부 측정과 대표 영상**

- [개발 단계에서 고정한 평가 설정](../../metrics/action_freeze.json)
