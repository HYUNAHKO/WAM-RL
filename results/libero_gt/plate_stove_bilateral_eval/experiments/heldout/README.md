# V/F · 접시 새 상태 20–29

이 표의 원장 필터는 `stage=heldout`이다. 마지막 열은 `runs/libero_goal/plate_on_stove/` 아래의 물리 기록이다. 같은 상태의 개발 분기와 재사용 행은 독립 시작 횟수와 구분한다.

| 정책 | 초기 상태 | 실행/평가 행동 | 공식 완수 | 첫 움직임 | 원본 궤적 |
| --- | --- | --- | --- | --- | --- |
| F | 20 | 400 | 실패 | plate_1 | `bilateral_eval_01/heldout/F/init20.npz` |
| F | 21 | 400 | 실패 | plate_1 | `bilateral_eval_01/heldout/F/init21.npz` |
| F | 22 | 400 | 실패 | akita_black_bowl_1 | `bilateral_eval_01/heldout/F/init22.npz` |
| F | 23 | 400 | 실패 | plate_1 | `bilateral_eval_01/heldout/F/init23.npz` |
| F | 24 | 400 | 실패 | plate_1 | `bilateral_eval_01/heldout/F/init24.npz` |
| F | 25 | 400 | 실패 | akita_black_bowl_1 | `bilateral_eval_01/heldout/F/init25.npz` |
| F | 26 | 400 | 실패 | plate_1 | `bilateral_eval_01/heldout/F/init26.npz` |
| F | 27 | 400 | 실패 | plate_1 | `bilateral_eval_01/heldout/F/init27.npz` |
| F | 28 | 400 | 실패 | akita_black_bowl_1 | `bilateral_eval_01/heldout/F/init28.npz` |
| F | 29 | 400 | 실패 | plate_1 | `bilateral_eval_01/heldout/F/init29.npz` |
| V | 20 | 400 | 실패 | plate_1 | `bilateral_eval_01/heldout/V/init20.npz` |
| V | 21 | 400 | 실패 | akita_black_bowl_1 | `bilateral_eval_01/heldout/V/init21.npz` |
| V | 22 | 400 | 실패 |  | `bilateral_eval_01/heldout/V/init22.npz` |
| V | 23 | 400 | 실패 | akita_black_bowl_1 | `bilateral_eval_01/heldout/V/init23.npz` |
| V | 24 | 400 | 실패 | akita_black_bowl_1 | `bilateral_eval_01/heldout/V/init24.npz` |
| V | 25 | 400 | 실패 | akita_black_bowl_1 | `bilateral_eval_01/heldout/V/init25.npz` |
| V | 26 | 400 | 실패 | plate_1 | `bilateral_eval_01/heldout/V/init26.npz` |
| V | 27 | 400 | 실패 | akita_black_bowl_1 | `bilateral_eval_01/heldout/V/init27.npz` |
| V | 28 | 400 | 실패 | akita_black_bowl_1 | `bilateral_eval_01/heldout/V/init28.npz` |
| V | 29 | 400 | 실패 | plate_1 | `bilateral_eval_01/heldout/V/init29.npz` |

**공개 원장·비교 자료**

- [전체 물리 원장](../../metrics/episodes.csv)
- [연구의 방법·개발과 보류 구분](../../README.md)
- [신규 실행 및 재사용 목록](../../metrics/trial_manifest.csv)

**이 비교의 세부 측정과 대표 영상**

- [상태별 최단·종료 거리](../../figures/paired_distances_ko.png)
- [상태 21 실제 들기](../../videos/plate_init21_lift_actual_4fps.mp4)
- [행동 최적화 수용 기준·실측](../../metrics/query_optimization_heldout.json)
