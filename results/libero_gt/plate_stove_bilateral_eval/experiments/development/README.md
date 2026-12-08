# D/F/V · 접시 파지 정책 개발

이 표의 원장 필터는 `stage=development`이다. 마지막 열은 `runs/libero_goal/plate_on_stove/` 아래의 물리 기록이다. 같은 상태의 개발 분기와 재사용 행은 독립 시작 횟수와 구분한다.

| 정책 | 초기 상태 | 실행/평가 행동 | 공식 완수 | 첫 움직임 | 원본 궤적 |
| --- | --- | --- | --- | --- | --- |
| D | 3 | 400 | 실패 | akita_black_bowl_1 | `bilateral_eval_01/development/D/init03.npz` |
| D | 35 | 400 | 실패 | akita_black_bowl_1 | `bilateral_eval_01/development/D/init35.npz` |
| D | 36 | 400 | 실패 | akita_black_bowl_1 | `bilateral_eval_01/development/D/init36.npz` |
| F | 3 | 400 | 실패 | plate_1 | `bilateral_eval_01/development/F/init03.npz` |
| F | 35 | 400 | 실패 | akita_black_bowl_1 | `bilateral_eval_01/development/F/init35.npz` |
| F | 36 | 400 | 실패 | akita_black_bowl_1 | `bilateral_eval_01/development/F/init36.npz` |
| V | 3 | 400 | 실패 | plate_1 | `bilateral_eval_01/development/V/init03.npz` |
| V | 35 | 400 | 실패 | akita_black_bowl_1 | `bilateral_eval_01/development/V/init35.npz` |
| V | 36 | 400 | 실패 | akita_black_bowl_1 | `bilateral_eval_01/development/V/init36.npz` |

**공개 원장·비교 자료**

- [전체 물리 원장](../../metrics/episodes.csv)
- [연구의 방법·개발과 보류 구분](../../README.md)
- [신규 실행 및 재사용 목록](../../metrics/trial_manifest.csv)

**이 비교의 세부 측정과 대표 영상**

- [다른 물체를 먼저 집은 실제 예시](../../videos/development_wrong_object_ko.png)
- [행동 기울기 및 공간 basis 개발 진단](../../metrics/query_gradient_development.json)
- [R2 실제 입력의 기울기 진단](../../metrics/query_gradient_R2_physics.json)
- [패드의 물체 표면 거리 진단](../../metrics/measured_pad_clearances.json)
