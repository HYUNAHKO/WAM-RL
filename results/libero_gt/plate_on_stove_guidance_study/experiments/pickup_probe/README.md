# KG/KR · 집기 표현 비교

이 표의 원장 필터는 `stage=pickup_probe`이다. 마지막 열은 `runs/libero_goal/plate_on_stove/` 아래의 물리 기록이다. 같은 상태의 개발 분기와 재사용 행은 독립 시작 횟수와 구분한다.

| 정책 | 초기 상태 | 실행/평가 행동 | 공식 완수 | 첫 움직임 | 원본 궤적 |
| --- | --- | --- | --- | --- | --- |
| KG | 3 | 200 | 실패 |  | `guidance_study_01/pickup_probe/KG/init03.npz` |
| KR | 2 | 200 | 실패 | plate_1 | `guidance_study_01/pickup_probe/KR/init02.npz` |

**공개 원장·비교 자료**

- [전체 물리 원장](../../metrics/episodes.csv)
- [연구의 방법·개발과 보류 구분](../../README.md)
- [신규 실행 및 재사용 목록](../../metrics/trial_manifest.csv)
