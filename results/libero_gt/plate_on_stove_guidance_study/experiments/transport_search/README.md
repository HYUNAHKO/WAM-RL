# U/V · 운반 중 영상·행동 attention 비교

이 표의 원장 필터는 `stage=transport_search`이다. 마지막 열은 `runs/libero_goal/plate_on_stove/` 아래의 물리 기록이다. 같은 상태의 개발 분기와 재사용 행은 독립 시작 횟수와 구분한다.

| 정책 | 초기 상태 | 실행/평가 행동 | 공식 완수 | 첫 움직임 | 원본 궤적 |
| --- | --- | --- | --- | --- | --- |
| U | 3 | 400 | 실패 | plate_1 | `guidance_study_01/transport_search/U/init03.npz` |
| V | 3 | 400 | 실패 | plate_1 | `guidance_study_01/transport_search/V/init03.npz` |

**공개 원장·비교 자료**

- [전체 물리 원장](../../metrics/episodes.csv)
- [연구의 방법·개발과 보류 구분](../../README.md)
- [신규 실행 및 재사용 목록](../../metrics/trial_manifest.csv)

**이 비교의 세부 측정과 대표 영상**

- [영상과 행동을 조정한 V의 실물](../../videos/video_transport_init03_lift_slow_4fps.mp4)
- [운반 후보 비교](../../metrics/transport_attention_search.json)
