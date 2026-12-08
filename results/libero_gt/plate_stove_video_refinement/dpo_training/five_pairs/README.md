# DPO · 독립 조건 5쌍으로 5업데이트

원본 FastWAM 행동 출력층 7,175개 파라미터를 5회 업데이트. BF16 가중치가 달라진 성분 6,565개. 두 헤드는 각각 같은 원본에서 시작했다.

**공개 원장·비교 자료**

- [실제 학습 영수증](../../metrics/multi_head_pilot_training_receipt.json)
- [미사용 상태에서의 실제 결과](../../metrics/heads_heldout/episodes.csv)

**이 체크아웃의 원자료** · 아래 경로는 저장소 루트 기준이다.

- `runs/libero_goal/plate_on_stove/placement_search_01/multi_head_pilot/original_action_head.pt`
- `runs/libero_goal/plate_on_stove/placement_search_01/multi_head_pilot/training_receipt.json`
