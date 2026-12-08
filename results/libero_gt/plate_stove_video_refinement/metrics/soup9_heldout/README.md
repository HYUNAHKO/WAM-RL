# 수프를 9.01cm 이동한 미사용 상태 평가

초기 상태 9, 10, 11에서 같은 Optional-IDM·시드 42를 사용했다. 기본 정책은 각각 290행동 성공, 190행동 성공, 400행동 실패로 2/3이었다. 영상 정제(Predict-and-Perturb)는 각각 400행동 실패, 400행동 실패, 270행동 공식 성공으로 1/3이었다. 마지막 공식 성공 시 양 패드는 수프에 닿아 있었다.

- **로컬 평가 전용 묶음** `fastwam_9cm_heldout_preferences_test_only.zip` · 504,112바이트 · SHA-256 `b712121cb45a8a9c2db358ad6a5873172e1af208da2346b23d148f9751b2a165`. 실제 세 선호쌍 중 훈련 사용은 0쌍이다. `.gitignore`가 ZIP을 원격 게시 대상에서 제외한다.
- **GitHub 공개 기록** [6회 원장](episodes.csv), [3개 평가 전용 선호쌍](evaluation_only_preferences.jsonl), [사전등록](../pp9_confirmatory_registration.json), [목표 판정 기반 사후 수집 비용](retrospective_harvest_rule.json).
