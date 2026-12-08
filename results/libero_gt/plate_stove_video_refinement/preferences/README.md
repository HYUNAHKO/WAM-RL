# 같은 관측에서 성공·실패가 갈린 자연 선호쌍 7개

같은 지시, 공식 목표, 초기 물리 상태, 두 카메라 RGB와 로봇 상태를 가진 롤아웃끼리 짝지었다. 24개 수집 조건 중 7개에서 공식 성공과 실패가 모두 있었다. 이 중 5쌍을 소규모 DPO 학습 전에 동결했다. 독립 9.01cm 평가에서 생긴 선호쌍은 [평가 전용 폴더](../metrics/soup9_heldout/README.md)에 있다.

- **로컬 압축본** `fastwam_placement_preference_dataset.zip` · 4,269,714바이트 · SHA-256 `782e4268ee10d720570723ea79cedb4ce54922ede58a1eb62844db4419df1ad6`. 7쌍 양쪽의 전체 행동과 물리 상태, 실제 공통 관측에서 갈라진 첫 행동 텐서, 학습 전에 동결한 5쌍을 포함한다. `.gitignore`가 이 데이터 ZIP을 원격 게시 대상에서 제외한다.
- **GitHub 공개 기록** [7개 선호쌍 원장](../metrics/harvest_pairs.jsonl), [동결한 학습 조건](../metrics/dpo_multi_pilot_registration.json), [첫 선호쌍의 입력과 행동 예시](../preference_examples), [첫 쌍의 4fps 실제 영상](../videos/first_preference_pair_actual_4fps.mp4).
- 첫 쌍의 전체 로컬 묶음은 `../preference_examples/fastwam_first_verified_preference_pair.zip`이다. 실제 완료 시점까지의 제어와 중간 물리 판정, 비교 영상을 함께 보존했다.
