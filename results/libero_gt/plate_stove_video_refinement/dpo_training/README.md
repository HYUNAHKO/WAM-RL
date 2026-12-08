# 원본 FastWAM 행동 출력층 DPO 파일

공통 시작 관측에서 성공과 실패로 갈린 로봇의 실제 행동을 사용했다. 원본 `libero_uncond_2cam224.pt`의 1,024→7 출력층(7,175개 파라미터)만 학습했다. 첫 실험은 1쌍으로 한 번 갱신했다. 별도 모델은 원본에서 출발해 동결한 5쌍으로 한 번씩 순차 갱신했다.

- **로컬 학습 파일** `fastwam_original_dpo_pilot_heads.zip` · 29,627바이트 · SHA-256 `738c7231b985e5f367f053cad0da728796c389fe240a35b211442da0d0b15db2`. `first_head_pilot/`과 `multi_head_pilot/`에 각 학습 head의 가중치와 실측 영수증이 있다. 원본 모델은 기존 프로젝트 체크포인트를 사용한다. 가중치 및 ZIP은 `.gitignore`로 관리한다.
- **GitHub 공개 기록** [1쌍 학습](../metrics/first_head_pilot_training_receipt.json), [5쌍 학습](../metrics/multi_head_pilot_training_receipt.json), [미사용 시작 평가](../metrics/heads_heldout/summary.json), [원본 및 학습 head의 실제 4fps 비교](../videos/original_dpo_heldout_actual_4fps.mp4).
