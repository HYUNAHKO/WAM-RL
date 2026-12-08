# 변경 물체·위치에서 성공한 실제 롤아웃 40건

원본 FastWAM, Optional-IDM, 영상 정제와 attention을 사용해 24개 시작 조건에서 72회 실행했다. 공식 목표가 참이 된 40회(19개 조건)의 실제 행동 6,836개, 매 스텝의 물체 좌표·목표·패드 접촉, 재계획 시점의 8차원 로봇 상태와 첫 두 카메라 RGB를 이 폴더에 모았다. 시작 조건과 정책을 골라 수집한 수율이다. 5건은 변경 전 대조군에서 얻었다.

- **로컬 압축본** `fastwam_40_physical_successes.zip` · 6,852,407바이트 · SHA-256 `69589ecb963687ab07e504f194696501dcd28ac5d665d3969ad7d6a36131023f`. 40개 NPZ, 성공 원본 색인 `successes.jsonl`, 한국어 안내를 포함한다.
- **GitHub 공개 기록** [40개 성공 원본의 정책·시드·물체 위치와 SHA](../metrics/harvest_40_success_sources.jsonl), [전체 72회 원장](../metrics/harvest_episodes.jsonl), [집계](../metrics/harvest_summary.json).
- **전체 카메라 시계열** 저장소 루트 기준 `runs/libero_goal/plate_on_stove/placement_search_01/`에 원장이 제공하는 `source_relative_to_run`을 이어 붙이면 해당 NPZ를 열 수 있다. 로컬 압축본과 시계열은 `.gitignore`로 관리한다.
