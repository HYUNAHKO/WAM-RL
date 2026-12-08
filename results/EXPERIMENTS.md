# 실험별 결과 폴더

**각 행의 폴더를 열면 해당 실험의 결과를 확인할 수 있다.** 기존 원저자 결과가 여러 방법을 한 CSV에 담은 경우에는 어느 행을 집계했는지 표시했고, 이 브랜치의 물리 실험에는 해당 시작·정책의 로컬 궤적 경로를 적었다. 한 비교 안의 서로 다른 시드와 초기 상태는 그 비교의 회차다.

저장소 루트는 `/mnt/project3/WAM-RL`이다. 아래에 표시한 폴더는 모두 루트 아래의 실제 디렉터리다. 각 공유 원장의 숫자를 해당 실험 폴더에 발췌했으며, 원래 경로에서 전체 표와 비교 영상을 열 수 있다. `results/`에는 공개된 결과표·측정값·대표 영상이 있고, `runs/`에는 이 시스템의 로컬 NPZ·원본 관측·상태·로그가 있다. 데이터·학습 헤드 ZIP도 지정한 연구 폴더의 로컬 파일이다. GitHub에서 새로 복제하면 이 원자료와 ZIP은 포함되지 않는다. 대표 4fps MP4는 공개하며, 일부 편의용 GIF 미리보기는 로컬에 두었다. 원저자의 공개 결과는 원본 대형 시뮬레이션 영상과 체크포인트가 없이 결과표·텍스트만 남은 실험도 있다.

빠른 탐색: [attention 지도](#attention), [접시 폐루프](#plate), [영상 디퓨전·운반](#video), [물체별 수집과 DPO](#preference). 종합 결과는 [한국어 보고서](WAM_RL_STUDY_KO.md)와 [PDF](WAM_RL_STUDY_KO.pdf)에 있다.

## 원저자 · 초기 환경과 데이터 검증

| 실험·비교 | 결과 폴더 · results 아래 경로 |
| --- | --- |
| RoboFollow L0 정지 정책 | [robofollow_setup/l0_hold_policy](robofollow_setup/l0_hold_policy) |
| RoboFollow L1 정지 정책 | [robofollow_setup/l1_hold_policy](robofollow_setup/l1_hold_policy) |
| RoboFollow T1 정지 정책 | [robofollow_setup/t1_hold_policy](robofollow_setup/t1_hold_policy) |
| RoboFollow 시뮬레이터 연결 | [robofollow_setup/simulator_connection](robofollow_setup/simulator_connection) |
| RoboFollow 논문 기준값 · 측정 참고 | [robofollow_setup/paper_reference](robofollow_setup/paper_reference) |
| RoboTwin 병 정렬 | [phase3/raw_evaluate_results/robotwin/robotwin_uncond_3cam_384/adjust_bottle](phase3/raw_evaluate_results/robotwin/robotwin_uncond_3cam_384/adjust_bottle) |
| RoboTwin 블록 크기순 정렬 | [phase3/raw_evaluate_results/robotwin/robotwin_uncond_3cam_384/blocks_ranking_size](phase3/raw_evaluate_results/robotwin/robotwin_uncond_3cam_384/blocks_ranking_size) |
| RoboTwin 캔을 바구니에 넣기 | [phase3/raw_evaluate_results/robotwin/robotwin_uncond_3cam_384/place_can_basket](phase3/raw_evaluate_results/robotwin/robotwin_uncond_3cam_384/place_can_basket) |
| LIBERO-Pro 원래 후보와 목표 검증 | [libero_gt/gt_all24](libero_gt/gt_all24) |
| LIBERO-Pro 다섯 시작의 변경 지시 표 | [libero_gt/gt_all24_5init](libero_gt/gt_all24_5init) |
| CoTracker 화면 이동 측정 검증 | [libero_gt/cotracker_check](libero_gt/cotracker_check) |
| 생성 영상 판정기와 시연 비교 | [libero_gt/judge_check](libero_gt/judge_check) |
| 원저자 시연 요약 그림 | [libero_gt/demo](libero_gt/demo) |

## 원저자 · 변경 지시, 생성 탐색과 추론 개입

| 실험·비교 | 결과 폴더 · results 아래 경로 |
| --- | --- |
| 생성 영상에서 지시 물체에 접근했는지 | [libero_gt/imagination](libero_gt/imagination) |
| 영상·행동 지시 교환 | [libero_gt/imagination/swap](libero_gt/imagination/swap) |
| 훈련 때의 물체 위치 편향 · 공개 텍스트 결과 | [libero_gt/n1](libero_gt/n1) |
| 원래 목표 물체를 제거한 영상 비교 | [libero_gt/n2_remove](libero_gt/n2_remove) |
| N3 · 지시 명사의 텍스트 attention | [libero_gt/n3_attn](libero_gt/n3_attn) |
| N4 · 생성 영상의 공간 attention 주입 | [libero_gt/n4_inject](libero_gt/n4_inject) |
| 원래 지시를 부정 프롬프트로 사용 | [libero_gt/neggd](libero_gt/neggd) |
| 변경·원래 지시, IDM·첫 화면 모델 비교 | [libero_gt/rollouts/instruction_following](libero_gt/rollouts/instruction_following) |
| N4 · 기본과 두 attention 개입의 물리 롤아웃 | [libero_gt/rollouts/inference_attention_bias](libero_gt/rollouts/inference_attention_bias) |
| X4 · 같은 관측의 생성 시드 16개 비교 | [libero_gt/bestofn/noise_seeds](libero_gt/bestofn/noise_seeds) |
| X2′ · 생성 단계 텍스트 CFG 강도 비교 | [libero_gt/bestofn/text_guidance](libero_gt/bestofn/text_guidance) |

## 원저자 · RWR 학습, 일반화와 GRPO

| 실험·비교 | 결과 폴더 · results 아래 경로 |
| --- | --- |
| RWR 1차 학습 | [libero_gt/rwr/r1_train](libero_gt/rwr/r1_train) |
| RWR 2차 학습 | [libero_gt/rwr/r2_train](libero_gt/rwr/r2_train) |
| RWR 과제 분할 A 학습 | [libero_gt/rwr/splitA_train](libero_gt/rwr/splitA_train) |
| RWR 과제 분할 B 학습 | [libero_gt/rwr/splitB_train](libero_gt/rwr/splitB_train) |
| RWR 보류 상태·지시·학습 시드 평가 | [libero_gt/rwr/heldout_evaluation](libero_gt/rwr/heldout_evaluation) |
| RWR 첫 이동 뒤 들기·운반 실패 분석 | [libero_gt/rwr/after_first_movement](libero_gt/rwr/after_first_movement) |
| RWR 서로 다른 학습 시드 | [final/1_train_seed](final/1_train_seed) |
| RWR 보상 조건 제거 | [final/2a_nofilter](final/2a_nofilter) |
| RWR 자체 롤아웃 탐색 | [final/2c_onpolicy](final/2c_onpolicy) |
| 원래 20개 과제 성능 유지 | [final/3_forgetting](final/3_forgetting) |
| 거리 구간별 물체 위치 일반화 | [final/4_position](final/4_position) |
| GRPO 정책 업데이트 동작 시험 | [final/5_grpo](final/5_grpo) |
| 위치 변경 후 on-policy 학습 · 공개 완료 범위 확인 | [final/6_onpolicy_position](final/6_onpolicy_position) |

<a id="attention"></a>

## 이 브랜치 · 단어별 attention과 다섯 편향 조건

| 실험·비교 | 결과 폴더 · results 아래 경로 |
| --- | --- |
| 지시문 단어 중 영역별 attention 1위 | [libero_gt/attention_video/word_ranking/instruction_words](libero_gt/attention_video/word_ranking/instruction_words) |
| 전체 프롬프트 단어 중 영역별 attention 1위 | [libero_gt/attention_video/word_ranking/full_prompt_words](libero_gt/attention_video/word_ranking/full_prompt_words) |
| 접시 단어 확률 · 전역 0·주변 0 | [libero_gt/attention_video/logit_sweep/baseline](libero_gt/attention_video/logit_sweep/baseline) |
| 접시 단어 확률 · 전역 +2·주변 0 | [libero_gt/attention_video/logit_sweep/global_plus2](libero_gt/attention_video/logit_sweep/global_plus2) |
| 접시 단어 확률 · 전역 +2·주변 +3 | [libero_gt/attention_video/logit_sweep/global_plus2_local_plus3](libero_gt/attention_video/logit_sweep/global_plus2_local_plus3) |
| 접시 단어 확률 · 전역 0·주변 +3 | [libero_gt/attention_video/logit_sweep/local_plus3](libero_gt/attention_video/logit_sweep/local_plus3) |
| 접시 단어 확률 · 전역 −2·주변 +3 | [libero_gt/attention_video/logit_sweep/global_minus2_local_plus3](libero_gt/attention_video/logit_sweep/global_minus2_local_plus3) |

<a id="plate"></a>

## 이 브랜치 · 접시·스토브 A/B/C 폐루프

| 실험·비교 | 결과 폴더 · results 아래 경로 |
| --- | --- |
| A · 현재 접시에만 +3 | [libero_gt/plate_on_stove_idm_closed_loop/plate_only](libero_gt/plate_on_stove_idm_closed_loop/plate_only) |
| B · 현재 접시와 스토브에 각각 +3 | [libero_gt/plate_on_stove_idm_closed_loop/plate_and_stove](libero_gt/plate_on_stove_idm_closed_loop/plate_and_stove) |
| C · 생성 영상에서 예측한 접시를 따라 +3 | [libero_gt/plate_on_stove_idm_closed_loop/follow_predicted_plate](libero_gt/plate_on_stove_idm_closed_loop/follow_predicted_plate) |

## 이 브랜치 · 접시 가장자리, 접촉 뒤 제어와 운반

| 실험·비교 | 결과 폴더 · results 아래 경로 |
| --- | --- |
| A/W/S · 전역 및 국소 강도 선별 | [libero_gt/plate_on_stove_guidance_study/experiments/screen](libero_gt/plate_on_stove_guidance_study/experiments/screen) |
| A/P/R/H · 접시 전체·테두리·후보 선택 개발 | [libero_gt/plate_on_stove_guidance_study/experiments/development](libero_gt/plate_on_stove_guidance_study/experiments/development) |
| G/W · 이전 접촉 사례 추적 | [libero_gt/plate_on_stove_guidance_study/experiments/positive_control](libero_gt/plate_on_stove_guidance_study/experiments/positive_control) |
| KG/KR · 집기 표현 비교 | [libero_gt/plate_on_stove_guidance_study/experiments/pickup_probe](libero_gt/plate_on_stove_guidance_study/experiments/pickup_probe) |
| KR · 집기 조건 400행동 진단 | [libero_gt/plate_on_stove_guidance_study/experiments/pickup_full](libero_gt/plate_on_stove_guidance_study/experiments/pickup_full) |
| J · 행동 attention 짧은 진단 | [libero_gt/plate_on_stove_guidance_study/experiments/action_probe](libero_gt/plate_on_stove_guidance_study/experiments/action_probe) |
| J · 행동 attention 400행동 | [libero_gt/plate_on_stove_guidance_study/experiments/action_full](libero_gt/plate_on_stove_guidance_study/experiments/action_full) |
| T · 손에 든 물체 운반 후보 | [libero_gt/plate_on_stove_guidance_study/experiments/transport_probe](libero_gt/plate_on_stove_guidance_study/experiments/transport_probe) |
| U/V · 운반 중 영상·행동 attention 비교 | [libero_gt/plate_on_stove_guidance_study/experiments/transport_search](libero_gt/plate_on_stove_guidance_study/experiments/transport_search) |
| Z · 운반 중 짧은 재계획 | [libero_gt/plate_on_stove_guidance_study/experiments/transport_correction](libero_gt/plate_on_stove_guidance_study/experiments/transport_correction) |
| A/R · 중앙과 테두리 보류 5–9 | [libero_gt/plate_on_stove_guidance_study/experiments/heldout](libero_gt/plate_on_stove_guidance_study/experiments/heldout) |
| G/J · 접촉 이후 행동 attention 보류 10–14 | [libero_gt/plate_on_stove_guidance_study/experiments/heldout_action](libero_gt/plate_on_stove_guidance_study/experiments/heldout_action) |
| R/E · 잡기·운반 통합 보류 15–19 | [libero_gt/plate_on_stove_guidance_study/experiments/heldout_integrated](libero_gt/plate_on_stove_guidance_study/experiments/heldout_integrated) |

## 이 브랜치 · 새 접시 상태와 와인병 보조 과제

| 실험·비교 | 결과 폴더 · results 아래 경로 |
| --- | --- |
| D/F/V · 접시 파지 정책 개발 | [libero_gt/plate_stove_bilateral_eval/experiments/development](libero_gt/plate_stove_bilateral_eval/experiments/development) |
| Q · 고정 패드 attention 진단 | [libero_gt/plate_stove_bilateral_eval/experiments/fixed_pad_diagnostic](libero_gt/plate_stove_bilateral_eval/experiments/fixed_pad_diagnostic) |
| L · 자연 들기에서 운반 진단 | [libero_gt/plate_stove_bilateral_eval/experiments/natural_lift_rescue](libero_gt/plate_stove_bilateral_eval/experiments/natural_lift_rescue) |
| M · 양패드 지지가 생긴 구간 진단 | [libero_gt/plate_stove_bilateral_eval/experiments/bilateral_clock_rescue](libero_gt/plate_stove_bilateral_eval/experiments/bilateral_clock_rescue) |
| V/F · 접시 새 상태 20–29 | [libero_gt/plate_stove_bilateral_eval/experiments/heldout](libero_gt/plate_stove_bilateral_eval/experiments/heldout) |
| 와인병 · 배치 목표 개발 | [libero_gt/plate_stove_bilateral_eval/experiments/wine_goal_development](libero_gt/plate_stove_bilateral_eval/experiments/wine_goal_development) |
| 와인병 · 목적지 직접 강조 | [libero_gt/plate_stove_bilateral_eval/experiments/wine_direct_diagnostic](libero_gt/plate_stove_bilateral_eval/experiments/wine_direct_diagnostic) |
| 와인병 · 손바닥 기준 유도 | [libero_gt/plate_stove_bilateral_eval/experiments/wine_palm_diagnostic](libero_gt/plate_stove_bilateral_eval/experiments/wine_palm_diagnostic) |
| 와인병 · 기본/국소 attention 보류 20–24 | [libero_gt/plate_stove_bilateral_eval/experiments/wine_plate](libero_gt/plate_stove_bilateral_eval/experiments/wine_plate) |

<a id="video"></a>

## 이 브랜치 · 원본 FastWAM, Optional-IDM과 영상 디퓨전

| 실험·비교 | 결과 폴더 · results 아래 경로 |
| --- | --- |
| 원본 FastWAM 미래만 정제 | [libero_gt/plate_stove_video_refinement/forecast/original_future_only](libero_gt/plate_stove_video_refinement/forecast/original_future_only) |
| 원본 FastWAM의 현재 key에 미래 움직임 전달 | [libero_gt/plate_stove_video_refinement/forecast/original_motion_bridge](libero_gt/plate_stove_video_refinement/forecast/original_motion_bridge) |
| Optional-IDM의 P&P·15단계·국소 복원·FreeTraj 비교 | [libero_gt/plate_stove_video_refinement/forecast/optional_plate_forecast](libero_gt/plate_stove_video_refinement/forecast/optional_plate_forecast) |
| 위치를 바꾼 치즈의 시간·공간 attention | [libero_gt/plate_stove_video_refinement/forecast/optional_temporal_attention](libero_gt/plate_stove_video_refinement/forecast/optional_temporal_attention) |
| 공중 접시의 운반 영상 예측 비교 | [libero_gt/plate_stove_video_refinement/forecast/optional_carry_forecast](libero_gt/plate_stove_video_refinement/forecast/optional_carry_forecast) |
| 접시 개발 상태 3 · 원본과 Optional-IDM 실제 400행동 | [libero_gt/plate_stove_video_refinement/plate_development_rollouts](libero_gt/plate_stove_video_refinement/plate_development_rollouts) |
| 접시 보류 30–34 · 원본/Optional-IDM × 각 2방법 | [libero_gt/plate_stove_video_refinement/metrics/heldout](libero_gt/plate_stove_video_refinement/metrics/heldout) |
| 접시 · 한 패드 지지 t190부터 실제 운반 | [libero_gt/plate_stove_video_refinement/carry_t190](libero_gt/plate_stove_video_refinement/carry_t190) |
| 접시 · 양 패드 지지 t300부터 실제 운반 | [libero_gt/plate_stove_video_refinement/carry_t300](libero_gt/plate_stove_video_refinement/carry_t300) |
| 수프 · 같은 t140에서 세 시드로 운반 | [libero_gt/plate_stove_video_refinement/soup_carry_t140](libero_gt/plate_stove_video_refinement/soup_carry_t140) |

<a id="preference"></a>

## 이 브랜치 · 물체 이름·위치별 성공 데이터

| 실험·비교 | 결과 폴더 · results 아래 경로 |
| --- | --- |
| 72회 전체 수집 및 성공 40건 자료 묶음 | [libero_gt/plate_stove_video_refinement/harvest](libero_gt/plate_stove_video_refinement/harvest) |
| 기본 지시 · 그릇→스토브 | [libero_gt/plate_stove_video_refinement/harvest/bowl-native](libero_gt/plate_stove_video_refinement/harvest/bowl-native) |
| 기본 지시 · 치즈→바구니 | [libero_gt/plate_stove_video_refinement/harvest/cheese-native](libero_gt/plate_stove_video_refinement/harvest/cheese-native) |
| 이름 변경 · 수프→바구니 | [libero_gt/plate_stove_video_refinement/harvest/soup-identity](libero_gt/plate_stove_video_refinement/harvest/soup-identity) |
| 이름 및 공식 위치 교환 · 수프→바구니 | [libero_gt/plate_stove_video_refinement/harvest/soup-both](libero_gt/plate_stove_video_refinement/harvest/soup-both) |
| 공식 위치 교환 · 치즈→바구니 | [libero_gt/plate_stove_video_refinement/harvest/cheese-position](libero_gt/plate_stove_video_refinement/harvest/cheese-position) |
| 공식 위치 교환 · 그릇→스토브 | [libero_gt/plate_stove_video_refinement/harvest/bowl-position](libero_gt/plate_stove_video_refinement/harvest/bowl-position) |
| 이름 변경·6.01cm 이동 · 수프→바구니 | [libero_gt/plate_stove_video_refinement/harvest/soup-third-shift](libero_gt/plate_stove_video_refinement/harvest/soup-third-shift) |
| 이름 변경·9.01cm 이동 · 수프→바구니 | [libero_gt/plate_stove_video_refinement/harvest/soup-half-shift](libero_gt/plate_stove_video_refinement/harvest/soup-half-shift) |
| 이름 변경 · 와인병→접시 | [libero_gt/plate_stove_video_refinement/harvest/wine-identity](libero_gt/plate_stove_video_refinement/harvest/wine-identity) |
| 이름 변경 · 크림치즈→스토브 앞 | [libero_gt/plate_stove_video_refinement/harvest/cream-front](libero_gt/plate_stove_video_refinement/harvest/cream-front) |

## 이 브랜치 · 선호쌍, DPO 학습과 독립 보류 평가

| 실험·비교 | 결과 폴더 · results 아래 경로 |
| --- | --- |
| 학습 후보로 만든 자연 선호쌍 7개 | [libero_gt/plate_stove_video_refinement/preferences](libero_gt/plate_stove_video_refinement/preferences) |
| 처음 확인한 수프의 실제 선호쌍과 텐서 | [libero_gt/plate_stove_video_refinement/preference_examples](libero_gt/plate_stove_video_refinement/preference_examples) |
| DPO 학습 자료·원본 FastWAM 행동 헤드 2개 | [libero_gt/plate_stove_video_refinement/dpo_training](libero_gt/plate_stove_video_refinement/dpo_training) |
| DPO · 수프 1쌍 1업데이트 | [libero_gt/plate_stove_video_refinement/dpo_training/one_pair](libero_gt/plate_stove_video_refinement/dpo_training/one_pair) |
| DPO · 독립 조건 5쌍으로 5업데이트 | [libero_gt/plate_stove_video_refinement/dpo_training/five_pairs](libero_gt/plate_stove_video_refinement/dpo_training/five_pairs) |
| DPO 보류 · 공식 치즈 위치 교환, 상태 6–8 | [libero_gt/plate_stove_video_refinement/metrics/heads_heldout/cheese-position](libero_gt/plate_stove_video_refinement/metrics/heads_heldout/cheese-position) |
| DPO 보류 · 수프 6.01cm, 상태 6–8 | [libero_gt/plate_stove_video_refinement/metrics/heads_heldout/soup-third-shift](libero_gt/plate_stove_video_refinement/metrics/heads_heldout/soup-third-shift) |
| P&P 보류 · 수프 9.01cm, 상태 9–11와 평가 전용 자연쌍 | [libero_gt/plate_stove_video_refinement/metrics/soup9_heldout](libero_gt/plate_stove_video_refinement/metrics/soup9_heldout) |

독립 궤적이 없는 추가 자료도 있다. 원저자 X5는 [추론 시 영상 선택 기능](../scripts/libero_gt/imag_rollout.py)이며 이 공개 원장에는 X5 전용 결과표가 없다. 도식·논문 검토는 [N4 한국어 그림](libero_gt/n4_inject/n4_plate_attention_bias_ko.png)과 [영상 디퓨전 방법 검토](../notes/video_self_refinement_plate_ko.md)에 있다. VLS·FreeInit 등 문헌에서 검토한 후보를 실행 결과로 세지 않았다.

## 로컬 원자료와 묶음 자료

| 연구 | 실제 작업 폴더 · 저장소 루트 기준 | 보관 방식 |
|---|---|---|
| 영역별 단어 순위·전역/지역 편향 | `runs/attention_video/plate_on_stove/replay_01/` · `runs/attention_video/plate_on_stove/n4_pair_01/` | 순위 기준은 한 추론을 공유한다. 다섯 편향은 하나의 `five_conditions.npz`에서 조건 키로 선택한다. |
| A/B/C 15회 | `runs/libero_goal/plate_on_stove/closed_loop_01/` | A, B, C 각각에 init별 실물 NPZ |
| 가장자리·동적 접시 위치·행동 attention·운반 | `runs/libero_goal/plate_on_stove/guidance_study_01/` | stage / 정책 / init별 NPZ. 이전 A 원본을 재사용한 행은 기존 A 경로를 표시한다. |
| 양패드·거리, 와인병 보조실험 | `runs/libero_goal/plate_on_stove/bilateral_eval_01/` | stage / 정책 / init별 실제 물리 기록 |
| 영상 정제·성공 수집·학습과 보류 | `runs/libero_goal/plate_on_stove/placement_search_01/` | `development/`는 개발, `heldout/`는 접시 30–34, `preference_candidates/`는 72회 수집, `head_heldout/`는 학습 후 18회, `pp9_heldout/`는 9.01cm 보류 6회다. |

연구 단위 오프라인 묶음은 다음 위치에서 열 수 있다. 폴더와 각 ZIP의 설명·무결성 기록을 함께 읽으면 된다.

| 자료 | results/libero_gt 아래의 로컬 파일 |
|---|---|
| 접시 파지·운반 보고서 | `plate_on_stove_guidance_study/plate_on_stove_guidance_report.zip` |
| 양패드·새 시작 상태 보고서 | `plate_stove_bilateral_eval/plate_stove_bilateral_eval_report.zip` |
| 영상 디퓨전·DPO 오프라인 보고서 | `plate_stove_video_refinement/fastwam_video_refinement_dpo_report.zip` |
| 처음 검증된 선호쌍 | `plate_stove_video_refinement/preference_examples/fastwam_first_verified_preference_pair.zip` |
| 성공 40건 / 7개 자연 선호쌍 | `plate_stove_video_refinement/harvest/fastwam_40_physical_successes.zip` · `plate_stove_video_refinement/preferences/fastwam_placement_preference_dataset.zip` |
| 9.01cm 평가 전용 3쌍 / 1·5쌍 학습 헤드 | `plate_stove_video_refinement/metrics/soup9_heldout/fastwam_9cm_heldout_preferences_test_only.zip` · `plate_stove_video_refinement/dpo_training/fastwam_original_dpo_pilot_heads.zip` |

원저자 소스 기준 `d2e413b`, 이 브랜치 실험 원장 기준 `4ad5cce`. 회차를 새로 실행하거나 학습·보류 데이터를 섞지 않고 기존 결과를 실험별로 찾아볼 수 있게 정리했다.
