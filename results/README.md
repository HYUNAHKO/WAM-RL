# 실험 결과 찾기

| 알고 싶은 것 | 먼저 열 파일 | 무엇을 측정했나 |
|---|---|---|
| 개별 실험의 실제 원장·영상·로컬 궤적은 어디 있나? | [실험별 결과 폴더 지도](EXPERIMENTS.md) | 원저자 공개 결과와 이 브랜치의 실험별 저장 위치, 로컬 자료·ZIP을 구분한다. |
| WAM-RL 전체 연구에서 무엇을 했고 무엇이 개선됐나? | [한국어](WAM_RL_STUDY_KO.md) · [한국어 PDF](WAM_RL_STUDY_KO.pdf) · [English](WAM_RL_STUDY_EN.md) · [English PDF](WAM_RL_STUDY_EN.pdf) | 원저자 원장, attention과 실제 파지·배치, 변경 물체·위치, 영상 디퓨전과 DPO 보류 평가 |
| 물체 이름·위치를 바꿔도 잡을 수 있는가? | [원본 FastWAM·Optional-IDM과 영상 디퓨전 실험](libero_gt/plate_stove_video_refinement/README.md) | 원본과 영상 정제의 실제 배치, 변경 목표의 물리 성공 및 DPO 선호쌍 |
| 새로운 초기 상태에서도 접시가 스토브에 가까워졌는가? | [잡기·운반 단계별 attention과 독립 평가](libero_gt/plate_stove_bilateral_eval/README.md) | 같은 상태에서 비교한 성공률·최단·종료 거리, 별도 와인병 과제 |
| 접시 가장자리와 운반을 단계별로 유도하면? | [접시 잡기와 운반을 위한 attention 실험](libero_gt/plate_on_stove_guidance_study/README.md) | 약한·강한 개입의 생성 영상과 실제 관측, 손가락 접촉, 3cm 들기, 새 초기 상태의 최종 성공 |
| 접시를 스토브에 **실제로** 놓았나? | [접시·스토브 IDM 시뮬레이션](libero_gt/plate_on_stove_idm_closed_loop/README.md) | A/B/C 조건의 실제 카메라, 접시 이동·높이와 최종 목표 충족 |
| 지시한 물체를 골랐나? | [보상 가중 학습 전후](libero_gt/rwr/eval_r1_report.txt) · [첫 접촉 뒤 들기와 운반](libero_gt/rwr/after_touch_report.txt) | Goal 6조건 × 20초기 상태. 지시 물체가 최초 2cm 초과 이동한 비율은 48/120 → 113/120. 실제 목표 완료는 양쪽 4/120 |
| attention을 바꾸면 생성 영상 어디가 변하나? | [5조건 비교 MP4](libero_gt/attention_video/plate_on_stove_attention_delta_4fps.mp4) · [수치 JSON](libero_gt/attention_video/plate_on_stove_attention_delta.json) | 공개 시연의 첫 관측 한 건. 모델이 만든 미래 RGB·단어 확률과 조건 간 차이 |
| 학습 없이 attention을 바꿔 실제 행동을 실행하면? | [N4 실제 행동 비교](libero_gt/rollouts/inject_report_inits0-4.txt) · [에피소드별 원표](libero_gt/rollouts/inject_rows_inits0-4.csv) | Goal 30회에서 지시 물체 최초 이동 11→27. Object까지 포함한 80회의 변경 목표 성공은 6→5 |
| 원인 분석과 후속 학습 결과 전체를 보려면? | [영상·행동 지시 교환](libero_gt/imagination/swap/swap_report.txt) · [학습·일반화 종합](final/SUMMARY.md) | 모델 행동이 예측 영상과 지시문 중 어느 쪽을 따르는지, 학습 시드·새 위치·원래 과제에서 결과가 유지되는지 |
| 초기 RoboFollow·RoboTwin 실험은? | [초기 점검](robofollow_setup/README.md) · [공개 정책의 세 과제 평가](phase3/phase3_sanity.json) | 정지 정책 점검과 실제 공개 정책 평가를 각각 보관 |

## 시뮬레이터의 실제 행동과 모델의 미래 예측

| 폴더 | 실험명과 보관 자료 |
|---|---|
| [실제 행동 궤적과 성공률](libero_gt/rollouts/rollout_report.txt) | 실제 LIBERO 행동, 원래·변경 지시, IDM과 첫 화면 기반 정책, 예측·실행 방향 일치율. `rollout_rows.csv`는 회차별 표 |
| [앞선 접시·스토브 실험](libero_gt/plate_on_stove_idm_closed_loop/README.md) | 지역 attention을 바꾼 세 정책이 동일 초기 상태에서 실제 행동을 실행한 비교 |
| [시연 예시 그림](libero_gt/demo/summary.png) | 평가에 쓰는 시연 예시를 정리한 이미지 |
| [미래 영상과 손 이동 판정](libero_gt/imagination/imag_judge_report.txt) | 생성 영상에서 손이 어느 물체에 접근하는지 추적. 하위 [영상·행동 지시 교환 실험](libero_gt/imagination/swap/swap_report.txt)은 저자 표기 X3′ |
| [여러 노이즈 시드에서 영상 선택](libero_gt/bestofn/bestofn_report.txt) | X4는 같은 입력으로 16개 미래를 생성해 선택하는 실험. 같은 보고서의 X2′는 영상 단계에서 텍스트 CFG 강도를 바꾼 실험. X5는 실제 [롤아웃 코드](../scripts/libero_gt/imag_rollout.py)의 테스트 시점 시드 선택 옵션 |
| [원래 지시를 음성 프롬프트로 사용](libero_gt/neggd/neggd_report.txt) | 변경 지시와 원래 지시 사이의 노이즈 예측 차이를 이용한 유도 강도 비교 |

## 장면 편향과 attention 분석

| 원래 이름 | 실험명과 대표 결과 |
|---|---|
| `n1` | [훈련 장면의 물체 위치 편향](libero_gt/n1/n1_report.txt). 지시 대상의 위치와 훈련 장면의 대상 위치를 비교 |
| `n2_remove` | [이전 지시의 물체를 장면에서 제거](libero_gt/n2_remove/n2_remove_report.txt). 제거 전후에 영상 속 손이 새 목표에 접근한 비율 |
| `n3_attn` | [지시 단어가 물체 위치에서 받는 attention](libero_gt/n3_attn/attn_report.txt) · [조건별 측정표](libero_gt/n3_attn/attn_rows.csv). 모델 내부 관측 |
| `n4_inject` | [단어와 위치의 attention 점수에 편향 추가](libero_gt/n4_inject/n4_inject_report.txt) · [개입 방식 그림](libero_gt/n4_inject/n4_plate_attention_bias_ko.png). 생성한 두 영상 구간의 방향 판정 |
| `attention_video` | [지시문 단어 중 1위](libero_gt/attention_video/plate_on_stove_instruction_4fps.mp4) · [전체 프롬프트 단어 중 1위](libero_gt/attention_video/plate_on_stove_prompt_4fps.mp4). 같은 셀의 서로 다른 비교 대상. [재현 명령](../scripts/libero_gt/attention_video/README.md) |

## 학습·과제 일반화

| 폴더 | 실험명과 보관 자료 |
|---|---|
| [보상 가중 회귀 학습](libero_gt/rwr/eval_r1_report.txt) | RWR 1·2차, 훈련·샘플링 시드와 보류 과제, [Object 평가](libero_gt/rwr/eval_r1_object_report.txt), [첫 움직임 이후 회차별 측정표](libero_gt/rwr/after_touch_rows.csv) |
| [RWR 학습 조건 비교](final/SUMMARY.md) | `1_train_seed`는 학습 시드 반복, `2a_nofilter`는 보상 필터를 뺀 학습, `2c_onpolicy`는 개입 없이 자체 생성한 데이터로 학습. 각 하위 폴더에 학습 로그 |
| [기존 과제 성능 유지](final/3_forgetting/orig20_table.csv) | 원래 지시를 사용한 기존 20개 과제의 결과 |
| [물체 위치 일반화](final/4_position/place_meta.csv) · [새 배치 자체수집](final/6_onpolicy_position/heldout/place_meta.csv) | 기존 위치 편향과 무작위 배치 조건. `6_onpolicy_position`에는 1회차 훈련 로그 포함 |
| [GRPO 예비 실험](final/5_grpo/grpo_smoke_summary.txt) | 소규모 정책 업데이트 점검. [전체 진행 상태](final/STATUS.md)에는 중단·미완료 조건도 기록 |

## 평가 기준 및 입력 점검

| 폴더 | 용도 |
|---|---|
| [기준 장면표](libero_gt/gt_all24/verification.json) · [다섯 초기 상태의 16조건 표](libero_gt/gt_all24_5init/gt_table_imagination_main16.csv) | 지시문, 원래 목표, 변경된 목표, 시뮬레이터 좌표·판정 대상 |
| [손 추적 점검](libero_gt/cotracker_check/summary.json) · [영상 방향 판정기 검증](libero_gt/judge_check/judge_report.txt) | CoTracker의 픽셀 오차와 시연에서 손의 진행 방향을 판정하는 규칙의 정확도 |
| [LIBERO 데이터와 좌표 규칙](libero_gt/README.md) | 원본 데이터 배치, 카메라 회전, 초기 상태, 과제 선별과 검증 방법 |
| [RoboTwin 실험값](phase3/phase3_sanity.json) · [시뮬레이터의 원래 출력](phase3/raw_evaluate_results) | 병 정렬, 크기순 블록, 바구니에 캔 넣기. 과제당 10회 |
| [RoboFollow 초기 점검](robofollow_setup/README.md) | `smoke_hold`, `smoke_hold2`, `smoke_t1`, `plumbing_test`, `slide7.json`의 원본을 용도별로 모았다. 옛 경로는 호환용 |

`results/`는 검토한 보고서·집계표·대표 영상을 보관한다. `runs/`는 로컬 실행 중 생긴 입력, 원본 배열, 매 단계의 상태·행동, 캐시와 로그를 보관한다. 이번 실험에서 A의 첫 원자료 경로는 저장소 루트 기준 `runs/libero_goal/plate_on_stove/closed_loop_01/A/init00.npz`이며, 완료된 실행에서 생성된다.
