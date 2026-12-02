# Protocol — RoboFollow × FAST-WAM (Stage A)

근거·인용·URL은 `notes/research_robofollow_fastwam.md`, `notes/research_metrics_tools.md`에 있음. 이 문서는 우리가 따를 규칙만 요약.

## 1. 체크포인트 가용성 (Option A vs B)

| ckpt | 학습 데이터 | 용도 |
| --- | --- | --- |
| `yuanty/fastwam/robotwin_uncond_3cam_384.pt` (12.04 GB) | RoboTwin 2.0 표준 50 task | **Phase 3 sanity check 전용** |
| `libero_uncond_2cam224.pt`, `libero_optional_idm_2cam224.pt` | LIBERO | 사용 안 함 |
| RoboFollow로 fine-tune한 FAST-WAM | — | **공개되지 않음** |

- RoboFollow 저자 답변(GitHub issue #1): Table 1의 FAST-WAM은 `robotwin_uncond` ckpt가 아니라 **Wan2.2 + ActionDiT 초기화에서 3,750 episode로 fine-tune**.
- 따라서 **Option A 불가 → Option B(학습) 필요**. `robotwin_uncond` ckpt를 RoboFollow에 zero-shot으로 돌리는 것은 가능하지만 Table 1과 비교 불가 (instruction·task 분포가 다름).

## 2. RoboFollow 평가 프로토콜 (Scene 2 중심)

- RoboTwin commit `6dde5715…`, ALOHA AgileX 양팔, 카메라 3개(320×240), clean background (`protocol.yml`)
- Scene 2 eval task 수: L0 16 / L1 24 / L2 68 / L3 24
- task당 10 round → Scene 2 episode 수: L0 160 / L1 240 / L2 680 / L3 240 (총 1,320)
- seed = `42 + round·100 + stable_hash32(task) % 1000` (`evaluate.py`, base seed 42)
- episode = policy 호출 10회 × 50 action, sim 15 step/action, TOPP stepper (기본). early stop 없음
- **Intent 판정:** 첫 gripper close 시점에 지시된 물체가 가장 가까운 물체이고, 수평 거리 7 cm 이내
- Stage 점수: grasp (pickup task 0.8, 그 외 0.4), action 0.4, 팔 복귀·정지 0.2
- IS / ES = episode 평균 intent / exec score. CR = task별 평균 후 task 평균 (task-macro)
- 학습: FAST-WAM batch 64 × 15K step, 3,750 episode (75 task × 50 demo). ckpt 선택은 L0 수렴 기준 (구체 절차 없음 → 마지막 step 15K 사용, L1–L3는 보지 않음)

## 3. 보고 수치 (Table 1, FAST-WAM, IS / ES / CR %)

| Scene | L0 | L1 | L2 | L3 |
| --- | --- | --- | --- | --- |
| S1 | 83.1 / 83.1 / 94.4 | 0.0 / 0.0 / 0.0 | 13.0 / 4.0 / 3.1 | 41.9 / 36.2 / 31.1 |
| S2 | 82.5 / 76.5 / 85.0 | 32.0 / 14.1 / 11.7 | 24.8 / 20.4 / 14.6 | 18.0 / 5.3 / 2.9 |

- "Scene 2 16 task / 800 episode analysis subset"에는 FAST-WAM이 없음 (π0.5, Qwen-GR00T, LangForce만). 즉 Scene 2만 학습한 결과는 논문 어디와도 직접 비교 불가

## 4. 진단 실험 정의 (우리 것)

사용자 지시(11-18): **spotlight 최소 세트 = B0 + B1(shuffled) + B1-a, 가능하면 T1**. shuffled가 메인, blank는 보조. 예측 영상(V)은 우선순위 낮춤, 대안은 feature probing.

| ID | 정의 |
| --- | --- |
| B0 | 학습한 ckpt로 Scene 2 L0–L3 공식 eval. Wilson 95% CI |
| B1-shuffled (메인) | 같은 scene의 다른 task instruction으로 교체 (wrapper에서 `set_instruction` 치환, 매핑 고정 seed) |
| B1-blank (보조) | `""` (empty string). LIBERO-Plus는 구현 방식을 밝히지 않음 → 우리 정의로 명시. zero embedding은 가능하면 추가 |
| B1-paraphrase | 학습 instruction variant 중 eval instruction과 다른 것 (LLM 재작성 없음) |
| B1-a (L1 taxonomy) | (i) 학습 때 타겟 위치로 감 (ii) 다른 distractor (iii) 타겟 맞고 실행 실패 (iv) 의미 있는 움직임 없음. "어느 물체로 갔나" = 첫 gripper close 시점 EEF와 수평 7 cm 이내 최근접 물체 (RoboFollow intent 판정과 동일 기준). close가 없으면 EEF가 처음 X = 7 cm 이내로 접근한 물체. 위치 기준 (i)은 L0 layout에서 그 instruction의 타겟 좌표와 7 cm 이내 |
| T1 | 타겟을 빈 자리로 옮긴 layout (RoboFollow에 없는 우리 추가 split). 빈 자리로 손을 뻗으면 positional shortcut |
| LIS (5c, 보조) | instruction 변경 시 action chunk L2 거리 ÷ noise seed만 변경 시 거리. **우리가 정의한 보조 지표** |
| V (5d, 선택) | RoboTwin 경로의 FAST-WAM은 `infer_action`만 호출. 영상 디코딩 `infer_joint`는 LIBERO eval에만 연결 → adapter 추가 필요. 우선순위 낮음 |

## 5. 비용 추정 (2× B200, 공유 중)

| 항목 | 추정 |
| --- | --- |
| 다운로드 | RoboFollow data 40.4 GB (Scene 2만 8.0 GB), Wan2.2-TI2V-5B 34 GB, RoboTwin assets 15–25 GB, robotwin_uncond ckpt 12 GB |
| Option A | 불가 (ckpt 없음) |
| Option B 학습 | batch 64 × 15K step ≈ 20–40 GPU-h (step당 비용은 데이터 양과 무관 → full 3,750과 Scene 2만이 같은 compute). 현재 GPU 공유로 wall time은 더 길어짐 |
| Scene 2 eval 1회 (1,320 ep) | ≈3–4 h wall (sim 병목). B1 조건 3개 추가 시 ×4 |

→ 가장 적은 compute 옵션은 "full 3,750 episode 학습"과 compute가 같으므로 **원칙대로 full 학습**을 추천 (Table 1과 직접 비교 가능). 차이는 다운로드 32 GB.

## Ambiguities

- ckpt 선택 "L0 수렴"의 절차 미기재 → 15K 최종 step 사용
- learning rate, GPU 수, eval 시 action chunk 길이 미기재 → FAST-WAM RoboTwin config 값(`robotwin_uncond_3cam_384_1e-4.yaml`, lr 1e-4) 사용 예정
- Scene 2 L3 bowl-reference 버그가 2026-10-17 release에서 수정됨 → 현재 main `f642e3d` 사용
- blank instruction 구현 방식은 선행 연구에서 미기재
- EWMBench의 "NDTW"는 Ilharco nDTW가 아님 (1/정규화 DTW). V를 하면 Ilharco 정의를 쓰고 EWMBench 구현은 참고만
