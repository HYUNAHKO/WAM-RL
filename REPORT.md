# REPORT — FAST-WAM on RoboFollow: reproduction + diagnosis (Stage A)

상태: **작성 중.** 아래 표의 빈칸은 not run. 숫자는 실제 실행 결과만 채움.

## 1. TL;DR

- 재현 여부: not run yet (학습 진행 중)
- 발견: —
- 다음 단계: —

## 2. Setup

- 하드웨어: NHN `ADCN-HA-1115184515`, NVIDIA B200 ×2 (GPU1은 다른 사용자 학습이 사용 중이라 GPU0 1장만 사용), driver 580.95.05
- Commits: RoboFollow `f642e3d`, RoboTwin `6dde571` (RoboFollow 지정), FastWAM `7faa711`, FastWAM 번들 RoboTwin `bf44be5` (Phase 3만), co-tracker `82e02e8`, EWMBench `3a5531c`
- 초기화: Wan2.2-TI2V-5B + ActionDiT (Wan22 보간). RoboFollow issue #1과 같은 초기화
- 데이터: RoboFollow 75 task × 50 demo = 3,750 episode (instruction variant별로 LeRobot episode 11,450개, 고유 instruction 217개)
- GPU 시간: (학습 종료 후 기록)

## 3. Protocol & deviations

| 항목 | 논문 | 우리 | 이유 |
| --- | --- | --- | --- |
| torch | RoboTwin 2.4.1 / FastWAM 2.7.1 | 시뮬 2.9.1+cu130, 학습 2.7.1+cu128 | 2.4.1은 B200(sm_100) 미지원 |
| warp | (미지정) | 1.8.1 | 1.19에서 cuRobo가 쓰는 `wp.torch` 제거 |
| 학습 batch | 64 | 64 = micro 8 × accum 8, GPU 1장 | 단일 GPU 메모리 |
| Wan T5/VAE 파일 | ModelScope 변환 safetensors | 원본 Wan-AI .pth (hash 등록, 동일 가중치) | 다운로드 속도 |
| 정책 호출당 실행 action | 미기재 | 24 (FastWAM RoboTwin 기본 replan) | 논문 미기재 |
| ckpt 선택 | L0 수렴 기준 (절차 미기재) | 15K 최종 step | L1–L3를 보고 고르지 않기 위해 |
| Phase 3 episode 수 | task당 100 | task당 10 | sanity 목적 |

## 4. Quantitative

### 4.1 Phase 3 sanity (공개 RoboTwin ckpt, demo_clean)

| task | ours (n=10) | Wilson 95% CI | reported (n=100) |
| --- | --- | --- | --- |
| adjust_bottle | 100 | [72.2, 100] | 100 |
| blocks_ranking_size | 90 | [59.6, 98.2] | 94 |
| place_can_basket | 80 | [49.0, 94.3] | 71 |

### 4.2 재현 (Scene 2, IS / ES / CR)

not run

### 4.3 B1 언어 ablation (ΔIS)

not run

### 4.4 B1-a L1 failure taxonomy

not run

### 4.5 LIS (5c), 예측 영상 (5d)

not run

## 5. Qualitative

not run

## 6. Anomalies

- 고유 instruction은 217개 (README는 229 variant). 일부 variant 문장이 task 간에 겹침 — 확인 필요

## 7. Validity checklist

- [ ] RoboFollow와 같은 eval 스크립트, episode 수, seed를 썼다 (wrapper는 같은 `run_once`/seed 식 사용. 확인 예정)
- [ ] L1–L3 배치와 instruction이 학습 데이터에 없다 (layout hash로 확인)
- [x] ckpt 선택을 L0 기준으로만 했다 (최종 step 고정, L1–L3 미참조)
- [ ] 모든 수치에 n과 CI가 있다
- [x] blank instruction 구현 방식 명시: empty string `""` (FastWAM prompt template 안에 들어감). zero embedding은 not run
- [ ] 5d를 했다면 tracker를 실제 rollout으로 먼저 검증했다 (5d not run)
- [x] 돌리지 않은 것은 "not run"으로 표시

## 8. 가설 판정

not run

## 9. Open questions

- GPU1 사용 여부 (현재 다른 사용자 학습 중)
