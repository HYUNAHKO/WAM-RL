# 바뀐 물체를 실제로 집어 놓은 행동으로 FastWAM 학습하기

목표는 물체 위치나 이름이 바뀌어도 **시도 한 번에 요청받은 물체를 집고 공식 목적지에 놓는 비율**을 높이는 것이다. 먼저 동결한 정책에서 성공·실패를 모두 수집한다. 같은 입력에서 달라진 행동과 실제 성공이 짝지어졌을 때만 선호 학습에 넣는다. 잡은 듯 보이는 생성 영상이나 과거의 성공률 표에는 행동 학습에 필요한 같은 시점의 관측·실행 제어 자료가 없다.

## 어떤 성공을 수집하나?

| 분류 | 실제로 기록할 증거 | 언제 제외하나? |
|---|---|---|
| 대상 이름 변경 | 원래와 변경된 BDDL의 목표 물체 ID, 실제 지시문과 predicate, 해당 물체의 전체 위치 궤적 | 문구만 별칭으로 바뀌고 목표 ID가 같으면 언어 별칭 실험으로 따로 센다. 다른 물체를 올렸거나 목표에서 실패한 궤적에는 음성 라벨을 준다. |
| 위치 변경 | 공식 위치 교란 파일과 대응 원본의 해시, 같은 초기상태 번호, 두 관측에서 목표의 실제 초기 좌표와 이동량 | 초기화 파일 이름만 달라지고 실제 위치가 같으면 물체 위치가 이동한 사례로 세지 않는다. |
| 물리적 완수 | 당시 활성화된 공식 BDDL 성공이 처음 참이 된 시점, 20 Hz 행동·물체 위치·접촉, 시간표가 있는 실제 두 카메라 RGB | 초기부터 성공인 상태, 중도 중단, 최대 400제어에 미달한 미완료 실패, 예측 동영상의 영상 채점은 제외한다. |

**수집량과 성공률을 따로 센다.** `success@1`은 시작 전에 정한 정책·시드 하나로 각 물리 초기상태를 딱 한 번 시도한 분수다. 후보 수집은 전체 실행 횟수, 공식 성공 건수, 동일 행동을 제거한 독립 궤적 수, K번 내 최소 한 번 성공한 서로 다른 입력 수, 학습에 쓸 수 있는 양성–음성 쌍 수로 나눈다. 비교군의 공식 성공도 있어야 어떤 정책이 좋아졌는지 말할 수 있다. 부모 데이터에서 추린 유사 사례나 한 궤적의 수백 프레임은 독립 성공 수에 더하지 않는다.

## 무엇을 한 쌍으로 저장하나?

`scripts/libero_gt/collect_placement_preferences.py`가 실제 시뮬레이터에서 두 카메라를 붙인 224×448 RGB, 8D 로봇 상태, 시뮬레이터 reset, 각 의사결정 시각·32개 예측 행동·실제 실행한 7D 제어, 성공·접촉·실제 RGB를 기록한다. 원 모델명과 체크포인트 SHA, 수집 정책과 noise seed를 궤적별로 남긴다. 원래 gripper 출력은 LIBERO에 전달할 때 부호로 이산화한다. 연속 출력도 보존한 자료는 별도로 표시한다.

`scripts/libero_gt/export_placement_preferences.py`는 같은 지시문·정확한 BDDL·목표 ID·물리 초기상태·환경 seed·양카메라·proprio인 성공/실패를 짝짓는다. 수집한 정책이나 생성 noise seed가 서로 달라도 된다. 한 입력에는 최대 한 쌍을 주고 동일한 실행은 중복 제거한다. 각 쌍의 첫 행동 분기에서 그 이전 제어 이력과 **양 RGB·8D proprio가 바이트 단위로 같음**을 다시 확인한다. 이때 실제 실행한 공통 길이(보통 최대 10)까지만 약한 에피소드 선호 라벨을 준다. 이미 달라진 상태의 다음 행동 둘을 지도 쌍으로 만들지 않는다. 전체 궤적에는 별도 참조와 SHA가 있다.

- `episodes.jsonl`은 원본 trace의 상대 경로와 SHA, 행동 빈도, 최초 2cm 이동 물체, 최대 높이 및 양패드 동시 접촉을 담는다. 양패드 동시 접촉 항목에는 탁상 위에 있는 경우도 포함한다.
- `pairs.jsonl`은 `prompt`, `context`, `chosen`, `rejected`, `matched_decision`을 담는다. 시작/끝 인덱스로 양쪽 `actions[start:stop]`을 읽고 각 `replan_rgb[decision_index]`, `replan_state[decision_index]`를 바로 대조할 수 있다.
- `summary.json`은 후보·고유 궤적·공식 성공·페어·훈련 페어 수를 분리한다. 동일 물리 reset 또는 같은 장면 가족·초기상태 번호에 해당하는 이름/위치 변형이 여러 split에 나타나면 중단한다. 이름·위치별 일반화를 측정할 때는 완전히 별도로 예약한 장면군/배치·변형을 쓰고, 이전 연구의 보류 30–34를 학습에서 제외한다.

## 연속 행동에 어떤 손실을 쓰나?

한 쌍의 같은 관측 c에서, 행동 후보 a⁺/a⁻를 목표 FastWAM의 데이터 통계로 정규화한다. 체크포인트 고유의 그리퍼 좌표도 역변환한다. 실행 부호 `g_env = sign(1−2g_data)`이므로 연속 마진을 저장한 경우 `g_data = (1−margin)/2`다. 마진 없는 데이터는 실제 이산 명령으로만 감독하거나 gripper 성분을 별도 제외하는 선택이 필요하다. 두 후보에 동일한 시간 σ와 표준 잡음 ε를 사용한다. 모델 입력은 `z=(1−σ)a+σε`, 속도 정답은 `ε−a`다.

동결 reference와 학습 actor가 동일한 입력을 읽을 때 각각의 가중 평균 제곱 속도 오차를 E_ref, E_θ라고 하자. D(a)=E_θ(a)−E_ref(a)로 두면 후보별 손실은 `−log sigmoid(β[D(a⁻)−D(a⁺)])`이다. `scripts/libero_gt/flow_action_preference.py`는 이 flow-denoising **근사 선호 목적함수**를 구현한다. 실제 실행한 공통 prefix만 점수화하고 이후 token의 입력은 양쪽에서 동일한 잡음으로 채운다. 결정론적 Euler 추론 경로에 문장 log-probability를 붙이지 않는다. Wallace 등의 Diffusion-DPO와 flow-matching 일반화 연구는 이미지 선호 학습에서 근거를 제공한다. 이 손실로 로봇 성공률이 오른다는 것은 물리 실행으로 검증해야 한다. [Diffusion-DPO](https://arxiv.org/abs/2311.12908) · [flow-matching 유도와 가정](https://arxiv.org/html/2605.21123v1)

**어느 가중치를 학습하나?** 첫 후보는 원본 FastWAM의 action expert 일부다. 영상·텍스트 인코더, 데이터 정규화기와 reference를 동결한다. 동일 관측으로 계산한 video key/value, prompt+proprio를 양쪽에 사용하고, gradient가 허용되는 `_denoise_action_with_video_cache`를 actor에서 호출한다. `infer_action` 자체에는 no-grad가 걸려 있다. Optional-IDM으로 확장할 때도 한 frozen reference가 공통 관측과 고정 시드에서 만든 **같은** 미래 video cache를 양쪽 action에 사용한다. 양 수집 정책이 서로 다르게 생성한 미래를 그대로 각 라벨에 붙이면 조건과 행동 선호가 섞인다. 원본 FastWAM에서는 미래 영상만 선호 학습해도 기본 action query가 그 영상을 읽지 않는다. [FastWAM 모델 코드](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/src/fastwam/models/wan22/fastwam.py#L703-L738)

**학습 여부를 정하는 기준.** 처음으로 유효한 쌍이 나오면 RGB와 원시 제어 인덱스, BDDL/접촉·영상 및 분기 조건을 직접 확인한다. 한두 쌍이면 데이터 경로와 gradient 부호만 검증할 수 있다. 탐색용 학습을 진행할 실무 기준의 예로, 학습용 서로 다른 물리 초기조건 20개 이상에서 유효쌍을 모으고 이름/위치 변형 각각에 양성과 실패가 있는지 보며, 최소 10개 다른 배치를 학습 전 공개하지 않고 예약한다. 이 숫자는 효과를 보장하는 통계적 경계가 아니다. 단일 GPU에서 동결 reference의 velocity를 미리 구하고 action adapter의 소량 update부터 비교할 수 있다. 사전/사후 동결 checkpoint의 `success@1`을 같은 물리 시작과 seed에서 실제 재측정하고, K후보 선별률·물체별 첫 접촉·운반·목표 성공은 별개 표에 적는다.

## 실제 코드로 재현

저장소 루트의 다음 명령은 완료 trace를 새 경로에 내보낸다. 유효쌍이 있으면 `matched_prefixes.npz`에 공통 RGB·8D proprio와 양쪽 실행 제어를 직접 저장한다. `valid_prefix`가 참인 인덱스만 유효하며 양쪽 연속 그리퍼 마진의 유무도 담는다. `pairs.jsonl`의 `training_tensor_row`가 같은 NPZ의 행 번호다.

```bash
r=runs/libero_goal/plate_on_stove/placement_search_01
python -B scripts/libero_gt/export_placement_preferences.py "$r/preference_candidates" "$r/export_for_training"
```

작은 학습 실험을 승인하고 훈련용 쌍을 확보한 후 아래처럼 시작할 수 있다. 최초 실행에서 새 결과 디렉터리를 만든다. 원본 모델의 마지막 1024→7 투영 7,175개 파라미터만 바꾸며 한 개 모델을 읽는다. 각 쌍에 대해 동일한 잡음/시각으로 원본의 실제 30-block action 특징과 reference 출력을 계산한다. FP32 차이만 최적화한 뒤 BF16 배포용 투영 `original_action_head.pt`를 저장한다. 각 update의 loss·gradient norm·규준 데이터 해시를 `training_receipt.json`에서 확인할 수 있다. 승인 전 이 명령은 실행 계획이며, 하나의 미니배치가 업데이트되더라도 성능 증명은 별도 시험이 필요하다.

```bash
WAM_ROOT="$PWD" PYTHONPATH="$PWD/scripts/sitecustom" \
  runs/attention_video/plate_on_stove/.venv/bin/python -B \
  scripts/libero_gt/train_original_preference_head.py "$r/export_for_training" "$r/first_head_pilot" \
  --steps 1 --lr 1e-4 --beta 0.1 --seed 2026
```
