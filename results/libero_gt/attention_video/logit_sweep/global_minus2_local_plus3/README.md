# 접시 단어 확률 · 전역 −2·주변 +3

시드 42, 동일 관측. 공유 JSON의 조건 키는 `negative`, 원본 NPZ에서 확률 배열 이름은 `probability_negative`다. 확률은 전체 text key에 대한 softmax에서 얻었다.

| latent 시간칸 | 주변 9셀 평균 | 바깥 40셀 평균 |
| --- | --- | --- |
| 0 | 0.30656% | 0.02217% |
| 1 | 0.22706% | 0.01202% |
| 2 | 0.26122% | 0.01431% |
| 전체 | 0.26495% | 0.01617% |

**공개 원장·비교 자료**

- [기본과 4가지 개입의 4fps 열지도](../../plate_on_stove_attention_delta_4fps.mp4)
- [전체 원 측정 JSON](../../plate_on_stove_attention_delta.json)

**이 체크아웃의 원자료** · 아래 경로는 저장소 루트 기준이다.

- `runs/attention_video/plate_on_stove/n4_pair_01/five_conditions.npz`
