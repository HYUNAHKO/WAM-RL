# 지시문 단어 중 영역별 attention 1위

동일한 실제 추론의 3개 시간칸×7×7셀이다. 표는 각 셀에서 1위가 된 단어·해당 범위 안의 위치와 칸 수를 센다.

| 단어 | 토큰이 속한 단어 위치 | 1위 셀 수 |
| --- | --- | --- |
| stove | 6 | 145 |
| plate | 3 | 1 |
| Put | 1 | 1 |

**공개 원장·비교 자료**

- [해당 4fps 영상](../../plate_on_stove_instruction_4fps.mp4)
- [캡처 설정과 원본 집계](../../provenance.json)

**이 체크아웃의 원자료** · 아래 경로는 저장소 루트 기준이다.

- `runs/attention_video/plate_on_stove/replay_01/attention.npz`
