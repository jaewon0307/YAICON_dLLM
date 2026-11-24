# NemoTreeon Diffusion 연산량 감사

동일 토큰열을 생성한 문항을 두 반복에서 확인한 뒤 비교했다. C2의 선형 B64 대비 요청당 주요 행렬 FLOPs는 14.38–18.64% 증가했다. R1 FP32에서는 512문항 모두 같은 토큰열을 생성했고, 같은 128노드의 draft 점수 기반 트리 대비 GSM8K에서 3.02%, MATH에서 3.20% 감소했다.

`count_flops.py`는 봉인된 생성 로그의 실제 draft·검증 위치 수, 확정 토큰 수, prefill 길이와 체크포인트의 모델 구조를 결합한다. 각 요청의 prefill·draft·검증 호출이 `1 + 2 × 회차 수`인지 검증했다. 원래 tokenizer와 프롬프트 템플릿으로 prefill 길이를 얻고, 각 회차가 시작할 때의 KV 길이는 직전까지 확정한 토큰 수로 계산했다. FMA는 2 FLOP으로 계수했다.

포함한 항목은 Q/K/V/O 투영, MLP, draft 전용 LoRA, vocabulary 출력 head, attention의 QKᵀ 및 AV, NemoTreeon의 전이 점수 행렬곱이다. Prefill은 causal 삼각형, draft는 직사각형으로 계산했다. 주요 추정에는 AR 검증에서도 입력 텐서의 dense 직사각형을 사용했다. `attention_low_delta_pct`와 `attention_high_delta_pct`는 AR 검증에 한해 baseline의 causal 가시 셀과 트리의 prefix 및 self를 하한으로 두고 직사각형 상한과 교차 비교한 민감도다. 벤치마크의 모든 트리 조상 마스크는 기록되지 않아 하한에 트리 조상 셀 수를 추가하지 않았다.

GPU 확인에는 유휴 A100 80GB 네 장을 사용했다. FP16과 BF16 각각 문맥 길이 256·1536에서 세 방법의 실제 forward를 관찰했다. `profile_shapes.py`가 수집한 투영·출력 head의 FLOPs 합계는 산식과 네 조건, 세 방법에서 모두 일치했다. 실제 attention의 head·query·key 크기와 레이어 수를 확인했다. FP16은 FP32 출력 head, BF16은 native BF16 출력 head다.

이 수치는 실제 실행의 연산 텐서 크기를 바탕으로 한 주요 행렬 연산량이다. GPU 명령 카운터, 하드웨어 타일 패딩, RMSNorm·활성화·softmax의 소규모 연산, 정렬·탐색, KV 메모리 이동, 오프라인 조회표 생성 비용은 별도다. 서버의 GPU 성능 카운터는 관리자 권한으로 제한되어 있다.

`summary.csv`은 비교 대상·정밀도·과제별 결과이며 `per_request_flops.csv`에는 반복별 수치와 동일 출력 표시가 있다. 전체 문항 수치는 출력 길이가 달라질 수 있으므로 동일 작업 대비 계산 효율은 `exact_output_both_repeats` 행으로 판단한다. 두 반복은 독립 문항으로 취급하지 않는다.
