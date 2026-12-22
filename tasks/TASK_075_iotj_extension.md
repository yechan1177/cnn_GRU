# TASK 075: IoT-J 확장 원고와 추가 연구(docs/46)

ESL 레터를 IEEE Internet of Things Journal 정규 논문으로 넓힌다. 이중 게재 기준을 넘도록 새 이론·새 실험을 더한다.

## 진단(연구 책임자)
- ESL 한계 1: 세션 길이 N을 미리 알아야 예산 K를 정할 수 있다.
- ESL 한계 2: 다중 장치 실험이 장치별 기록량이 같은 경우만 다룬다(라운드로빈, 에피소드 길이 동일).
- docs/43 미결: 서버 몫 조정 할당의 폐루프 효과를 확인하지 않았다(장치 128대에서 로컬 할당은 무작위로 무너짐).

## 체크리스트
- [x] 태스크 문서 생성
- [x] 정리 3(길이 상한만 알면 사후 선별과 정확 일치) 구현: `StreamingCARE(flexible=True)`, `finalize(k, r)`
- [x] 2단계 몫 조정 프로토콜(시작: 길이 상한 → 보관 상한, 종료: 실제 길이 → 몫) 구현, 불균등 장치 배정, Webster 배분
- [x] 테스트(정리 3, 프로토콜 = 오라클 조정 할당 비트 일치, 보관 상한)
- [x] 사전 등록 docs/46(H1~H5) 커밋·푸시 후 실행(675a13b)
- [x] 선별 수준 분석(불균등 장치, N ∈ {1, …, 128}): H4·H5 달성
- [x] 폐루프(test6, 시드 5개): full, random_shared, care, care_fleet128, care_fleet128c, care_fleet128h → H1·H2·H3 달성
- [x] 결과 보고 docs/47(사후 민감도: t 구간, 선택 집합 겹침 포함), 원고 초록·기여·VI-F·결론 반영
- [x] 시드 확장 사전 등록 docs/48 + `seed_ext_suite.py` + 테스트(`tests/test_seed_ext.py`)
- [x] 시드 확장 실행(시드 5~9, 작업 30개)과 결과 보고 docs/49, 원고 VI-F 〔대기〕 반영: X1~X4 모두 달성(시드 10개, 부트스트랩·t 구간 하한 ≥ −0.05). 원고 초록·기여 3·VI-A·VI-F(표 5)·한계·결론, ESL 원고 F1·F2 문장 갱신
- [x] 무작위 대비 우월성 사전 등록 docs/50 + `random_sup_suite.py` + 테스트(`tests/test_random_sup.py`). 비열등 한계 0.05가 무작위와 중앙 CARE의 차이(약 0.03)보다 넓은 약점 대응
- [ ] 무작위 기준선 시드 5~9 실행(작업 10개)과 결과 보고 docs/51, 원고 VI-F·한계·초록·결론 반영
- [x] IoT-J 한국어 초안 `paper/manuscript_iotj_ko.md`(docs/46 결과·보드 수치 칸은 〔대기〕)
- [x] docs/41, TASK_074, README 갱신(결과 보고 뒤 한 번 더)
