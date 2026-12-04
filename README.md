# snu_taxi_sampling_planner

SNU Taxi 스택의 기본 local planner(`planner:=sampling`)입니다. 규칙 기반 샘플링 planner로,
Frenet lattice 후보를 만들어 시간 정렬 박스 충돌 검사로 고르고 pure pursuit로 (가속도, 곡률)을 냅니다.
RL planner([`snu_taxi_rl_planner`](https://github.com/SNU-Tak/snu_taxi_rl_planner))와 입출력이 같고,
같은 구동 층([`snu_taxi_actuation`](https://github.com/SNU-Tak/snu_taxi_actuation))을 거칩니다.

## 입출력

```
/localization/<ego>/odometry            ─┐
/perception/<ego>/route/center (경로)   ─┤
/perception/objects (CARLA GT 물체)     ─┼─> sampling_planner (5 Hz) ─> /planning/<ego>/command (PlannerCommand)
/route_planner/<ego>/goal_request       ─┤                           ─> /sampling_planner/<ego>/path   (선택 경로)
offline map lane (주행 가능 영역)        ─┘                           ─> /sampling_planner/<ego>/status (JSON)
```

물체는 거리 제한 없이 들어오고, planner는 PlanT v9과 같은 범위 안만 씁니다: PlanT 타원(옆·뒤 50 m, 앞쪽 배율 2)
**그리고** ego 중심 64 m 원 안 → 앞 64 m, 옆·뒤 50 m (`object_range`, `object_range_front_scale`, `object_range_max`).
(2026-11-30: 60 m 원 → ±64 m 정사각형, 2026-12-01: PlanT v9 범위(snu_taxi_eval README)와 맞춤)

## 한 주기 (5 Hz)

1. **기준선** (`geometry.py`): 경로 중심선을 uniform cubic B-spline으로 평활하고 호 길이 s로 다시 샘플합니다.
   ego를 투영해 (s, d)를 얻고, 기준선에서 `off_route_m`(8 m) 넘게 벗어나면 `stop_request`를 냅니다.
2. **후보** (`lattice.py`): 목표 횡오프셋 −4.0…+4.0 m(0.5 m 간격, 중앙 ±1 m 안은 0.25 m 간격, 21개) × 전이 길이 3개 = 63개.
   각 후보는 현재 (d, d′, d″)에서 목표 오프셋까지 quintic 다항식이고, 길이는 max(8 s × v_nom, 40 m)입니다.
3. **실현성**: 곡률 |κ| ≤ 0.9 × 0.46 1/m, 차체 footprint 네 모서리가 주행 가능 영역(`drivable.py`) 안.
   도로 끝(2026-12-02): Driving·Shoulder·Parking 차선을 합친 영역의 바깥 가장자리(연석·보도·잔디)까지 거리를
   차체 모서리와 옆면 중점에서 잽니다(차선 사이 경계는 가장자리가 아님). `edge_soft`(0.6 m)보다 가까우면
   `w_edge`(400)·(부족한 거리)²·시간을 비용에 더합니다. 가장자리 0.2 m에 3 s 붙는 경로(192)가 차량 1 m 안에
   3 s 머무는 경로(90)보다 비쌉니다. 필수 여유 `edge_hard`는 0 m(모서리가 도로 안)입니다: 0.1 m로 두면 곡선(G4)에서
   침범 대향차를 피해 가장자리 쪽으로 비키는 경로가 사라져 멈춘 채 받혔습니다(12-02).
4. **충돌 검사** (`collision.py`): 물체를 등속으로 예측해 같은 시각끼리 박스 대 박스로 검사합니다.
   경로 근처(|d| ≤ 8 m)에서 도로 방향(±45°, 양방향)으로 움직이는 차량은 기준선 Frenet 좌표에서 등속(s 방향 속도와
   옆 방향 속도 유지)으로 예측해 커브를 따라가고, 가로지르는 차·보행자는 직선 등속입니다(`road_prediction`).
   같은 방향으로 움직이는 앞차는 피하지 않고 따라가고(종방향에서만 사용), 3 s 넘게 멈춘 같은 방향 차량은
   장애물로 바꿔 피합니다. ego와 나란한 같은 방향 차(도로 방향으로 겹치거나 1 m 이내, 옆 합류 등)는 충돌 검사에
   넣습니다. 그보다 뒤의 같은 방향 차 중 ego와 같은 통로(지금 ego와 옆으로 겹침)에 있는 차는 뒤따르는 차로 보고
   경로 선택에 쓰지 않습니다. 그 밖의 뒤차(ego가 들어갈 차선의 차, 정류장·갓길에서 나갈 때 그 차선의 차)는
   `rear_headway_s`(1 s) × 속도 + `rear_gap`(2 m)만큼 앞당긴 위치로 모든 후보의 충돌 검사에 넣습니다(2026-12-02,
   `rear_merge`): 합류는 그만큼 간격이 있을 때만 하고, 없으면 지금 자리에서 기다립니다. 고른 경로를 순항하면
   `rear_ttc`(3 s) 안에 받힐 때(또는 서도 받힐 때)는 이전처럼 escape(가속)로 피합니다(2026-12-01).
5. **선택**: 충돌 없는 후보 중 비용(중심 선호, 직전 선택 유지, 완만한 전이, 근접 여유, 가장자리) 최소.
   측면 여유 0.4 m로 빈 후보가 없으면 `margin_lat_tight`(0.2 m)로 다시 보고, 있으면 `v_squeeze`(3 m/s) 이하로 지나갑니다(state `squeeze`).
6. **종방향**: 목표 속도 = min(v_nom, 코너 상한 √(a_lat/|κ|), 정지 envelope, 앞차 envelope).
   위로는 `a_up`, 아래로는 −8 m/s²까지 내고, 출발 직후 가속은 `jerk_up`으로 천천히 올립니다.
   - **위기 가속(escape)**: 모든 후보가 순항 시간표로 충돌하고, 고른 경로에서 `a_stop_check`(3 m/s²)로 서도
     물체가 와서 부딪히면(위협이 ego 쪽으로 옴) 모든 후보를 "30 km/h(`v_escape`)까지 `a_escape`(2.5 m/s²)로
     가속" 시간표로 다시 검사합니다(따라가던 앞차도 포함). 충돌 없는 후보가 있으면 그중 비용 최소를 골라
     `a_escape`로 가속합니다(올림 `jerk_escape` 5 m/s³, 앞차 envelope 미적용). 없으면 그대로 제동합니다.
     정지로 피할 수 있는 상황(앞을 가로지르는 차가 멀리 있음)에서는 쓰지 않습니다.
   - 막힘일 때는 비용 순으로 "실제로 설 자리(첫 충돌 standoff 앞, 그보다 가까우면 `a_stop_check`)에 서도 안 맞는"
     경로를 고릅니다(반대 차선에서 자기 차선으로 돌아가 버스 뒤에 서기 등).
   - **evade (horizon 축소)**: 가속 시간표에도 빈 경로가 없으면 순항·가속 두 시간표 중 첫 충돌이 가장 늦은 경로를
     고르고, 그 시각이 서는 경우보다 `evade_margin`(0.5 s) 이상 늦으면 그 경로로 갑니다(다음 주기에 다시 계획).
     아니면 `blocked_stop_hit`로 제동합니다. "서도 맞는가"와 evade의 충돌 시각은 움직이는 물체만 보고(멈춘 차는
     멈춘 ego를 칠 수 없음), evade 경로 위의 정지 장애물 앞에서는 정지 envelope으로 섭니다.
7. **보행자** (class 8, 2026-12-01): 따라가지 않고 직선 등속으로만 예측합니다. 보행자가 얽힌 위협에는 escape·evade를
   쓰지 않고 제동합니다. 도로(주행 가능 영역, 횡단보도 포함) 위 보행자가 앞 범퍼보다 앞, 경로 `ped_range`(30 m) 안에
   있고, ego 통로(차폭/2 + `ped_corridor` 0.5 m)에 들어오는 시각이 ego 뒤 범퍼가 그 보행자 선을 빠져나가는 시각 +
   `ped_clear_margin_s`(0.5 s)보다 이르면 `v_ped`(10 km/h) 이하로 감속하고, 앞 범퍼가 보행자 `ped_standoff`(7 m) 앞에
   서도록 정지 envelope을 겁니다. 멀어지는 중이 아니면 보행자가 최소 `ped_start_speed`(1.25 m/s)로 다가온다고 봅니다(서 있다가 출발, 걷다가 뛰기).
   급제동 `ped_commit_decel`(6 m/s²)로도 그 선 앞에 설 수 없으면 규칙을 쓰지 않고 지나갑니다(보행자가 이미 통로 안이면
   예외). 3 m/s²로 두었더니 차선 끝에서 망설이던 보행자가 4.7 m 앞에서 뛰어들어 부딪혔습니다(12-03). 보도 위 보행자와 위 조건 밖의 보행자는 일반 충돌 검사만 받습니다.
   횡단보도 위치는 쓰지 않습니다(2026-12-02: 횡단 중 감속·정지 → 서 있는 차 옆을 다음 보행자가 침).
8. **추종**: 선택한 경로에 pure pursuit(`snu_taxi_actuation.tracking.track`) → κ.

목표점이 경로 위 앞에 있으면 그 앞에 서고(`stop_request`), 도착 후에는 정지를 유지합니다.

## 파라미터 (ROS)

| 이름 | 기본값 | 내용 |
|---|---|---|
| `v_nom` | 5.56 m/s | 순항 속도 (launch가 `vehicle_v_nom` 또는 `v_nom:=`으로 넣음) |
| `a_up`, `a_brake` | 1.5, 2.0 m/s² | 가속 상한, 계획 감속도 |
| `standoff` | 6.0 m | 첫 충돌 지점 앞 정지 여유 |
| `escape`, `v_escape`, `a_escape`, `jerk_escape`, `a_stop_check` | true, 8.33 m/s, 2.5 m/s², 5 m/s³, 3 m/s² | 위기 가속 (위 6) |
| `evade_margin` | 0.5 s | horizon 축소 경로를 고르는 최소 이득 (위 6) |
| `road_prediction` | true | 도로 따라가는 예측 (위 4) |
| `ped_range`, `v_ped`, `ped_standoff` | 30 m, 2.78 m/s, 7 m | 도로 위 보행자 감속·정지 (위 7) |
| `ped_corridor`, `ped_clear_margin_s`, `ped_commit_decel`, `ped_start_speed` | 0.5 m, 0.5 s, 6 m/s², 1.25 m/s | 보행자 규칙을 쓸지 (위 7, Params만) |
| `edge_soft`, `w_edge`, `edge_hard` | 0.6 m, 400, 0 m | 도로 끝 비용·최소 여유 (위 3, Params만) |
| `rear_merge`, `rear_headway_s`, `rear_gap` | true, 1 s, 2 m | 뒤에서 오는 차에 대한 합류 간격 (위 4, Params만) |
| `object_range`, `object_range_front_scale`, `object_range_max` | 50 m, 2, 64 m | 쓰는 물체 범위 (PlanT 타원 ∩ ego 중심 원) |
| `decision_hz` | 5 | 결정 주기 |
| `map_dir` | (launch가 넣음) | offline map 폴더. 비우면 주행 가능 영역 검사 없음 |
| `drivable_lane_types` | Driving, Shoulder, Parking | 주행 가능으로 볼 차선 종류 |
| `goal_x`, `goal_y` | NaN | 시작 목표 (map frame). 이후 goal_request로 바뀜 |
| `*_topic` | 위 그림 | 입출력 토픽 |

나머지 값(곡률 한계, 차체 크기·여유, 후보 집합, 비용 가중치 등)은 `planner.py`의 `Params`에 있습니다.

## 실행·테스트

```bash
ros2 launch snu_taxi_bringup snu_taxi_ad_carla.launch.py               # planner:=sampling 이 기본
ros2 launch snu_taxi_bringup snu_taxi_ad_carla.launch.py goal_x:=106.15 goal_y:=137.81

source <workspace>/install/setup.bash   # snu_taxi_actuation(pure pursuit)을 import
python3 -m pytest -q test               # ROS 노드 없이 도는 순수 로직 테스트 47개
```

계획 한 번에 약 9 ms(후보 63개, 물체 수 개, 데스크톱 CPU)입니다. 시나리오 평가는
[`snu_taxi_eval`](https://github.com/SNU-Tak/snu_taxi_eval)(세트 v2, arm `A0v2`)로 합니다.

## 변경 이력

| 단계 | 커밋 | 내용 | 계기 |
|---|---|---|---|
| 1. 경량 재작성 | `1d45fe5` (11-24) | 연구실 내부 planner를 대신하는 단순한 Python 샘플링 planner를 코드 복사 없이 새로 작성(이론: Werling et al. 2010 Frenet lattice, Apollo lattice planner). Frenet lattice 51개(횡오프셋 17 × 전이 길이 3), 시간 정렬 박스 충돌 검사, 비용 선택, pure pursuit, 공유 구동 층 | 공개용 baseline. design doc 1차 직선 구간(G2·G6 base·D1·D2·D3) 6/6 |
| 2. 평가 세트 v1 | `1be794e`, `d445d8c` (12-01) | escape·evade, 도로 방향 차량 Frenet 예측, 막힘 시 받히지 않는 정지 위치, 0.2 m 좁은 틈 재검사(후보에 ±0.25·±0.75 m를 더해 63개), 보행자 10 km/h·7 m 정지, 옆 합류 차 충돌 검사, 뒤차 3 s escape, 물체 범위를 PlanT v9과 같게 | 교차로·보행자·버스·직선 시나리오 211개 |
| 3. 평가 세트 v2 | PR #1 `a8a173f` (12-03), PR #2 `d09c0b4` (12-04) | 보행자 규칙을 통로 진입 시점·정지 가능 여부로 판단(그대로 지나감은 6 m/s²로도 설 수 없을 때만), 도로 끝 연속 비용, 뒤에서 오는 차에 대한 합류 간격 | 12-01 전체 평가 영상: 횡단보도 위 정지, 연석에 붙기, 정류장 출발 시 버스 앞 합류. 세트 v2 공식 200/202 |

## 알려진 한계

- **막힘 상태의 정지 위치**: 모든 후보가 막히면 고른 경로의 첫 충돌 지점 앞(`standoff`)에 섭니다. 감속 중 옆으로
  치우친 경로가 골리면 충돌 지점이 멀게 잡혀 교차로 안에서 멈출 수 있고, 반응하지 않는 교차 차량이 그 자리를
  지나가면 받힙니다(평가 J74_J1 dt 0).
- **도로 바로 옆 보도에서 뛰어드는 보행자**: 보도 위 보행자는 보행자 규칙 대상이 아니라서, 차선 끝에서 망설이다
  뛰어드는 경우는 충돌 검사로만 대응합니다(평가 P06 hesitate ttc 0.5).
- 같은 방향으로 천천히 계속 가는 앞차는 추월하지 않고 따라갑니다(5 km/h 선행차는 평가 세트에서 제외).
