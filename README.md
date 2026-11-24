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

물체는 거리 제한 없이 들어오고, planner가 ego 중심 `object_range`(기본 60 m) 안만 씁니다.

## 한 주기 (5 Hz)

1. **기준선** (`geometry.py`): 경로 중심선을 uniform cubic B-spline으로 평활하고 호 길이 s로 다시 샘플합니다.
   ego를 투영해 (s, d)를 얻고, 기준선에서 `off_route_m`(8 m) 넘게 벗어나면 `stop_request`를 냅니다.
2. **후보** (`lattice.py`): 목표 횡오프셋 −4.0…+4.0 m(0.5 m 간격, 17개) × 전이 길이 3개 = 51개.
   각 후보는 현재 (d, d′, d″)에서 목표 오프셋까지 quintic 다항식이고, 길이는 max(8 s × v_nom, 40 m)입니다.
3. **실현성**: 곡률 |κ| ≤ 0.9 × 0.46 1/m, 차체 footprint 네 모서리가 주행 가능 영역(`drivable.py`) 안.
4. **충돌 검사** (`collision.py`): 물체를 등속 직선으로 예측해 같은 시각끼리 박스 대 박스로 검사합니다.
   같은 방향으로 움직이는 앞차는 피하지 않고 따라가고(종방향에서만 사용), 3 s 넘게 멈춘 같은 방향 차량은
   장애물로 바꿔 피합니다. 뒤에서 오는 같은 방향 차는 무시합니다.
5. **선택**: 충돌 없는 후보 중 비용(중심 선호, 직전 선택 유지, 완만한 전이, 근접 여유) 최소.
6. **종방향**: 목표 속도 = min(v_nom, 코너 상한 √(a_lat/|κ|), 정지 envelope, 앞차 envelope).
   위로는 `a_up`, 아래로는 −8 m/s²까지 내고, 출발 직후 가속은 `jerk_up`으로 천천히 올립니다.
7. **추종**: 선택한 경로에 pure pursuit(`snu_taxi_actuation.tracking.track`) → κ.

목표점이 경로 위 앞에 있으면 그 앞에 서고(`stop_request`), 도착 후에는 정지를 유지합니다.

## 파라미터 (ROS)

| 이름 | 기본값 | 내용 |
|---|---|---|
| `v_nom` | 5.56 m/s | 순항 속도 (launch가 `vehicle_v_nom` 또는 `v_nom:=`으로 넣음) |
| `a_up`, `a_brake` | 1.5, 2.0 m/s² | 가속 상한, 계획 감속도 |
| `standoff` | 6.0 m | 첫 충돌 지점 앞 정지 여유 |
| `object_range` | 60 m | 쓰는 물체 범위 (ego 중심 거리) |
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

python3 -m pytest -q test       # ROS 없이 도는 순수 로직 테스트
```
