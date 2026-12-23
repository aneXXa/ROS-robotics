# AutoRace 2026 · Симулятор трассы и robocar

Репозиторий для подготовки команд к финальному заезду AutoRace 2026 (ROS 2 Lyrical + Gazebo Jetty). В симуляторе собраны реальный дифференциальный `robocar` (`279 × 220,5 мм`, колёса `Ø85 мм`, колея `193,8 мм`) и физическая трасса `5,20 × 4,70 м` с двумя узкими высокими неровностями, зигзагом, стройкой, парковкой и шлагбаумом.

![Трасса AutoRace 2026](AutoRace2026.webp)

## Состав пакетов

- `robot_description` — Xacro/URDF дифференциального `robocar` (`urdf/robocar.urdf.xacro`, `config/robocar_params.yaml`) с моделью камеры, RPLIDAR C1 (на высоте `156 мм`), IMU и дифференциального привода.
- `robot_bringup` — мир Gazebo `autorace_2026.sdf`, меши трассы и неровностей `620 × 75 × 12,5 мм`, конфигурация `ros_gz_bridge`, launch `autorace_2026.launch.py` и профиль RViz2.
- `referee_console` — адаптер `/cmd_vel` (`TwistStamped` → `Twist` с watchdog `0,35 с`) и пульт трассы `sim_track_control` (светофор, шлагбаум, случайная расстановка блоков и парковки).
- `lane_follower` — миссия AutoRace 2026: launch `lane_follower.launch.py` для симуляции, `lane_follower_real.launch.py` для робота и отдельная проверка `robot_check.launch.py`.
- `autorace_delta` — узел руления по камере и лидару. Launch `delta.launch.py` не командует колёсами. `delta_sim_check.launch.py` нужен только для проверки в Gazebo.

## Сборка и запуск (ROS 2 Lyrical + Gazebo Jetty)

```bash
mkdir -p ~/autorace_ws/src
cd ~/autorace_ws/src
git clone https://github.com/virusapex/my_robot.git
cd ~/autorace_ws
rosdep install --from-paths src --ignore-src -r -i -y
colcon build --symlink-install
source install/setup.bash
```

Запуск симулятора, моста топиков, адаптера команд и RViz2:

```bash
ros2 launch robot_bringup autorace_2026.launch.py
```

Чтобы отключить окно RViz2 или запустить Gazebo без GUI-окна (headless GPU rendering):

```bash
ros2 launch robot_bringup autorace_2026.launch.py rviz:=false
ros2 launch robot_bringup autorace_2026.launch.py rviz:=false gz_args:='-r -s --headless-rendering autorace_2026.sdf'
```

## Запуск в Docker (ROS 2 Lyrical + NVIDIA GPU)

С окнами Gazebo и RViz2 (из корня клонированного `my_robot` на Linux с X11 / XWayland и NVIDIA Container Toolkit):

```bash
AUTH_DIR=$(mktemp -d /tmp/autorace-xauth.XXXXXX)
touch "$AUTH_DIR/Xauthority" && chmod 600 "$AUTH_DIR/Xauthority"
xauth nlist "$DISPLAY" | sed 's/^..../ffff/' | xauth -f "$AUTH_DIR/Xauthority" nmerge -
docker run -it --rm --init --name autorace-sim --gpus all --shm-size 1g \
  -e NVIDIA_DRIVER_CAPABILITIES=all \
  -e ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST -e GZ_IP=127.0.0.1 \
  -e DISPLAY -e XAUTHORITY=/tmp/ros.xauth \
  -e QT_ENABLE_HIGHDPI_SCALING=0 \
  -v /tmp/.X11-unix:/tmp/.X11-unix:ro \
  -v "$AUTH_DIR/Xauthority:/tmp/ros.xauth:ro" \
  -v "$PWD:/ws/src/my_robot:ro" -w /ws \
  ros-course:lyrical-nvidia bash -lc '
    . /opt/ros/lyrical/setup.sh && \
    colcon build --symlink-install && \
    . install/setup.bash && \
    ros2 launch robot_bringup autorace_2026.launch.py
  '
rm -rf "$AUTH_DIR"
```

Headless-запуск без дисплея и окон (например, для автоматических прогонов или записи топиков):

```bash
docker run -it --rm --init --name autorace-sim --gpus all --network none --shm-size 1g \
  -e NVIDIA_DRIVER_CAPABILITIES=all \
  -e ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST -e GZ_IP=127.0.0.1 \
  -v "$PWD:/ws/src/my_robot:ro" -w /ws \
  ros-course:lyrical-nvidia bash -lc '
    . /opt/ros/lyrical/setup.sh && \
    colcon build --symlink-install && \
    . install/setup.bash && \
    ros2 launch robot_bringup autorace_2026.launch.py \
      rviz:=false gz_args:="-r -s --headless-rendering autorace_2026.sdf"
  '
```

Подключиться к запущенному контейнеру из второго терминала (для запуска вашей ноды или `sim_track_control`):

```bash
docker exec -it autorace-sim bash -lc '. /opt/ros/lyrical/setup.sh && . /ws/install/setup.bash && exec bash'
```

## Публичные топики ROS 2

| Топик | Тип | Назначение |
|---|---|---|
| `/cmd_vel` | `geometry_msgs/msg/TwistStamped` | Вход команд управления (`|v| ≤ 0,40 м/с`, `|ω| ≤ 1,25 рад/с`) |
| `/camera/image_raw` | `sensor_msgs/msg/Image` | Изображение бортовой камеры `640×480 @ 15 Гц` (`Z = 103 мм`) |
| `/camera/camera_info` | `sensor_msgs/msg/CameraInfo` | Параметры камеры (`HFOV = 115°`) |
| `/scan` | `sensor_msgs/msg/LaserScan` | Круговой скан лидара RPLIDAR C1 (`10 Гц`, `Z = 156 мм`) |
| `/odom` | `nav_msgs/msg/Odometry` | Одометрия дифференциального привода (`30 Гц`) |
| `/imu` | `sensor_msgs/msg/Imu` | Данные IMU (`50 Гц`) |
| `/clock` | `rosgraph_msgs/msg/Clock` | Время симуляции (`use_sim_time:=true`) |

Проверка движения одной командой из соседнего терминала:

```bash
ros2 topic pub -r 10 /cmd_vel geometry_msgs/msg/TwistStamped \
  '{header: {frame_id: "base_link"}, twist: {linear: {x: 0.2}, angular: {z: 0.0}}}'
```

## Миссия: симуляция и реальный робот

Нода `lane_follower` едет по известной осевой линии и поправляет курс по камере. Остановка в зоне торможения принимается по коричневой разметке в кадре. Свободное парковочное место выбирается по зелёному маркеру, который камера видит после поворота к боксам.

Симуляция, после `source` ROS 2 и рабочего пространства:

```bash
ros2 launch robot_bringup autorace_2026.launch.py
ros2 launch lane_follower lane_follower.launch.py
ros2 run referee_console sim_track_control light cycle
# После TRIAL barrier STOP:
ros2 run referee_console sim_track_control gate open
```

`lane_follower.launch.py` читает `config/sim.yaml` и ставит `use_sim_time:=true`.

Реальный робот на ROS 2 Lyrical. Этот репозиторий не поднимает драйверы робота. До запуска миссии должны быть топики `/camera/image_raw`, `/scan`, `/ap/imu/experimental/data`, `/odom`, и робот должен принимать `geometry_msgs/msg/TwistStamped` на `/cmd_vel`. `lane_follower_real.launch.py` переводит курс из `base_link_ned` в `/imu`. Поставьте робота на линию старта носом вдоль трассы и обнулите одометрию в этой позе: миссия считает старт началом координат, курс 0.

```bash
source /opt/ros/lyrical/setup.bash
source install/setup.bash
ros2 launch lane_follower lane_follower_real.launch.py
```

По умолчанию миссия ждёт светофор и проходит все испытания до финиша. Чтобы начать с более позднего испытания, поставьте робота в начало этого испытания, носом по ходу трассы, и обнулите одометрию в этой позе:

```bash
ros2 launch lane_follower lane_follower_real.launch.py start_trial:=barrier
```

Допустимые имена: `traffic_light`, `accel_brake`, `bumps_zigzag`, `construction`, `parking`, `barrier`, `finish`. Пропущенные испытания нода не едет и назад не возвращается. Парковка по-прежнему включает свой заезд в бокс и выезд задним ходом, если старт не позже `parking`.

Пока миссия уже едет, испытание можно пропустить из второго терминала. Пустая строка или `current` пропускает текущее испытание. Имя пропускает названное испытание. Нода помечает его выполненным, остаётся на дороге и едет к следующему. Назад, чтобы повторить пропущенное, она не едет. Пропуск `parking` не начинает осмотр бокса, заезд и выезд задним ходом. Неизвестное имя игнорируется, в логе будет `SKIP ignored: unknown trial`.

```bash
source /opt/ros/lyrical/setup.bash
source install/setup.bash
# Тот же ROS_DOMAIN_ID, что у запуска миссии. Сам launch домен не задаёт.
# На роботе база уже работала с ROS_DOMAIN_ID=23.
export ROS_DOMAIN_ID=23
ros2 topic pub --once --wait-matching-subscriptions 1 /skip_trial std_msgs/msg/String "{data: current}"
ros2 topic pub --once --wait-matching-subscriptions 1 /skip_trial std_msgs/msg/String "{data: traffic_light}"
ros2 topic pub --once --wait-matching-subscriptions 1 /skip_trial std_msgs/msg/String "{data: parking}"
```

В симуляции та же команда `/skip_trial` работает, пока запущен `lane_follower.launch.py`. `ROS_DOMAIN_ID` нужен только если его уже выставили для симулятора.

Отдельная проверка робота не входит в миссию и не запускается через `start_trial`:

```bash
ros2 launch lane_follower robot_check.launch.py
```

На реальной трассе светофор и шлагбаум переключает судья, а не `sim_track_control`. Пороги камеры в коде сняты с симулятора; на реальной камере их может понадобиться поправить после первого кадра.

## Управление трассой в симуляторе

Утилита `sim_track_control` позволяет репетировать случайную жеребьёвку, светофор и шлагбаум:

```bash
# Светофор: переключить цвет или прогнать случайный цикл красный -> жёлтый -> зелёный
ros2 run referee_console sim_track_control light green
ros2 run referee_console sim_track_control light cycle

# Шлагбаум: опустить или поднять стрелу
ros2 run referee_console sim_track_control gate open
ros2 run referee_console sim_track_control gate close

# Расстановка стройки и занятой парковки (или случайная жеребьёвка)
ros2 run referee_console sim_track_control layout --first right --occupied left
ros2 run referee_console sim_track_control layout --random
```
