"""在浏览器中操控原生 CPU MuJoCo 的 RDK Dino 或 WonderDuck 行走回放。"""

import argparse
import math
from queue import Empty, SimpleQueue
import time

from mjviser import ViserMujocoScene
import numpy as np
import viser

from infer_policy import (
    VELOCITY_DECIMATION as POLICY_SUBSTEPS,
    VELOCITY_PHYSICS_DT as PHYSICS_DT,
    load_velocity_replay as load_replay,
    reset_velocity_replay as reset_replay,
    step_velocity_physics,
)


def step_replay(model, data, controller, policy):
    """检测异常动作后停止网页回放，保留当前姿态供查看。"""
    action = policy.infer()
    if not np.isfinite(action).all():
        return False
    step_velocity_physics(model, data, controller, policy, action)
    return True


def add_controls(server, events):
    """只把网页操作放入队列，由物理循环在控制周期之间统一应用。"""
    with server.gui.add_folder('回放控制'):
        state = server.gui.add_text('状态', '已暂停', disabled=True)
        sim_time = server.gui.add_text('仿真时间', '0.00 s', disabled=True)
        motion = server.gui.add_text('当前指令', '原地站立', disabled=True)
        tilt = server.gui.add_text('躯干倾角', '0.0°', disabled=True)
        run = server.gui.add_button('启动回放')
        pause = server.gui.add_button('暂停回放')
        reset = server.gui.add_button('复位到 HOME')
    with server.gui.add_folder('行走指令'):
        speed = server.gui.add_slider('移动速度（m/s）', min=0.02, max=0.25, step=0.01, initial_value=0.08)
        turn = server.gui.add_slider('转向速度（rad/s）', min=0.1, max=1.0, step=0.1, initial_value=0.4)
        directions = [('站立', (0, 0, 0)), ('前进', (1, 0, 0)), ('后退', (-1, 0, 0)),
                      ('左移', (0, 1, 0)), ('右移', (0, -1, 0)),
                      ('左转', (0, 0, 1)), ('右转', (0, 0, -1))]
        for label, direction in directions:
            button = server.gui.add_button(label)
            button.on_click(lambda _, name=label, vector=direction: events.put(('move', (name, vector))))
    run.on_click(lambda _: events.put(('run', None)))
    pause.on_click(lambda _: events.put(('pause', None)))
    reset.on_click(lambda _: events.put(('reset', None)))
    return state, sim_time, motion, tilt, speed, turn


def replay_loop(model, data, controller, policy, server, scene, events, controls):
    """用 50 Hz 运行策略并定期推送场景，摔倒时暂停供网页复位。"""
    state, sim_time, motion, tilt_label, speed, turn = controls
    trunk = model.body('trunk_base').id
    running, fault = False, ''
    title, vector = '站立', (0, 0, 0)
    command = (0.0, 0.0, 0.0)
    period = PHYSICS_DT * POLICY_SUBSTEPS
    deadline = time.monotonic()
    frame = 0
    scene.update_from_mjdata(data)
    while True:
        dirty = False
        # 临时失去浏览器连接时停住，避免无人操作时继续执行方向指令。
        if running and not server.get_clients():
            running = False
            title, vector = '站立', (0, 0, 0)
            dirty = True
        while True:
            try:
                event, value = events.get_nowait()
            except Empty:
                break
            dirty = True
            if event == 'reset':
                reset_replay(model, data, controller, policy)
                command = (0.0, 0.0, 0.0)
                running, fault = False, ''
                title, vector = '站立', (0, 0, 0)
            elif event == 'move':
                title, vector = value
            elif event == 'run' and not fault:
                running = True
            elif event == 'pause':
                running = False
        if running:
            requested = (vector[0] * speed.value, vector[1] * speed.value, vector[2] * turn.value)
            if requested != command:
                policy.set_vel_cmd(*requested)
                command = requested
            if not step_replay(model, data, controller, policy):
                fault = '策略输出异常，请复位'
        angle = math.degrees(math.acos(float(np.clip(data.xmat[trunk, 8], -1, 1))))
        if running and (not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all()):
            fault = '仿真数值异常，请复位'
        elif running and (angle > 50 or data.xpos[trunk, 2] < 0.06):
            fault = '检测到摔倒，请复位'
        if running and fault:
            running = False
            dirty = True
        if dirty or (running and frame % 2 == 0):
            state.value = fault or ('回放中' if running else '已暂停')
            sim_time.value = f'{data.time:.2f} s'
            tilt_label.value = f'{angle:.1f}°'
            motion.value = '原地站立' if title == '站立' else title
            scene.update_from_mjdata(data)
        frame += 1
        deadline = max(deadline + period, time.monotonic())
        time.sleep(max(0.0, deadline - time.monotonic()))


def main():
    """本机回放绑定回环地址，浏览器直接连接运行中的原生 CPU 仿真。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--robot', choices=('rdk-dino', 'wonderduck'), default='rdk-dino')
    parser.add_argument('--port', type=int)
    args = parser.parse_args()
    label, default_port = ('WonderDuck', 8086) if args.robot == 'wonderduck' else ('RDK Dino', 8084)
    model, data, controller, policy = load_replay(args.robot)
    reset_replay(model, data, controller, policy)
    port = args.port if args.port is not None else default_port
    server = viser.ViserServer(host='127.0.0.1', port=port, label=f'{label} · CPU 策略回放')
    if port and server.get_port() != port:
        server.stop()
        raise RuntimeError(f'{label} 回放端口 {port} 已被占用')
    try:
        server.scene.set_up_direction('+z')
        server.initial_camera.position = (0.55, -0.56, 0.39)
        server.initial_camera.look_at = (0.0, 0.0, 0.12)
        events = SimpleQueue()
        controls = add_controls(server, events)
        scene = ViserMujocoScene(server, model, num_envs=1)
        print(f'回放就绪 http://127.0.0.1:{server.get_port()}/', flush=True)
        replay_loop(model, data, controller, policy, server, scene, events, controls)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


if __name__ == '__main__':
    main()
