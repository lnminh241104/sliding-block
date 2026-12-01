import math
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
from matplotlib.patches import Rectangle


def calculate(m, v0, mu, g, length):
    # Validate the physical parameters before calculating.
    if not all(math.isfinite(x) for x in (m, v0, mu, g, length)):
        raise ValueError('Inputs must be finite.')
    if m <= 0 or g <= 0 or min(v0, mu, length) < 0:
        raise ValueError('Invalid physical inputs.')
    # Kinetic friction acts only while the block is moving.
    force = mu * m * g if v0 > 0 else 0.0
    ke0 = 0.5 * m * v0**2
    # Handle rest first to avoid division by zero.
    if v0 == 0:
        t_stop = d_stop = d_energy = 0.0
    elif mu == 0:
        t_stop = d_stop = d_energy = math.inf
    else:
        t_stop = v0 / (mu * g)
        d_stop = v0**2 / (2 * mu * g)
        d_energy = ke0 / force
    return dict(force=force, acceleration=-force/m,
                t_stop=t_stop, d_stop=d_stop, d_energy=d_energy,
                ke0=ke0, passed=d_stop <= length,
                v_max=math.sqrt(2 * mu * g * length))


def motion(t, m, v0, mu, g, result):
    # Freeze the motion at the stopping time; never allow reverse motion.
    moving_time = np.minimum(t, result['t_stop'])
    v = np.maximum(v0 - mu * g * moving_time, 0)
    v = np.where(t >= result['t_stop'], 0.0, v)
    x = v0 * moving_time - 0.5 * mu * g * moving_time**2
    # Friction converts kinetic energy into internal energy.
    ke = 0.5 * m * v**2
    loss = result['force'] * x
    residual = result['ke0'] - ke - loss
    return x, v, ke, loss, residual


def simulate(m, v0, mu, g, length, end_time, dt, result=None):
    # Reuse the calculated stopping time if it is already available.
    if result is None:
        result = calculate(m, v0, mu, g, length)
    if not all(math.isfinite(x) and x > 0 for x in (end_time, dt)):
        raise ValueError('Time and interval must be positive.')
    if end_time / dt > 1000000:
        raise ValueError('Too many time samples.')
    # Sample at the requested interval and include the final time.
    t = np.append(np.arange(0, end_time, dt), end_time)
    if 0 < result['t_stop'] < end_time:
        t = np.unique(np.append(t, result['t_stop']))
    x, v, ke, loss, residual = motion(t, m, v0, mu, g, result)
    return t, x, v, ke, loss, residual


def run_tests():
    # Compare calculated results with known reference values.
    cases = [
        ('Default', .5, 4, .2, 2.0408163265, 4.0816326531, 4),
        ('Double speed', .5, 8, .2, 4.0816326531, 16.3265306122, 16),
        ('Double mass', 1, 4, .2, 2.0408163265, 4.0816326531, 8),
        ('Zero speed', .5, 0, .2, 0, 0, 0),
        ('Zero friction', .5, 4, 0, math.inf, math.inf, 0),
        ('Zero speed and friction', .5, 0, 0, 0, 0, 0),
    ]
    for name, m, v0, mu, et, ed, ee in cases:
        r = calculate(m, v0, mu, 9.8, 5)
        t, x, v, ke, loss, residual = simulate(m, v0, mu, 9.8, 5, 6, .1)
        assert math.isclose(r['t_stop'], et, abs_tol=1e-8)
        assert math.isclose(r['d_stop'], ed, abs_tol=1e-8)
        assert math.isclose(r['d_energy'], ed, abs_tol=1e-8)
        assert math.isclose(loss[-1], ee, abs_tol=1e-8)
        assert np.all(v >= 0) and np.all(np.diff(x) >= -1e-10)
        assert np.max(np.abs(residual)) < 1e-8
        print(name, 'PASS')
    try:
        calculate(.5, 4, -.2, 9.8, 5)
    except ValueError:
        print('Negative friction PASS')
    else:
        raise AssertionError('Negative friction was accepted')


def read_inputs():
    # Press Enter to use the default value for each input.
    settings = dict(m=.5, v0=4., mu=.2, g=9.8, length=5., dt=.1)
    for key, default in settings.items():
        value = input(f'{key} [{default}]: ').strip()
        if value:
            settings[key] = float(value)
    return settings


def show_results(r, loss, residual):
    print('\n--- RESULTS ---')
    print(f"Friction force: {r['force']:.3f} N")
    print(f"Initial acceleration: {r['acceleration']:.3f} m/s^2")
    print(f"Stopping time: {r['t_stop']:.3f} s")
    print(f"Stopping distance (force): {r['d_stop']:.3f} m")
    print(f"Stopping distance (energy): {r['d_energy']:.3f} m")
    print('Track check:', 'PASS' if r['passed'] else 'FAIL')
    print(f"Maximum safe speed: {r['v_max']:.3f} m/s")
    print(f'Initial kinetic energy: {r["ke0"]:.3f} J')
    print(f'Dissipated energy at end of simulation: {loss[-1]:.3f} J')
    print(f'Maximum energy residual: {np.max(np.abs(residual)):.3e} J')
    if math.isinf(r['t_stop']):
        print('No stop: zero friction.')


def compare_settings(m, v0, mu, g, length):
    # Compare different speeds and friction coefficients.
    print('\n--- COMPARISON ---')
    for speed in (v0, 2*v0):
        for friction in (mu, 2*mu):
            c = calculate(m, speed, friction, g, length)
            print(f"v0={speed:g}, mu={friction:g}: distance={c['d_stop']:.3f} m")


def save_results(settings, t, x, v, ke, loss, residual):
    # Save input settings and numerical results for the report.
    out = Path('outputs')
    out.mkdir(exist_ok=True)
    with open(out/'settings.json', 'w') as f:
        json.dump(settings, f, indent=4)
    with open(out/'results.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Time (s)', 'Position (m)', 'Velocity (m/s)',
                         'Kinetic energy (J)', 'Dissipated energy (J)', 'Residual (J)'])
        writer.writerows(zip(t, x, v, ke, loss, residual))


def draw_graph(t, curves, ylabel, filename):
    # Draw one graph and save it.
    plt.figure()
    for values, label in curves:
        plt.plot(t, values, label=label)
    plt.xlabel("Time (s)")
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("outputs/" + filename + ".png")


def main():
    settings = read_inputs()
    m, v0, mu, g, length, dt = settings.values()
    r = calculate(m, v0, mu, g, length)
    # Keep one second of rest in the graphs to show no reverse motion.
    end_time = observation_time(r) + (1 if math.isfinite(r['t_stop']) else 0)
    settings['end_time'] = end_time
    t, x, v, ke, loss, residual = simulate(m, v0, mu, g, length, end_time, dt, r)
    show_results(r, loss, residual)
    compare_settings(m, v0, mu, g, length)
    save_results(settings, t, x, v, ke, loss, residual)
    draw_graph(t, [(x, "Position")], "Position (m)", "position")
    draw_graph(t, [(v, "Speed")], "Speed (m/s)", "velocity")
    draw_graph(t, [(ke, "Kinetic"), (loss, "Dissipated"), (ke+loss, "Total")], "Energy (J)", "energy")
    animation = animate_motion(settings, r)
    plt.show()


def observation_time(result):
    # A frictionless moving block never stops; observe it for six seconds.
    return 6.0 if math.isinf(result['t_stop']) else result['t_stop']


def animate_motion(settings, result):
    # Use a separate, evenly spaced clock for smooth animation.
    duration = observation_time(result)
    frames = min(3000, max(2, math.ceil(duration * 30) + 1))
    clock = np.linspace(0, duration, frames)
    # Evaluate the same physical equations directly: no interpolation needed.
    x, v, ke, loss, _ = motion(
        clock, settings['m'], settings['v0'], settings['mu'],
        settings['g'], result
    )
    length = settings['length']
    extent = max(length, float(x[-1]), 0.1)
    width = extent * 0.06
    fig, ax = plt.subplots(figsize=(10, 4.5))
    fig.subplots_adjust(bottom=0.23)
    ax.set_xlim(-width, extent + width)
    ax.set_ylim(-0.15, 1.4)
    ax.set_yticks([])
    ax.set_xlabel('Position (m)')
    ax.set_title('Sliding Block - Motion Simulation')
    ax.plot([0, length], [0, 0], linewidth=5, color='gray')
    ax.axvline(length, color='red', linestyle='--', label='Track limit')
    ax.legend(loc='upper right')
    block = Rectangle((-width/2, 0), width, 0.22, color='steelblue')
    ax.add_patch(block)
    info = ax.text(0.02, 0.95, '', transform=ax.transAxes, va='top')
    verdict = 'PASS' if result['passed'] else 'FAIL'
    # Move the rectangle and refresh the values for each frame.
    def update(i):
        block.set_x(x[i] - width/2)
        block.set_color('tomato' if x[i] > length else 'steelblue')
        stopped = clock[i] >= result['t_stop']
        status = 'Stopped' if stopped else 'Sliding'
        if math.isinf(result['t_stop']):
            status = 'No stop (zero friction)'
        info.set_text(f'Time: {clock[i]:.2f} s | {status}\n'
                      f'Position: {x[i]:.3f} m | Speed: {v[i]:.3f} m/s\n'
                      f'Kinetic energy: {ke[i]:.3f} J | Dissipated: {loss[i]:.3f} J\n'
                      f'Track prediction: {verdict}')
        return block, info
    # A timer advances one frame at a time and stops at the last frame.
    frame = 0
    timer = fig.canvas.new_timer(interval=max(1, round(duration * 1000 / (frames - 1))))

    def next_frame():
        nonlocal frame
        frame += 1
        update(frame)
        fig.canvas.draw_idle()
        if frame == frames - 1:
            timer.stop()

    def replay(event=None):
        nonlocal frame
        timer.stop()
        frame = 0
        update(frame)
        fig.canvas.draw_idle()
        if duration > 0:
            timer.start()

    timer.add_callback(next_frame)
    button = Button(fig.add_axes([0.43, 0.04, 0.14, 0.08]), 'Replay')
    button.on_clicked(replay)
    fig.canvas.mpl_connect('close_event', lambda event: timer.stop())
    replay()
    return timer, button


if __name__ == '__main__':
    run_tests()
    try:
        main()
    except ValueError as error:
        print('Error:', error)
