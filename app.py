import math
import csv
import io
import json
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from matplotlib.patches import Rectangle
import imageio_ffmpeg
import tempfile
from pathlib import Path
from main_replay import calculate, motion, simulate


DEFAULTS = dict(m=.5, v0=4., mu=.2, g=9.8, length=5., dt=.1)


def reset_inputs():
    # Reset both the form and the applied settings.
    st.session_state.applied = DEFAULTS.copy()
    for key, value in DEFAULTS.items():
        st.session_state[key] = value


def read_inputs():
    if 'applied' not in st.session_state:
        reset_inputs()
    st.sidebar.header('Input parameters')
    with st.sidebar.form('parameters', enter_to_submit=False):
        st.number_input('Mass (kg)', .01, 1000., key='m')
        st.number_input('Initial speed (m/s)', 0., 100., key='v0')
        st.number_input('Friction coefficient', 0., 5., step=.01, key='mu')
        st.number_input('Gravity (m/s²)', .01, 30., key='g')
        st.number_input('Track length (m)', 0., 10000., key='length')
        st.number_input('Time interval (s)', .001, 10., format='%.3f', key='dt')
        a, b = st.columns(2)
        if a.form_submit_button('Apply'):
            st.session_state.applied = {key: st.session_state[key] for key in DEFAULTS}
        b.form_submit_button('Reset', on_click=reset_inputs)
    return st.session_state.applied.copy()


def show_results(r, residual):
    # Display the calculated stopping conditions.
    a, b, c = st.columns(3)
    a.metric('Stopping time', f"{r['t_stop']:.3f} s" if math.isfinite(r['t_stop']) else 'No stop')
    b.metric('Stopping distance', f"{r['d_stop']:.3f} m" if math.isfinite(r['d_stop']) else 'No stop')
    c.metric('Track check', 'PASS' if r['passed'] else 'FAIL')
    st.write(f"Initial friction: {r['force']:.3f} N | Initial acceleration: {r['acceleration']:.3f} m/s²")
    st.write(f"Energy-based distance: {r['d_energy']:.3f} m | Maximum safe speed: {r['v_max']:.3f} m/s")
    st.write(f"Initial kinetic energy: {r['ke0']:.3f} J | Maximum energy residual: {max(abs(residual)):.3e} J")


@st.cache_data(max_entries=8, show_spinner=False)
def make_video(s, r, duration):
    # Limit playback to 12 seconds for long simulations.
    playback = min(12., max(1., duration))
    fps = 24
    clock = np.linspace(0, duration, round(playback * fps) + 1)
    x, v, ke, loss, _ = motion(clock, s['m'], s['v0'], s['mu'], s['g'], r)
    length = s['length']
    span = max(length, x[-1], 1.)
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.set(xlim=(-.08*span, 1.08*span), ylim=(-.2, 1.2), xlabel='Position (m)', yticks=[])
    ax.axhline(0, color='gray')
    ax.axvline(length, color='red', linestyle='--', label='Track limit')
    ax.legend(loc='upper right')
    width = .05 * span
    block = Rectangle((-width/2, 0), width, .35, color='royalblue')
    ax.add_patch(block)
    info = ax.text(.02, .85, '', transform=ax.transAxes)

    def update(i):
        # Move the block and display the current physical values.
        block.set_x(x[i] - width/2)
        block.set_color('red' if x[i] > length else 'royalblue')
        info.set_text(f'Time: {clock[i]:.2f} s | Speed: {v[i]:.2f} m/s\nKE: {ke[i]:.2f} J | Dissipated: {loss[i]:.2f} J')

    animation = FuncAnimation(fig, update, frames=len(clock), repeat=False)
    matplotlib.rcParams['animation.ffmpeg_path'] = imageio_ffmpeg.get_ffmpeg_exe()
    try:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'motion.mp4'
            animation.save(str(path), writer=FFMpegWriter(fps=fps, codec='libx264', extra_args=['-pix_fmt', 'yuv420p']), dpi=90)
            return path.read_bytes()
    finally:
        plt.close(fig)


def animate_motion(s, r, duration):
    st.subheader('Motion simulation')
    with st.spinner('Preparing video...'):
        video = make_video(s, r, duration)
    st.video(video)
    st.download_button('Download simulation video', video, 'motion.mp4', 'video/mp4')
    if math.isinf(r['t_stop']):
        st.caption('No stop: 6-second observation only.')
    if duration > 12 or duration < 1:
        st.caption('Playback speed is adjusted; the displayed time is physical time.')


def show_graphs(t, x, v, ke, loss):
    # Draw the three required graphs without Plotly.
    for title, ylabel, curves in [('Position','Position (m)',[(x,'Position')]), ('Speed','Speed (m/s)',[(v,'Speed')]), ('Energy','Energy (J)',[(ke,'Kinetic'),(loss,'Dissipated'),(ke+loss,'Total')])]:
        fig, ax = plt.subplots(figsize=(7, 3))
        for values, name in curves:
            ax.plot(t, values, label=name)
        ax.set(title=title+' vs Time', xlabel='Time (s)', ylabel=ylabel)
        ax.legend()
        ax.grid(True)
        st.pyplot(fig)
        plt.close(fig)


def compare_settings(s):
    # Compare the original and doubled speed and friction.
    rows = []
    for speed in (s['v0'], 2*s['v0']):
        for mu in (s['mu'], 2*s['mu']):
            r = calculate(s['m'], speed, mu, s['g'], s['length'])
            rows.append({'Speed (m/s)':speed, 'Friction coefficient':mu, 'Distance (m)':f"{r['d_stop']:.3f}" if math.isfinite(r['d_stop']) else 'No stop', 'Track check':'PASS' if r['passed'] else 'FAIL'})
    st.subheader('Parameter comparison')
    st.table(rows)


def download_results(s, data):
    # Export settings and simulation data without writing server files.
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(['Time (s)', 'Position (m)', 'Speed (m/s)', 'Kinetic energy (J)', 'Dissipated energy (J)', 'Residual (J)'])
    writer.writerows(zip(*data))
    st.download_button('Download CSV', output.getvalue(), 'results.csv', 'text/csv')
    st.download_button('Download settings', json.dumps(s, indent=4), 'settings.json', 'application/json')


def main():
    st.set_page_config(page_title='Sliding Block Simulator', layout='wide')
    st.title('Sliding Block Stopping Distance and Energy Checker')
    s = read_inputs()
    r = calculate(s['m'], s['v0'], s['mu'], s['g'], s['length'])
    duration = r['t_stop'] if math.isfinite(r['t_stop']) else 6.0
    s['end_time'] = duration + 1 if math.isfinite(r['t_stop']) else duration
    if s['end_time']/s['dt'] > 20000:
        st.error('Too many samples. Increase the time interval.')
        return
    data = simulate(**s, result=r)
    t, x, v, ke, loss, residual = data
    show_results(r, residual)
    animate_motion(s, r, duration)
    show_graphs(t, x, v, ke, loss)
    compare_settings(s)
    download_results(s, data)


if __name__ == '__main__':
    main()
