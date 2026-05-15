"""
Real-time radar data collection, processing, and waterfall display.

Collects raw bytes from a serial port, parses pulses in real time,
computes range profiles via FFT, applies MTI clutter cancellation
and CFAR normalization, and displays a live updating waterfall
(RTI: Range-Time Intensity) plot.

Combines functionality from:
  - data_collection.py   (serial data collection)
  - ranging_processing.py (radar signal processing)
"""

import argparse
import threading
import time
import collections
import signal
import sys
import os
import pickle

import numpy as np
import scipy
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import serial


# ========================== Signal Processing =============================



def compute_range_profile(pulse_volts, n_samples, nfft, window):
    """
    Compute the range profile for a single pulse.

    Parameters
    ----------
    pulse_volts : numpy.ndarray
        Voltage samples for one pulse (length n_samples).
    n_samples : int
        Number of samples per pulse.
    nfft : int
        FFT size (n_samples * oversampling factor).
    window : numpy.ndarray
        Hann window of length n_samples.

    Returns
    -------
    range_profile : numpy.ndarray
        Complex range profile after FFT and fftshift.
    """
    windowed = pulse_volts * window
    return np.fft.fftshift(np.fft.fft(windowed, n=nfft))


def apply_mti(range_buffer, n_pulse_cancel):
    """
    Apply an N-pulse canceller to the most recent pulses in the buffer.

    Parameters
    ----------
    range_buffer : numpy.ndarray
        2-D array of shape (num_stored_pulses, range_bins).
    n_pulse_cancel : int
        Number of pulses used in the canceller.

    Returns
    -------
    cancelled : numpy.ndarray
        2-D array with MTI applied. Shape: (num_valid_rows, range_bins).
    """
    n_rows, n_cols = range_buffer.shape
    if n_rows < n_pulse_cancel:
        return np.zeros((0, n_cols), dtype=complex)

    n_valid = n_rows - n_pulse_cancel + 1
    cancelled = np.zeros((n_valid, n_cols), dtype=complex)

    mask_template = -np.ones(n_pulse_cancel)
    mask_template[0] = 1.0
    mask_template[1:] /= n_pulse_cancel - 1

    for i in range(n_valid):
        pulses = range_buffer[i : i + n_pulse_cancel, :]
        cancelled[i, :] = np.sum(
            pulses * mask_template[:, np.newaxis], axis=0
        )

    return cancelled


def apply_cfar(data_dB):
    """
    Apply median CFAR normalization over both time and range dimensions.

    Parameters
    ----------
    data_dB : numpy.ndarray
        2-D array in dB (time x range).

    Returns
    -------
    normalized : numpy.ndarray
        CFAR-normalized 2-D array.
    """
    if data_dB.size == 0:
        return data_dB

    # Subtract median over time (per range bin)
    med_time = np.median(data_dB, axis=0, keepdims=True)
    result = data_dB - med_time

    # Subtract median over range (per time step)
    med_range = np.median(result, axis=1, keepdims=True)
    result = result - med_range

    return result


# ========================= Byte / Pulse Parsing ===========================


class PulseParser:
    """
    Incrementally parses a stream of raw bytes into radar pulses.

    Bytes arrive in pairs (big-endian 16-bit unsigned). Samples above
    the flag threshold indicate pulse boundaries. Complete pulses of
    the expected length are emitted.
    """

    FLAG_THRESHOLD = 5000
    SCALE_FACTOR = 3.3 / (2 ** 12)

    def __init__(self, samples_per_pulse):
        self.samples_per_pulse = samples_per_pulse
        self._byte_buffer = bytearray()
        self._sample_buffer = []
        self._in_pulse = False

    def feed_bytes(self, raw_bytes):
        """
        Feed raw bytes and return a list of any complete pulses found.

        Parameters
        ----------
        raw_bytes : bytes or bytearray
            New bytes from the serial port.

        Returns
        -------
        pulses : list of numpy.ndarray
            Each element is a 1-D voltage array of length samples_per_pulse.
        """
        self._byte_buffer.extend(raw_bytes)
        pulses = []

        # Process byte pairs
        while len(self._byte_buffer) >= 2:
            b1 = self._byte_buffer[0]
            b2 = self._byte_buffer[1]
            sample = b1 * 256 + b2

            if sample >= 7000:
                # Invalid sample — skip one byte and resync
                self._byte_buffer.pop(0)
                continue

            # Consume both bytes
            del self._byte_buffer[:2]

            if sample > self.FLAG_THRESHOLD:
                # Pulse boundary flag
                if self._in_pulse and len(self._sample_buffer) == self.samples_per_pulse:
                    # Emit the completed pulse
                    pulse = np.array(self._sample_buffer, dtype=np.float64)
                    pulse = (pulse * self.SCALE_FACTOR) - 3.3 / 2
                    pulses.append(pulse)
                # Start a new pulse
                self._sample_buffer = []
                self._in_pulse = True
            elif self._in_pulse:
                if len(self._sample_buffer) < self.samples_per_pulse:
                    self._sample_buffer.append(sample)
                # If buffer is already full, wait for next flag

        return pulses


# ========================= Serial Reader Thread ===========================


class SerialReader(threading.Thread):
    """
    Background thread that reads from a serial port and feeds bytes
    into a PulseParser. Complete pulses are placed into a thread-safe
    deque for the main thread to consume.
    """

    def __init__(self, port, baudrate, buffer_size, pulse_parser, pulse_queue, max_queue=500):
        super().__init__(daemon=True)
        self.port = port
        self.baudrate = baudrate
        self.buffer_size = buffer_size
        self.pulse_parser = pulse_parser
        self.pulse_queue = pulse_queue
        self.max_queue = max_queue
        self.running = False
        self.serial_port = None
        self.total_pulses = 0

    def run(self):
        self.serial_port = serial.Serial(
            port=self.port,
            baudrate=self.baudrate,
            bytesize=serial.EIGHTBITS,
            stopbits=serial.STOPBITS_ONE,
            parity=serial.PARITY_NONE,
        )

        # Windows only?
        #self.serial_port.set_buffer_size(rx_size=self.buffer_size)

        self.running = True

        print(f"Serial port {self.port} opened at {self.baudrate} baud.")

        try:
            while self.running:
                waiting = self.serial_port.in_waiting
                if waiting > 0:
                    raw = self.serial_port.read(min(waiting, self.buffer_size))
                    new_pulses = self.pulse_parser.feed_bytes(raw)
                    for p in new_pulses:
                        self.total_pulses += 1
                        if len(self.pulse_queue) >= self.max_queue:
                            self.pulse_queue.popleft()
                        self.pulse_queue.append(p)
                else:
                    time.sleep(0.001)
        finally:
            if self.serial_port and self.serial_port.is_open:
                self.serial_port.close()
            print("Serial port closed.")

    def stop(self):
        self.running = False


# ========================= Real-Time Waterfall ============================


class RealtimeWaterfall:
    """
    Real-time waterfall (RTI) display with three panels:

    1. RTI without clutter rejection
    2. RTI with MTI clutter rejection
    3. RTI with MTI + CFAR normalization

    Updates continuously as new pulses arrive from the serial reader.
    """

    def __init__(
        self,
        pulse_queue,
        serial_reader,
        samples_per_pulse,
        sample_rate,
        pulse_width,
        f_start,
        f_stop,
        ovs_rng,
        n_pulse_cancel,
        max_range,
        display_pulses,
        update_interval_ms,
        save_file,
    ):
        self.pulse_queue = pulse_queue
        self.serial_reader = serial_reader
        self.samples_per_pulse = samples_per_pulse
        self.sample_rate = sample_rate
        self.pulse_width = pulse_width
        self.f_start = f_start
        self.f_stop = f_stop
        self.ovs_rng = ovs_rng
        self.n_pulse_cancel = n_pulse_cancel
        self.max_range = max_range
        self.display_pulses = display_pulses
        self.update_interval_ms = update_interval_ms
        self.save_file = save_file

        # Derived constants
        self.c = 299792458.0
        self.bw = f_stop - f_start
        self.nfft = samples_per_pulse * ovs_rng
        self.window = np.hanning(samples_per_pulse)
        # self.window = scipy.signal.windows.gaussian(samples_per_pulse, (samples_per_pulse-1)/6)

        # Compute range axis
        freq_axis = np.linspace(
            -sample_rate / 2, sample_rate / 2, self.nfft
        )
        range_axis = self.c * pulse_width * freq_axis / (2 * self.bw)

        # Trim to max range
        self.keep_mask = (range_axis >= 0) & (range_axis < max_range)
        self.range_axis = range_axis[self.keep_mask]
        self.n_range_bins = len(self.range_axis)

        # Rolling storage for range profiles (complex)
        self.range_profiles = np.zeros(
            (display_pulses, self.n_range_bins), dtype=complex
        )
        self.pulse_count = 0

        # Storage for all raw pulses (for saving)
        self.all_raw_pulses = []

        # Set up the figure
        self.fig1, self.ax1 = plt.subplots(1, 1, figsize=(18,6))
        self.fig2, self.ax2 = plt.subplots(1, 1, figsize=(18,6))
        self.fig3, self.ax3 = plt.subplots(1, 1, figsize=(18,6))

        # Blank images
        blank = np.zeros((display_pulses, self.n_range_bins))

        extent = [
            self.range_axis[0],
            self.range_axis[-1],
            display_pulses,
            0,
        ]

        self.im1 = self.ax1.imshow(
            blank, aspect="auto", extent=extent, cmap="inferno", vmin=-40, vmax=30
        )
        self.ax1.set_title("RTI (no clutter rejection)")
        self.ax1.set_xlabel("Range (m)")
        self.ax1.set_ylabel("Pulse #")
        self.fig1.colorbar(self.im1, ax=self.ax1, label="dB")

        self.im2 = self.ax2.imshow(
            blank, aspect="auto", extent=extent, cmap="inferno", vmin=-40, vmax=30
        )
        self.ax2.set_title("RTI + MTI")
        self.ax2.set_xlabel("Range (m)")
        self.ax2.set_ylabel("Pulse #")
        self.fig2.colorbar(self.im2, ax=self.ax2, label="dB")

        self.im3 = self.ax3.imshow(
            blank, aspect="auto", extent=extent, cmap="inferno", vmin=0, vmax=35
        )
        self.ax3.set_title("RTI + MTI + CFAR")
        self.ax3.set_xlabel("Range (m)")
        self.ax3.set_ylabel("Pulse #")
        self.fig3.colorbar(self.im3, ax=self.ax3, label="dB")

        # Status text
        self.status_text = self.fig1.text(
            0.01, 0.01, "", fontsize=9, family="monospace"
        )

        # Hook window close to trigger save
        self.fig1.canvas.mpl_connect("close_event", self._on_close)

    def _on_close(self, event):
        """Handle figure close: stop serial reader and save data."""
        print("\nWindow closed.")
        self.serial_reader.stop()
        # self._save_data() 

    def _save_data(self):
        """Save all collected raw pulses to file."""
        if not self.all_raw_pulses:
            print("No data to save.")
            return

        samples = np.concatenate(self.all_raw_pulses)

        # Detect output format from extension
        if not self.save_file == None:
            _, ext = os.path.splitext(self.save_file)
            ext = ext.lower()

            if ext == ".mat":
                from scipy.io import savemat
                savemat(self.save_file, {"samples": samples})
            elif ext == ".npy":
                np.save(self.save_file, samples)
            elif ext == ".csv":
                np.savetxt(self.save_file, samples, delimiter=",")
            elif ext == ".npz":
                np.savez(self.save_file, samples=samples)
            else:
                # Default to pickle
                if not ext:
                    self.save_file += ".pkl"
                with open(self.save_file, "wb") as f:
                    pickle.dump(samples, f)

            print(f"Saved {len(self.all_raw_pulses)} pulses to {self.save_file}")
        else:
            print("No save file specified. No data saved.")

    def update(self, frame):
        """Animation update callback. Drains the pulse queue and refreshes plots."""
        # Drain all available pulses from the queue
        new_count = 0
        while self.pulse_queue:
            pulse_volts = self.pulse_queue.popleft()
            self.all_raw_pulses.append(pulse_volts)

            # Compute range profile
            profile = compute_range_profile(
                pulse_volts, self.samples_per_pulse, self.nfft, self.window
            )
            profile = profile[self.keep_mask]

            # Shift the rolling buffer up and insert new profile at the bottom
            self.range_profiles = np.roll(self.range_profiles, -1, axis=0)
            self.range_profiles[-1, :] = profile
            self.pulse_count += 1
            new_count += 1

        if new_count == 0:
            return [self.im1, self.im2, self.im3, self.status_text]

        # --- Panel 1: Raw RTI ---
        rti_dB = 20 * np.log10(np.abs(self.range_profiles) + 1e-30)
        # Normalize to peak
        # peak = np.max(rti_dB)
        rti_display = rti_dB #- peak if peak > -200 else rti_dB
        self.im1.set_data(rti_display)

        # --- Panel 2: MTI ---
        mti = apply_mti(self.range_profiles, self.n_pulse_cancel)
        if mti.shape[0] > 0:
            mti_dB = 20 * np.log10(np.abs(mti) + 1e-30)
            # Pad to display_pulses rows
            pad_rows = self.display_pulses - mti_dB.shape[0]
            if pad_rows > 0:
                mti_display = np.vstack(
                    [np.full((pad_rows, self.n_range_bins), np.min(mti_dB)), mti_dB]
                )
            else:
                mti_display = mti_dB
            # peak_mti = np.max(mti_display)
            # mti_display = mti_display - peak_mti if peak_mti > -200 else mti_display
            self.im2.set_data(mti_display)

            # --- Panel 3: MTI + CFAR ---
            cfar = apply_cfar(mti_dB)
            if pad_rows > 0:
                cfar_display = np.vstack(
                    [np.zeros((pad_rows, self.n_range_bins)), cfar]
                )
            else:
                cfar_display = cfar
            self.im3.set_data(cfar_display)

        # Update status
        self.status_text.set_text(
            f"Pulses received: {self.pulse_count}  |  "
            f"Queue depth: {len(self.pulse_queue)}  |  "
            f"Total serial pulses: {self.serial_reader.total_pulses}"
        )

        return [self.im1, self.im2, self.im3, self.status_text]

    def run(self):
        """Start the matplotlib animation loop (blocking)."""
        self.anim1 = animation.FuncAnimation(
            self.fig1,
            self.update,
            interval=self.update_interval_ms,
            blit=False,
            cache_frame_data=False,
        )
        self.anim2 = animation.FuncAnimation(
            self.fig2,
            self.update,
            interval=self.update_interval_ms,
            blit=False,
            cache_frame_data=False,
        )
        self.anim3 = animation.FuncAnimation(
            self.fig3,
            self.update,
            interval=self.update_interval_ms,
            blit=False,
            cache_frame_data=False,
        )
        plt.show()


# ============================== Main ======================================


def main():
    parser = argparse.ArgumentParser(
        description="Real-time radar data collection and waterfall display. "
                    "Collects pulses from a serial port, processes range profiles, "
                    "applies MTI and CFAR, and displays a live RTI waterfall."
    )

    # Serial parameters
    serial_group = parser.add_argument_group("Serial port")
    serial_group.add_argument(
        "-p", "--port",
        type=str,
        required=True,
        help="Serial port name (e.g. COM3, /dev/ttyACM0).",
    )
    serial_group.add_argument(
        "-b", "--baudrate",
        type=int,
        default=921600,
        help="Serial baud rate. Default: 921600.",
    )
    serial_group.add_argument(
        "--serial-buffer",
        type=int,
        default=1600,
        help="Serial read buffer size in bytes. Default: 1600.",
    )

    # Radar parameters
    radar_group = parser.add_argument_group("Radar parameters")
    radar_group.add_argument(
        "--pulse-width",
        type=float,
        default=20e-3,
        help="Pulse width in seconds. Default: 20e-3.",
    )
    radar_group.add_argument(
        "--sample-rate",
        type=float,
        default=40000,
        help="Sample rate in Hz. Default: 40000.",
    )
    radar_group.add_argument(
        "--f-start",
        type=float,
        default=2400e6,
        help="LFM start frequency in Hz. Default: 2400e6.",
    )
    radar_group.add_argument(
        "--f-stop",
        type=float,
        default=2480e6,
        help="LFM stop frequency in Hz. Default: 2480e6.",
    )

    # Processing parameters
    proc_group = parser.add_argument_group("Processing")
    proc_group.add_argument(
        "--oversample",
        type=int,
        default=10,
        help="Range oversampling factor. Default: 10.",
    )
    proc_group.add_argument(
        "--n-pulse-cancel",
        type=int,
        default=2,
        help="Number of pulses for MTI canceller. Default: 2.",
    )
    proc_group.add_argument(
        "--max-range",
        type=float,
        default=75,
        help="Maximum display range in meters. Default: 75.",
    )

    # Display parameters
    disp_group = parser.add_argument_group("Display")
    disp_group.add_argument(
        "--display-pulses",
        type=int,
        default=200,
        help="Number of pulses shown in the waterfall. Default: 100.",
    )
    disp_group.add_argument(
        "--update-interval",
        type=int,
        default=50,
        help="Plot update interval in milliseconds. Default: 50.",
    )

    # Output
    out_group = parser.add_argument_group("Output")
    out_group.add_argument(
        "-f", "--file",
        type=str,
        default=None,
        help="Output filename for saving data on exit. Extension determines "
             "format (.pkl, .mat, .npy, .npz, .csv). Default: No file will be saved.",
    )

    args = parser.parse_args()

    # Derived
    samples_per_pulse = int(round(args.pulse_width * args.sample_rate)) - 1
    bw = args.f_stop - args.f_start

    print("=" * 60)
    print("  Real-Time Radar Waterfall Display")
    print("=" * 60)
    print(f"  Port:            {args.port}")
    print(f"  Baud rate:       {args.baudrate}")
    print(f"  Bandwidth:       {bw * 1e-6:g} MHz")
    print(f"  Pulse width:     {args.pulse_width * 1e3:g} ms")
    print(f"  Sample rate:     {args.sample_rate:g} Hz")
    print(f"  Samples/pulse:   {samples_per_pulse}")
    print(f"  Range oversample:{args.oversample}x")
    print(f"  Max range:       {args.max_range} m")
    print(f"  MTI pulses:      {args.n_pulse_cancel}")
    print(f"  Display depth:   {args.display_pulses} pulses")
    print(f"  Save file:       {args.file}")
    print("=" * 60)
    print("Close the plot window to stop and save.\n")

    # Set up pulse parser and queue
    parser_obj = PulseParser(samples_per_pulse)
    pulse_queue = collections.deque()

    # Start serial reader thread
    reader = SerialReader(
        port=args.port,
        baudrate=args.baudrate,
        buffer_size=args.serial_buffer,
        pulse_parser=parser_obj,
        pulse_queue=pulse_queue,
    )
    reader.start()

    # Create and run the waterfall display
    waterfall = RealtimeWaterfall(
        pulse_queue=pulse_queue,
        serial_reader=reader,
        samples_per_pulse=samples_per_pulse,
        sample_rate=args.sample_rate,
        pulse_width=args.pulse_width,
        f_start=args.f_start,
        f_stop=args.f_stop,
        ovs_rng=args.oversample,
        n_pulse_cancel=args.n_pulse_cancel,
        max_range=args.max_range,
        display_pulses=args.display_pulses,
        update_interval_ms=args.update_interval,
        save_file=args.file,
    )

    try:
        waterfall.run()
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        reader.stop()
        reader.join(timeout=2)
        waterfall._save_data()
        print("Exited cleanly.")


if __name__ == "__main__":
    main()
