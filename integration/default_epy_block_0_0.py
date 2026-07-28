import numpy as np
from gnuradio import gr
import matplotlib.pyplot as plt
import csv

class feature_extract(gr.sync_block):
    def __init__(self):
        gr.sync_block.__init__(self,
            name="feature_extract",
            in_sig=[np.complex64],
            out_sig=[np.float32] * 10)  # 10 outputs

        self.window_size = 5000
        self.sampling_rate = 1e9
        self.Ts = 1 / self.sampling_rate
        self.adjusted_c = 0.6e8  # velocity in sand
        self.buffer = np.array([], dtype=np.complex64)

        # Storage lists for plotting
        self.amplitudes = []
        self.depths = []
        self.entropies = []
        self.total_energies = []
        self.spectral_flatness = []
        self.normalized_amplitudes = []

        # Output data for ML
        self.ml_outputs = []

        # Open CSV file for writing
        self.csv_file = open("features_outputtttt.csv", "w", newline='')
        self.csv_writer = csv.writer(self.csv_file)
        self.csv_writer.writerow([
            "Amplitude", "Normalized Amplitude", "Depth (cm)", "Entropy",
            "Total Energy", "Spectral Flatness", "Permittivity", "Conductivity",
            "Autocorr Width", "Phase Variance"
        ])

    def estimate_moisture_level(self, amplitude):
        return min(amplitude / 0.01, 1)

    def estimate_permittivity_and_conductivity(self, moisture_level):
        epsilon_r = 2 + 12 * moisture_level
        sigma = 0.001 + 0.2 * moisture_level
        return epsilon_r, sigma

    def process_window(self, window):
        magnitude = np.abs(window)
        amplitude = np.max(magnitude)

        # Skip first 5 cm
        min_depth_cm = 5
        min_tof = (min_depth_cm / 100 * 2) / (self.adjusted_c / np.sqrt(2))
        min_index = int(min_tof / self.Ts)

        search_range = magnitude[min_index:]
        if len(search_range) == 0:
            return

        peak_index = min_index + np.argmax(search_range)
        tof = peak_index * self.Ts

        # Autocorr width
        autocorr = np.correlate(magnitude, magnitude, mode='full')
        autocorr = autocorr[autocorr.size // 2:]
        autocorr /= np.max(autocorr)
        idx_above_half = np.where(autocorr >= 0.7)[0]
        autocorr_width = idx_above_half[-1] * self.Ts * 1e9 if len(idx_above_half) > 0 else 0

        # Entropy
        hist, _ = np.histogram(magnitude, bins=50, density=True)
        hist = hist + 1e-12
        entropy = -np.sum(hist * np.log(hist))

        # Energy
        total_energy = np.sum(magnitude ** 2)

        # Spectral Flatness
        mag_spec = np.abs(np.fft.fft(window))
        geo_mean = np.exp(np.mean(np.log(mag_spec + 1e-12)))
        arith_mean = np.mean(mag_spec)
        flatness = geo_mean / arith_mean

        # Depth
        moisture_level = self.estimate_moisture_level(amplitude)
        epsilon_r, sigma = self.estimate_permittivity_and_conductivity(moisture_level)
        v = self.adjusted_c / np.sqrt(epsilon_r)
        depth_cm = (tof * v / 2) * 100
        depth_cm = 50 if depth_cm > 50 or depth_cm < 0 else depth_cm
        depth_value = depth_cm if amplitude > 0.003 else 50.0

        norm_amp = amplitude / depth_value if depth_value != 0 else 0
        phase_var = np.var(np.angle(window))

        # Store for plotting
        self.amplitudes.append(amplitude)
        self.depths.append(depth_value)
        self.entropies.append(entropy)
        self.total_energies.append(total_energy)
        self.spectral_flatness.append(flatness)
        self.normalized_amplitudes.append(norm_amp)

        # Save to CSV
        self.csv_writer.writerow([
            amplitude,
            norm_amp,
            depth_value,
            entropy,
            total_energy,
            flatness,
            epsilon_r,
            sigma,
            autocorr_width,
            phase_var
        ])

        # Store for ML output
        self.ml_outputs.append([
            amplitude,
            norm_amp,
            depth_value,
            entropy,
            total_energy,
            flatness,
            epsilon_r,
            sigma,
            autocorr_width,
            phase_var
        ])

    def work(self, input_items, output_items):
        in0 = input_items[0]
        noutput_items = len(in0)

        # initialize all outputs with zeros
        for k in range(10):
            output_items[k][:] = np.zeros(noutput_items, dtype=np.float32)

        self.buffer = np.concatenate((self.buffer, in0))

        output_index = 0
        while len(self.buffer) >= self.window_size and output_index < noutput_items:
            window = self.buffer[:self.window_size]
            self.process_window(window)
            self.buffer = self.buffer[self.window_size:]

            if len(self.ml_outputs) > 0:
                values = self.ml_outputs.pop(0)
                for i in range(10):
                    output_items[i][output_index] = values[i]

            output_index += 1

        return noutput_items

    def __del__(self):
        self.csv_file.close()

