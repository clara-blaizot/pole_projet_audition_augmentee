import numpy as np
import soundfile
import sofar
from dataclasses import dataclass
from typing import List


@dataclass
class HRTFAction:
    timestamp: float
    azimuth: float
    elevation: float
    radius: float = 1.0


class HRTFProcessor:
    def __init__(self, sofa_file_path: str, sample_rate: int = 44100):
        self.sample_rate = sample_rate
        self.sofa_data = None
        self.hrtf_left = None
        self.hrtf_right = None
        self.source_positions = None
        self.hrtf_sample_rate = None

        self.load_sofa_file(sofa_file_path)

    def load_sofa_file(self, file_path: str):
        """Load and prepare SOFA file data."""
        try:
            self.sofa_data = sofar.read_sofa(file_path)
            self.hrtf_sample_rate = int(self.sofa_data.Data_SamplingRate)

            # Extract HRTF data
            hrtf_data = self.sofa_data.Data_IR
            self.hrtf_left = hrtf_data[:, 0, :]
            self.hrtf_right = hrtf_data[:, 1, :]

            # Get source positions
            self.source_positions = self.sofa_data.SourcePosition
            self._prepare_positions()

        except Exception as e:
            raise RuntimeError(f"Failed to load SOFA file: {e}")

    def _prepare_positions(self):
        """Convert SOFA coordinates to radar coordinates."""
        azimuths = self.source_positions[:, 0]
        elevations = self.source_positions[:, 1]

        # Convert SOFA azimuth convention to radar convention
        radar_azimuths = (-azimuths) % 360
        self.radar_positions = np.column_stack([radar_azimuths, elevations])

    def find_closest_hrtf(self, azimuth: float, elevation: float) -> int:
        """Find the closest HRTF measurement to the given position."""
        azimuth = azimuth % 360
        positions = self.radar_positions.copy()

        # Calculate angular distances with wraparound
        az_distances = np.minimum(
            np.abs(positions[:, 0] - azimuth),
            360 - np.abs(positions[:, 0] - azimuth)
        )
        el_distances = np.abs(positions[:, 1] - elevation)

        # Weighted distance (azimuth more important than elevation)
        distances = np.sqrt(az_distances ** 2 + (el_distances * 0.5) ** 2)
        return np.argmin(distances)

    def interpolate_hrtf(self, azimuth: float, elevation: float) -> tuple:
        """Get HRTF for given position using nearest neighbor."""
        closest_idx = self.find_closest_hrtf(azimuth, elevation)
        return self.hrtf_left[closest_idx], self.hrtf_right[closest_idx]

    def generate_beep(self, duration: float = 0.1, frequency: float = 440.0) -> np.ndarray:
        """Generate a beep sound with fade envelope."""
        samples = int(duration * self.sample_rate)
        t = np.linspace(0, duration, samples, dtype=np.float32)
        beep = np.sin(2 * np.pi * frequency * t)

        # Apply fade envelope
        fade_samples = int(0.01 * self.sample_rate)
        if fade_samples > 0:
            beep[:fade_samples] *= np.linspace(0, 1, fade_samples)
            beep[-fade_samples:] *= np.linspace(1, 0, fade_samples)

        return beep.astype(np.float32)

    def apply_hrtf(self, signal: np.ndarray, hrtf_left: np.ndarray, hrtf_right: np.ndarray) -> np.ndarray:
        """Apply HRTF to create stereo output."""
        left_output = np.convolve(signal, hrtf_left, mode='full')
        right_output = np.convolve(signal, hrtf_right, mode='full')

        # Ensure same length
        max_len = max(len(left_output), len(right_output))
        left_output = np.pad(left_output, (0, max_len - len(left_output)))
        right_output = np.pad(right_output, (0, max_len - len(right_output)))

        return np.column_stack([left_output, right_output]).astype(np.float32)

    def calculate_distance_volume(self, radius: float, base_volume: float = 1.0) -> float:
        """Calculate volume based on distance from center."""
        if radius <= 1.0:
            return base_volume * (0.5 + 0.5 * (1.0 - radius))
        else:
            return base_volume * 0.5

    def process_action(self, action: HRTFAction, base_volume: float = 1.0) -> np.ndarray:
        """Process a single action into spatial audio."""
        beep = self.generate_beep()
        volume = self.calculate_distance_volume(action.radius, base_volume)
        beep *= volume

        hrtf_l, hrtf_r = self.interpolate_hrtf(action.azimuth, action.elevation)
        return self.apply_hrtf(beep, hrtf_l, hrtf_r)

    def process_recording(self, actions: List[HRTFAction], output_file: str, base_volume: float = 1.0):
        """Process a sequence of actions into a spatial audio file."""
        if not actions:
            return

        # Calculate total duration and initialize buffer
        total_duration = actions[-1].timestamp + 0.5
        total_samples = int(total_duration * self.sample_rate)
        output = np.zeros((total_samples, 2), dtype=np.float32)

        # Process each action
        for action in actions:
            spatial_audio = self.process_action(action, base_volume)
            start_sample = int(action.timestamp * self.sample_rate)
            end_sample = min(start_sample + len(spatial_audio), total_samples)

            if start_sample < total_samples:
                output[start_sample:end_sample] += spatial_audio[:end_sample - start_sample]

        # Normalize to prevent clipping
        max_level = np.max(np.abs(output))
        if max_level > 0.95:
            output *= 0.95 / max_level

        soundfile.write(output_file, output, self.sample_rate)