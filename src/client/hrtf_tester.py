import tkinter as tk
from tkinter import ttk, filedialog
import numpy as np
import math
import os
import tempfile
from typing import List, Tuple, Optional
import time
import sounddevice as sd
import soundfile as sf
from hrtf_processor import HRTFProcessor, HRTFAction


class HRTFTester:
    RADAR_SIZE = 600
    RIPPLE_STEPS = 20
    RIPPLE_DURATION = 1000  # ms
    BEEP_DURATION = 0.1  # seconds
    BEEP_FREQUENCY = 440  # Hz
    SAMPLE_RATE = 44100  # Hz

    def __init__(self):
        self.root = tk.Tk()
        self.root.title("HRTF Tester")
        self.root.geometry("800x800")

        # State variables
        self.elevation = tk.DoubleVar(value=0)
        self.volume = tk.DoubleVar(value=80)
        self.is_recording = False
        self.is_playing = False
        self.recorded_actions: List[HRTFAction] = []
        self.record_start_time: Optional[float] = None
        self.playback_start_time: Optional[float] = None
        self.processor: Optional[HRTFProcessor] = None
        self.output_file: Optional[str] = None
        self.current_playback_index = 0
        self.rippled_actions = set()

        # Pre-generate beep sound
        self._generate_beep()

        # UI elements
        self.canvas: Optional[tk.Canvas] = None
        self.status_var = tk.StringVar(value="Ready. Load a SOFA file to begin.")

        # Initialize UI
        self.create_widgets()
        self.setup_radar()

    def create_widgets(self):
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky="nsew")

        # Configure resizing behavior
        self.root.rowconfigure(0, weight=1)
        self.root.columnconfigure(0, weight=1)
        main_frame.rowconfigure(0, weight=3)   # radar
        main_frame.rowconfigure(1, weight=0)   # volume
        main_frame.rowconfigure(2, weight=0)   # buttons
        main_frame.rowconfigure(3, weight=0)   # status bar
        main_frame.columnconfigure(0, weight=1)

        # Add widgets in rows
        self._create_radar_frame(main_frame)
        self._create_volume_slider(main_frame)
        self._create_control_buttons(main_frame)
        self._create_status_bar(main_frame)


    def _create_radar_frame(self, parent):
        radar_frame = ttk.Frame(parent)
        radar_frame.grid(row=0, column=0, sticky="nsew", pady=(0, 10))

        radar_frame.columnconfigure(0, weight=1)
        radar_frame.columnconfigure(1, weight=0)
        radar_frame.rowconfigure(0, weight=1)

        self.canvas = tk.Canvas(
            radar_frame,
            bg="#2B2B2B",
            width=self.RADAR_SIZE,
            height=self.RADAR_SIZE
        )
        self.canvas.grid(row=0, column=0, sticky="nsew")

        elevation_frame = ttk.Frame(radar_frame)
        elevation_frame.grid(row=0, column=1, sticky="ns", padx=(10, 0))
        ttk.Label(elevation_frame, text="Elevation").pack()
        self.elevation_slider = ttk.Scale(
            elevation_frame,
            from_=90,
            to=-90,
            orient=tk.VERTICAL,
            variable=self.elevation,
            length=self.RADAR_SIZE
        )
        self.elevation_slider.pack(expand=True)



    def _create_volume_slider(self, parent):
        volume_frame = ttk.Frame(parent)
        volume_frame.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        ttk.Label(volume_frame, text="Volume").pack()
        self.volume_slider = ttk.Scale(
            volume_frame,
            from_=0,
            to=100,
            orient=tk.HORIZONTAL,
            variable=self.volume
        )
        self.volume_slider.pack(fill=tk.X, padx=20)


    def _create_control_buttons(self, parent):
        ctrl_frame = ttk.Frame(parent)
        ctrl_frame.grid(row=2, column=0, sticky="ew", pady=(10, 0))

        self.sofa_btn = ttk.Button(ctrl_frame, text="Load SOFA File", command=self.load_sofa)
        self.sofa_btn.pack(side=tk.LEFT, padx=5)

        self.record_btn = ttk.Button(ctrl_frame, text="Start Recording", command=self.toggle_recording, state=tk.DISABLED)
        self.record_btn.pack(side=tk.LEFT, padx=5)

        self.play_btn = ttk.Button(ctrl_frame, text="Play Recording", command=self.play_recording, state=tk.DISABLED)
        self.play_btn.pack(side=tk.LEFT, padx=5)


    def _create_status_bar(self, parent):
        self.status_bar = ttk.Label(
            parent,
            textvariable=self.status_var,
            relief=tk.SUNKEN,
            anchor=tk.W
        )
        # Remplacer pack() par grid()
        self.status_bar.grid(row=3, column=0, sticky="ew", pady=(10, 0))


    def setup_radar(self, event=None):
        """Setup the radar display with reference circles and lines."""
        self.canvas.delete("all")

        width = self.canvas.winfo_width()
        height = self.canvas.winfo_height()
        self.center_x = width // 2
        self.center_y = height // 2
        self.radius = min(width, height) // 2 - 40

        self._draw_reference_circles()
        self._draw_reference_lines()
        self._draw_degree_labels()

    def _draw_reference_circles(self):
        """Draw radar reference circles."""
        for r in [0.33, 0.66, 1.0]:
            self.canvas.create_oval(
                self.center_x - self.radius * r,
                self.center_y - self.radius * r,
                self.center_x + self.radius * r,
                self.center_y + self.radius * r,
                outline="#666666",
                width=2,
                tags="reference"
            )

    def _draw_reference_lines(self):
        """Draw radar reference lines."""
        for angle in [0, 90, 180, 270]:
            rad = math.radians(angle)
            self.canvas.create_line(
                self.center_x,
                self.center_y,
                self.center_x + self.radius * math.cos(rad),
                self.center_y + self.radius * math.sin(rad),
                fill="#666666",
                width=2,
                tags="reference"
            )

    def _draw_degree_labels(self):
        """Draw degree labels."""
        positions = [(-90, "270°"), (0, "0°"), (90, "90°"), (180, "180°")]
        for angle_offset, label in positions:
            angle = math.radians(angle_offset)
            x = self.center_x + (self.radius + 25) * math.sin(angle)
            y = self.center_y - (self.radius + 25) * math.cos(angle)
            self.canvas.create_text(
                x, y,
                text=label,
                fill="white",
                font=("Helvetica", 12),
                tags="reference"
            )

    def create_ripple_effect(self, x: float, y: float):
        """Create a ripple effect animation."""
        ripples = []
        for i in range(3):
            ripple = self.canvas.create_oval(
                x, y, x, y,
                outline="#00ff00",
                width=2,
                tags="ripple"
            )
            ripples.append(ripple)

        self._animate_ripples(ripples, x, y, 1)

    def _animate_ripples(self, ripples: List[int], x: float, y: float, step: int):
        """Animate ripple effects."""
        if step <= self.RIPPLE_STEPS:
            for i, ripple in enumerate(ripples):
                if step >= i * 5:
                    current_step = step - i * 5
                    if current_step > 0 and current_step <= 15:
                        radius = current_step * 4
                        opacity = int(255 * (1 - current_step / 15))
                        color = f"#00{opacity:02x}00"

                        self.canvas.coords(
                            ripple,
                            x - radius, y - radius,
                            x + radius, y + radius
                        )
                        self.canvas.itemconfig(ripple, outline=color)

            self.root.after(
                self.RIPPLE_DURATION // self.RIPPLE_STEPS,
                lambda: self._animate_ripples(ripples, x, y, step + 1)
            )
        else:
            for ripple in ripples:
                self.canvas.delete(ripple)

    def _calculate_position(self, x: float, y: float) -> Tuple[float, float]:
        """Calculate angle and radius from click position."""
        dx = x - self.center_x
        dy = y - self.center_y
        angle = (90 - math.degrees(math.atan2(-dy, dx))) % 360
        radius = math.sqrt(dx * dx + dy * dy) / self.radius
        return angle, radius

    def _position_from_angle(self, angle: float, radius_factor: float = 1.0) -> Tuple[float, float]:
        """Convert angle and radius to x,y coordinates on the radar."""
        angle_rad = math.radians(90 - angle)
        x = self.center_x + self.radius * radius_factor * math.cos(angle_rad)
        y = self.center_y - self.radius * radius_factor * math.sin(angle_rad)
        return x, y

    def on_radar_click(self, event):
        """Handle radar click events."""
        if not self.is_recording or not self.processor:
            return

        angle, radius = self._calculate_position(event.x, event.y)

        current_time = time.time()
        if self.record_start_time is None:
            self.record_start_time = current_time

        self.recorded_actions.append(HRTFAction(
            timestamp=current_time - self.record_start_time,
            azimuth=angle,
            elevation=self.elevation.get(),
            radius=radius
        ))

        # Calculate distance-based volume for immediate feedback
        base_volume = self.volume.get()
        if radius <= 1.0:
            feedback_volume = base_volume * (0.5 + 0.5 * (1.0 - radius))
        else:
            feedback_volume = base_volume * 0.5

        self._play_beep(feedback_volume)
        self.create_ripple_effect(event.x, event.y)
        self._update_status_for_position(angle)

    def _update_status_for_position(self, angle: float):
        """Update status bar with position information."""
        self.status_var.set(
            f"Position: Azimuth={angle:.1f}°, "
            f"Elevation={self.elevation.get():.1f}°"
        )

    def load_sofa(self):
        """Load a SOFA file."""
        file_path = filedialog.askopenfilename(
            filetypes=[("SOFA files", "*.sofa")]
        )
        if file_path:
            try:
                self.processor = HRTFProcessor(file_path)
                self.status_var.set(f"Loaded SOFA: {os.path.basename(file_path)}")
                self.record_btn.configure(state=tk.NORMAL)
            except Exception as e:
                self.status_var.set(f"Error loading SOFA: {str(e)}")
                self.processor = None

    def toggle_recording(self):
        """Toggle recording state."""
        self.is_recording = not self.is_recording
        if self.is_recording:
            self._start_recording()
        else:
            self._stop_recording()

    def _start_recording(self):
        """Start recording."""
        self.recorded_actions.clear()
        self.record_start_time = None
        self.record_btn.configure(text="Stop Recording")
        self.play_btn.configure(state=tk.DISABLED)
        self.status_var.set("Recording... Click on radar to add positions.")

    def _stop_recording(self):
        """Stop recording and process the result."""
        self.record_btn.configure(text="Start Recording")
        if self.recorded_actions:
            try:
                # Create a temporary file for the output
                temp_file = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
                temp_file.close()
                self.output_file = temp_file.name
                
                current_volume = self.volume.get() / 100.0
                self.processor.process_recording(self.recorded_actions, self.output_file, current_volume)
                self.play_btn.configure(state=tk.NORMAL)
                self.status_var.set(
                    f"Recording finished. {len(self.recorded_actions)} positions recorded. "
                    f"Saved to temporary file"
                )
            except Exception as e:
                self.status_var.set(f"Error processing recording: {str(e)}")
        else:
            self.status_var.set("Recording cancelled. No positions recorded.")

    def play_recording(self):
        """Play back the recorded sequence."""
        if not self.recorded_actions or not self.output_file or self.is_playing:
            return

        try:
            data, fs = sf.read(self.output_file)

            self.is_playing = True
            self.playback_start_time = time.time()
            self.current_playback_index = 0
            self.rippled_actions = set()

            self.canvas.delete("playback_marker")
            self.canvas.delete("playback_ripple")

            self.play_btn.configure(state=tk.DISABLED, text="Playing...")
            self.record_btn.configure(state=tk.DISABLED)

            sd.play(data, fs, blocking=False)

            self.status_var.set("Playing back recording...")
            self._update_playback_visuals()

        except Exception as e:
            self.status_var.set(f"Error during playback: {str(e)}")
            self._reset_playback_state()

    def _update_playback_visuals(self):
        """Update the visual playback in real-time."""
        if not self.is_playing or not self.recorded_actions:
            return

        current_time = time.time() - self.playback_start_time

        current_action = None
        for i, action in enumerate(self.recorded_actions):
            if action.timestamp <= current_time:
                # Check if we're still within the display window for this action
                time_since_action = current_time - action.timestamp
                if time_since_action <= 0.3:  # Show marker for 300ms after action
                    current_action = action
                    self.current_playback_index = i
            else:
                break

        if current_action:
            self._show_playback_marker(current_action)

            action_index = self.current_playback_index
            time_since_action = current_time - current_action.timestamp

            should_show_ripple = (
                    action_index not in self.rippled_actions and
                    (time_since_action < 0.15 or
                     (action_index == 0 and current_time < 0.2))
            )

            if should_show_ripple:
                self._create_playback_ripple(current_action)
                self.rippled_actions.add(action_index)
        else:
            # Hide marker when no current action
            self.canvas.delete("playback_marker")

        total_duration = self.recorded_actions[-1].timestamp + 1.0
        if current_time >= total_duration:
            self._finish_playback()
        else:
            self.root.after(50, self._update_playback_visuals)

    def _show_playback_marker(self, action: HRTFAction):
        """Show the current playback position marker."""
        self.canvas.delete("playback_marker")

        x, y = self._position_from_angle(action.azimuth, action.radius)

        marker_size = 6
        self.canvas.create_oval(
            x - marker_size, y - marker_size,
            x + marker_size, y + marker_size,
            fill="#ff4444",
            outline="#ffffff",
            width=2,
            tags="playback_marker"
        )

        self.status_var.set(
            f"Playing: Azimuth={action.azimuth:.1f}°, "
            f"Elevation={action.elevation:.1f}°, "
            f"Distance={action.radius:.2f}"
        )

    def _create_playback_ripple(self, action: HRTFAction):
        """Create a ripple effect at the current playback position."""
        x, y = self._position_from_angle(action.azimuth, action.radius)

        ripples = []
        for i in range(3):
            ripple = self.canvas.create_oval(
                x, y, x, y,
                outline="#ff4444",
                width=2,
                tags="playback_ripple"
            )
            ripples.append(ripple)

        self._animate_playback_ripples(ripples, x, y, 1)

    def _animate_playback_ripples(self, ripples: list, x: float, y: float, step: int):
        """Animate playback ripple effects."""
        if step <= self.RIPPLE_STEPS:
            for i, ripple in enumerate(ripples):
                if step >= i * 5:
                    current_step = step - i * 5
                    if current_step > 0 and current_step <= 15:
                        radius = current_step * 4
                        opacity = int(255 * (1 - current_step / 15))
                        color = f"#ff{opacity:02x}{opacity:02x}"

                        self.canvas.coords(
                            ripple,
                            x - radius, y - radius,
                            x + radius, y + radius
                        )
                        self.canvas.itemconfig(ripple, outline=color)

            self.root.after(
                self.RIPPLE_DURATION // self.RIPPLE_STEPS,
                lambda: self._animate_playback_ripples(ripples, x, y, step + 1)
            )
        else:
            for ripple in ripples:
                self.canvas.delete(ripple)

    def _finish_playback(self):
        """Clean up and finish playback."""
        self.is_playing = False

        sd.stop()

        self.canvas.delete("playback_marker")
        self.canvas.delete("playback_ripple")

        self.play_btn.configure(state=tk.NORMAL, text="Play Recording")
        self.record_btn.configure(state=tk.NORMAL)

        self.status_var.set("Playback finished")

    def _reset_playback_state(self):
        """Reset playback state after error."""
        self.is_playing = False
        self.play_btn.configure(state=tk.NORMAL, text="Play Recording")
        self.record_btn.configure(state=tk.NORMAL)
        self.canvas.delete("playback_marker")
        self.canvas.delete("playback_ripple")

    def _generate_beep(self):
        """Generate a basic beep sound for immediate feedback."""
        t = np.linspace(0, self.BEEP_DURATION, int(self.BEEP_DURATION * self.SAMPLE_RATE), dtype=np.float32)
        beep = np.sin(2 * np.pi * self.BEEP_FREQUENCY * t)

        attack = int(0.01 * self.SAMPLE_RATE)
        release = int(0.01 * self.SAMPLE_RATE)

        envelope = np.ones_like(beep)
        envelope[:attack] = np.linspace(0, 1, attack)
        envelope[-release:] = np.linspace(1, 0, release)

        self.beep_sound = (beep * envelope).astype(np.float32)

    def _play_beep(self, volume: float = 1.0):
        """Play the beep sound with given volume."""
        sd.play(self.beep_sound * (volume / 100.0), self.SAMPLE_RATE)

    def _cleanup_temp_file(self):
        """Clean up the temporary output file."""
        if self.output_file and os.path.exists(self.output_file):
            try:
                os.unlink(self.output_file)
            except OSError:
                pass  # File might already be deleted

    def run(self):
        """Start the application."""
        self.canvas.bind("<Button-1>", self.on_radar_click)
        self.canvas.bind("<Configure>", self.setup_radar)
        
        # Set up cleanup on window close
        self.root.protocol("WM_DELETE_WINDOW", self._on_closing)
        
        self.root.mainloop()

    def _on_closing(self):
        """Handle application closing."""
        self._cleanup_temp_file()
        self.root.destroy()


if __name__ == "__main__":
    app = HRTFTester()
    app.run()