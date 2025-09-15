"""
GUI interface for Krisp AI Clone
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import threading
import time
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np

from real_time_processor import RealTimeAccentRemover
from config import *

class AccentRemoverGUI:
    """Main GUI application for accent removal"""
    
    def __init__(self):
        self.root = tk.Tk()
        self.root.title(WINDOW_TITLE)
        self.root.geometry(f"{WINDOW_SIZE[0]}x{WINDOW_SIZE[1]}")
        
        # Initialize processor
        self.processor = RealTimeAccentRemover()
        self.is_running = False
        
        # GUI variables
        self.input_device_var = tk.StringVar()
        self.output_device_var = tk.StringVar()
        self.noise_reduction_var = tk.BooleanVar(value=True)
        self.gain_normalization_var = tk.BooleanVar(value=True)
        
        # Performance monitoring
        self.performance_data = {
            'latency': [],
            'frames': [],
            'time': []
        }
        
        self.setup_ui()
        self.setup_monitoring()
        
    def setup_ui(self):
        """Set up the user interface"""
        # Main container
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        
        # Title
        title_label = ttk.Label(main_frame, text="Krisp AI Clone - Voice Accent Remover", 
                               font=('Arial', 16, 'bold'))
        title_label.grid(row=0, column=0, columnspan=3, pady=(0, 20))
        
        # Status section (create first so log_message works)
        self.setup_status_section(main_frame, row=4)
        
        # Now that status_text exists, we can refresh devices
        self.refresh_devices()
        
        # Device selection section
        self.setup_device_selection(main_frame, row=1)
        
        # Settings section
        self.setup_settings_section(main_frame, row=2)
        
        # Control buttons
        self.setup_control_buttons(main_frame, row=3)
        
        # Performance monitoring
        self.setup_performance_section(main_frame, row=5)
        
    def setup_device_selection(self, parent, row):
        """Set up audio device selection"""
        device_frame = ttk.LabelFrame(parent, text="Audio Devices", padding="10")
        device_frame.grid(row=row, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=(0, 10))
        device_frame.columnconfigure(1, weight=1)
        
        # Input device
        ttk.Label(device_frame, text="Input Device:").grid(row=0, column=0, sticky=tk.W, padx=(0, 10))
        self.input_combo = ttk.Combobox(device_frame, textvariable=self.input_device_var, 
                                       state="readonly", width=50)
        self.input_combo.grid(row=0, column=1, sticky=(tk.W, tk.E), padx=(0, 10))
        
        # Output device
        ttk.Label(device_frame, text="Output Device:").grid(row=1, column=0, sticky=tk.W, padx=(0, 10), pady=(5, 0))
        self.output_combo = ttk.Combobox(device_frame, textvariable=self.output_device_var, 
                                        state="readonly", width=50)
        self.output_combo.grid(row=1, column=1, sticky=(tk.W, tk.E), padx=(0, 10), pady=(5, 0))
        
        # Refresh button
        refresh_btn = ttk.Button(device_frame, text="Refresh", command=self.refresh_devices)
        refresh_btn.grid(row=0, column=2, rowspan=2, padx=(10, 0))
        # Devices will be loaded after status section is ready
        
    def setup_settings_section(self, parent, row):
        """Set up processing settings"""
        settings_frame = ttk.LabelFrame(parent, text="Processing Settings", padding="10")
        settings_frame.grid(row=row, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=(0, 10))
        
        # Noise reduction
        noise_check = ttk.Checkbutton(settings_frame, text="Enable Noise Reduction", 
                                     variable=self.noise_reduction_var)
        noise_check.grid(row=0, column=0, sticky=tk.W)
        
        # Gain normalization
        gain_check = ttk.Checkbutton(settings_frame, text="Enable Gain Normalization", 
                                    variable=self.gain_normalization_var)
        gain_check.grid(row=1, column=0, sticky=tk.W, pady=(5, 0))
        
    def setup_control_buttons(self, parent, row):
        """Set up control buttons"""
        control_frame = ttk.Frame(parent)
        control_frame.grid(row=row, column=0, columnspan=3, pady=(0, 20))
        
        # Start/Stop button
        self.start_stop_btn = ttk.Button(control_frame, text="Start Accent Removal", 
                                        command=self.toggle_processing, style="Accent.TButton")
        self.start_stop_btn.pack(side=tk.LEFT, padx=(0, 10))
        
        # Model management buttons
        load_model_btn = ttk.Button(control_frame, text="Load Model", 
                                   command=self.load_model)
        load_model_btn.pack(side=tk.LEFT, padx=(0, 10))
        
        save_model_btn = ttk.Button(control_frame, text="Save Model", 
                                   command=self.save_model)
        save_model_btn.pack(side=tk.LEFT)
        
    def setup_status_section(self, parent, row):
        """Set up status display"""
        status_frame = ttk.LabelFrame(parent, text="Status", padding="10")
        status_frame.grid(row=row, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=(0, 10))
        status_frame.columnconfigure(0, weight=1)
        
        # Status text
        self.status_text = tk.Text(status_frame, height=6, wrap=tk.WORD)
        self.status_text.grid(row=0, column=0, sticky=(tk.W, tk.E))
        
        # Scrollbar
        status_scroll = ttk.Scrollbar(status_frame, orient=tk.VERTICAL, command=self.status_text.yview)
        status_scroll.grid(row=0, column=1, sticky=(tk.N, tk.S))
        self.status_text.configure(yscrollcommand=status_scroll.set)
        
        self.log_message("Krisp AI Clone initialized. Select audio devices and click 'Start' to begin.")
        
    def setup_performance_section(self, parent, row):
        """Set up performance monitoring"""
        perf_frame = ttk.LabelFrame(parent, text="Performance Monitor", padding="10")
        perf_frame.grid(row=row, column=0, columnspan=3, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(0, 10))
        perf_frame.columnconfigure(0, weight=1)
        parent.rowconfigure(row, weight=1)
        
        # Create matplotlib figure
        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(8, 4))
        self.fig.tight_layout(pad=3.0)
        
        # Latency plot
        self.ax1.set_title("Processing Latency")
        self.ax1.set_ylabel("Latency (ms)")
        self.ax1.grid(True, alpha=0.3)
        self.latency_line, = self.ax1.plot([], [], 'b-', linewidth=2)
        
        # Frame rate plot
        self.ax2.set_title("Frame Processing Rate")
        self.ax2.set_xlabel("Time (s)")
        self.ax2.set_ylabel("Frames/sec")
        self.ax2.grid(True, alpha=0.3)
        self.framerate_line, = self.ax2.plot([], [], 'g-', linewidth=2)
        
        # Embed plot in tkinter
        self.canvas = FigureCanvasTkAgg(self.fig, perf_frame)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
    def setup_monitoring(self):
        """Set up performance monitoring thread"""
        self.monitoring_thread = threading.Thread(target=self.monitoring_worker, daemon=True)
        self.monitoring_thread.start()
        
    def refresh_devices(self):
        """Refresh audio device lists"""
        try:
            # Get input devices
            input_devices_raw = self.processor.list_audio_devices()
            input_devices = [f"{d['index']}: {d['name']}" for d in input_devices_raw]
            self.input_combo['values'] = input_devices
            if input_devices:
                self.input_combo.current(0)
            
            # Get output devices
            output_devices_raw = self.processor.audio_capture.list_output_devices()
            output_devices = [f"{d['index']}: {d['name']}" for d in output_devices_raw]
            self.output_combo['values'] = output_devices
            if output_devices:
                self.output_combo.current(0)
                
            if hasattr(self, 'status_text'):
                self.log_message(f"Found {len(input_devices_raw)} input and {len(output_devices_raw)} output devices")
            else:
                print(f"Found {len(input_devices_raw)} input and {len(output_devices_raw)} output devices")
            
        except Exception as e:
            if hasattr(self, 'status_text'):
                self.log_message(f"Error refreshing devices: {e}")
            else:
                print(f"Error refreshing devices: {e}")
            try:
                messagebox.showerror("Error", f"Failed to refresh audio devices: {e}")
            except:
                print(f"Failed to refresh audio devices: {e}")
    
    def toggle_processing(self):
        """Toggle accent removal processing"""
        if not self.is_running:
            self.start_processing()
        else:
            self.stop_processing()
    
    def start_processing(self):
        """Start accent removal"""
        try:
            # Get selected devices
            input_device = None
            output_device = None
            
            if self.input_device_var.get():
                input_device = int(self.input_device_var.get().split(':')[0])
            
            if self.output_device_var.get():
                output_device = int(self.output_device_var.get().split(':')[0])
            
            # Update processor settings
            self.processor.noise_reduction_enabled = self.noise_reduction_var.get()
            self.processor.gain_normalization_enabled = self.gain_normalization_var.get()
            
            # Start processing
            if self.processor.start_processing(input_device, output_device):
                self.is_running = True
                self.start_stop_btn.config(text="Stop Accent Removal", style="Accent.TButton")
                self.log_message("Started real-time accent removal")
                
                # Reset performance data
                self.performance_data = {'latency': [], 'frames': [], 'time': []}
                
            else:
                messagebox.showerror("Error", "Failed to start accent removal")
                
        except Exception as e:
            self.log_message(f"Error starting processing: {e}")
            messagebox.showerror("Error", f"Failed to start processing: {e}")
    
    def stop_processing(self):
        """Stop accent removal"""
        try:
            self.processor.stop_processing()
            self.is_running = False
            self.start_stop_btn.config(text="Start Accent Removal")
            self.log_message("Stopped accent removal")
            
        except Exception as e:
            self.log_message(f"Error stopping processing: {e}")
    
    def load_model(self):
        """Load a pre-trained model"""
        try:
            file_path = filedialog.askopenfilename(
                title="Load Model",
                filetypes=[("PyTorch models", "*.pth"), ("All files", "*.*")]
            )
            
            if file_path:
                self.processor.voice_converter.load_model(file_path)
                self.log_message(f"Loaded model from {file_path}")
                
        except Exception as e:
            self.log_message(f"Error loading model: {e}")
            messagebox.showerror("Error", f"Failed to load model: {e}")
    
    def save_model(self):
        """Save the current model"""
        try:
            file_path = filedialog.asksaveasfilename(
                title="Save Model",
                defaultextension=".pth",
                filetypes=[("PyTorch models", "*.pth"), ("All files", "*.*")]
            )
            
            if file_path:
                self.processor.voice_converter.save_model(file_path)
                self.log_message(f"Saved model to {file_path}")
                
        except Exception as e:
            self.log_message(f"Error saving model: {e}")
            messagebox.showerror("Error", f"Failed to save model: {e}")
    
    def log_message(self, message):
        """Add message to status log"""
        timestamp = time.strftime("%H:%M:%S")
        formatted_message = f"[{timestamp}] {message}\n"
        
        self.status_text.insert(tk.END, formatted_message)
        self.status_text.see(tk.END)
    
    def monitoring_worker(self):
        """Background thread for performance monitoring"""
        start_time = time.time()
        
        while True:
            try:
                if self.is_running:
                    # Get performance stats
                    stats = self.processor.get_performance_stats()
                    
                    if stats:
                        current_time = time.time() - start_time
                        
                        # Update performance data
                        self.performance_data['time'].append(current_time)
                        self.performance_data['latency'].append(stats['average_latency_ms'])
                        
                        # Calculate frame rate
                        if len(self.performance_data['frames']) > 0:
                            frame_diff = stats['frames_processed'] - self.performance_data['frames'][-1]
                            framerate = frame_diff / 1.0  # 1 second update interval
                        else:
                            framerate = 0
                        
                        self.performance_data['frames'].append(stats['frames_processed'])
                        
                        # Keep only last 60 seconds of data
                        max_points = 60
                        for key in self.performance_data:
                            if len(self.performance_data[key]) > max_points:
                                self.performance_data[key] = self.performance_data[key][-max_points:]
                        
                        # Update plots
                        self.update_plots(framerate)
                
                time.sleep(1.0)  # Update every second
                
            except Exception as e:
                print(f"Error in monitoring worker: {e}")
                time.sleep(1.0)
    
    def update_plots(self, framerate):
        """Update performance plots"""
        try:
            if len(self.performance_data['time']) < 2:
                return
            
            # Update latency plot
            self.latency_line.set_data(self.performance_data['time'], self.performance_data['latency'])
            self.ax1.relim()
            self.ax1.autoscale_view()
            
            # Update frame rate plot
            framerate_data = [framerate] * len(self.performance_data['time'])
            self.framerate_line.set_data(self.performance_data['time'], framerate_data)
            self.ax2.relim()
            self.ax2.autoscale_view()
            
            # Redraw
            self.canvas.draw_idle()
            
        except Exception as e:
            print(f"Error updating plots: {e}")
    
    def on_closing(self):
        """Handle application closing"""
        if self.is_running:
            self.stop_processing()
        
        self.processor.cleanup()
        self.root.destroy()
    
    def run(self):
        """Run the GUI application"""
        # Set up close handler
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        
        # Configure style
        style = ttk.Style()
        if THEME == "dark":
            style.theme_use('clam')  # Use a theme that supports customization
        
        # Start the GUI
        self.root.mainloop()

def main():
    """Main function"""
    app = AccentRemoverGUI()
    app.run()

if __name__ == "__main__":
    main()
