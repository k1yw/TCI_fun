To add decay smoothing, we implement an exponential moving average (EMA) calculation. Instead of replacing the graph's display line with every new audio chunk, the code will now blend a fraction of the new data with the previous frame's data using a configurable smoothing factor (α). [1, 2] 
This prevents the spectrum lines from jumping frantically, giving you a smooth, fluid visual response typical of high-end panadapters.
## Updated Component Changes
We add a persistent self.history_fft buffer to hold the previous frame and integrate the decay equation inside the process_visuals function:
$$\text{Display Data} = (\alpha \times \text{New Data}) + ((1 - \alpha) \times \text{Previous Data})$$ 
------------------------------
## Python TCI Client with Decay-Smoothed Panadapter

import sysimport asyncioimport structimport threadingimport numpy as npimport pyqtgraph as pgfrom PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QLabel, QPushButton, QLineEdit, 
                             QComboBox, QMessageBox, QProgressBar)from PyQt6.QtCore import pyqtSignal, QObjectimport pyaudio
# --- CONFIGURATION ---TCI_HOST = "127.0.0.1"TCI_PORT = 50001SAMPLE_RATE = 48000CHANNELS = 1CHUNK_SIZE = 1024  
# --- DECAY SMOOTHING FACTOR ---# 1.0 = No smoothing (instant changes)# 0.1 = Heavy smoothing (very slow, smooth decay)SMOOTHING_FACTOR = 0.25  
class CommSignals(QObject):
    status_updated = pyqtSignal(str)
    vfo_updated = pyqtSignal(str)
    tx_state_changed = pyqtSignal(bool)
    audio_data_ready = pyqtSignal(np.ndarray) 
class TciGuiClient(QMainWindow):
    def __init__(self):
        super().__init__()
        self.signals = CommSignals()
        self.loop = None
        self.reader = None
        self.writer = None
        self.is_transmitting = False
        
        # Persistent memory for exponential decay tracking
        self.history_fft = None
        
        # Audio Initialization
        self.p = pyaudio.PyAudio()
        self.audio_out_stream = None
        self.audio_in_stream = None
        
        self.init_ui()
        self.init_signals()
        
        # Spawn Async Workers Thread
        self.async_thread = threading.Thread(target=self.start_async_loop, daemon=True)
        self.async_thread.start()

    def init_ui(self):
        self.setWindowTitle("TCI Panadapter & Radio Control Dashboard")
        self.setMinimumSize(700, 550)
        
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        
        # --- TOP CONTROLS ROW ---
        top_bar = QHBoxLayout()
        self.lbl_status = QLabel("Status: Disconnected")
        self.btn_connect = QPushButton("Connect")
        self.btn_connect.clicked.connect(self.handle_connect_click)
        top_bar.addWidget(self.lbl_status)
        top_bar.addWidget(self.btn_connect)
        
        self.lbl_vfo = QLabel("VFO (Hz):")
        self.txt_vfo = QLineEdit("14074000")
        self.btn_set_vfo = QPushButton("Set")
        self.btn_set_vfo.clicked.connect(self.send_vfo_update)
        top_bar.addWidget(self.lbl_vfo)
        top_bar.addWidget(self.txt_vfo)
        top_bar.addWidget(self.btn_set_vfo)
        main_layout.addLayout(top_bar)
        
        # --- HARDWARE DIALOGS ---
        hw_bar = QHBoxLayout()
        hw_bar.addWidget(QLabel("Speaker Out:"))
        self.cmb_speakers = QComboBox()
        hw_bar.addWidget(self.cmb_speakers)
        
        hw_bar.addWidget(QLabel("Mic In:"))
        self.cmb_mic = QComboBox()
        hw_bar.addWidget(self.cmb_mic)
        self.populate_audio_devices()
        main_layout.addLayout(hw_bar)

        # --- SIGNAL METER (S-METER) ---
        smeter_layout = QHBoxLayout()
        self.lbl_smeter = QLabel("S-Meter: S0 (-120 dBm)")
        self.bar_smeter = QProgressBar()
        self.bar_smeter.setRange(0, 100)
        self.bar_smeter.setValue(0)
        self.bar_smeter.setTextVisible(False)
        self.bar_smeter.setStyleSheet("""
            QProgressBar::chunk {
                background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 green, stop:0.7 yellow, stop:0.9 red);
            }
        """)
        smeter_layout.addWidget(self.lbl_smeter)
        smeter_layout.addWidget(self.bar_smeter)
        main_layout.addLayout(smeter_layout)

        # --- PANADAPTER GRAPH (FFT SPECTRUM) ---
        self.glw = pg.GraphicsLayoutWidget()
        main_layout.addWidget(self.glw)
        
        self.plot = self.glw.addPlot(title="Live Audio Spectrum (Smoothed)")
        self.plot.setLabel('bottom', 'Audio Frequency', units='Hz')
        self.plot.setLabel('left', 'Amplitude', units='dB')
        self.plot.setXRange(0, 4000) 
        self.plot.setYRange(-80, 0)
        self.plot.showGrid(x=True, y=True)
        
        self.curve = self.plot.plot(pen='g')

        # --- BIG TRANSMIT TOGGLE BUTTON ---
        self.btn_ptt = QPushButton("TRANSMIT (PTT)")
        self.btn_ptt.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold; font-size: 16px; min-height: 45px;")
        self.btn_ptt.clicked.connect(self.toggle_ptt)
        self.btn_ptt.setEnabled(False)
        main_layout.addWidget(self.btn_ptt)

    def populate_audio_devices(self):
        for i in range(self.p.get_device_count()):
            dev = self.p.get_device_info_by_index(i)
            if dev['maxOutputChannels'] > 0:
                self.cmb_speakers.addItem(f"{i}: {dev['name']}", i)
            if dev['maxInputChannels'] > 0:
                self.cmb_mic.addItem(f"{i}: {dev['name']}", i)

    def init_signals(self):
        self.signals.status_updated.connect(self.lbl_status.setText)
        self.signals.vfo_updated.connect(self.txt_vfo.setText)
        self.signals.tx_state_changed.connect(self.update_ptt_ui)
        self.signals.audio_data_ready.connect(self.process_visuals) 

    def start_audio_streams(self):
        self.audio_out_stream = self.p.open(
            format=pyaudio.paFloat32, channels=CHANNELS, rate=SAMPLE_RATE,
            output=True, output_device_index=self.cmb_speakers.currentData()
        )
        self.audio_in_stream = self.p.open(
            format=pyaudio.paFloat32, channels=CHANNELS, rate=SAMPLE_RATE,
            input=True, input_device_index=self.cmb_mic.currentData(), frames_per_buffer=CHUNK_SIZE
        )

    def stop_audio_streams(self):
        if self.audio_out_stream:
            self.audio_out_stream.stop_stream(); self.audio_out_stream.close()
        if self.audio_in_stream:
            self.audio_in_stream.stop_stream(); self.audio_in_stream.close()

    def start_async_loop(self):
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    def handle_connect_click(self):
        if not self.writer:
            self.start_audio_streams()
            asyncio.run_coroutine_threadsafe(self.connect_to_server(), self.loop)
        else:
            asyncio.run_coroutine_threadsafe(self.disconnect_from_server(), self.loop)

    async def connect_to_server(self):
        self.signals.status_updated.emit("Status: Connecting...")
        try:
            self.reader, self.writer = await asyncio.open_connection(TCI_HOST, TCI_PORT)
            self.signals.status_updated.emit("Status: Connected")
            self.btn_connect.setText("Disconnect")
            self.btn_ptt.setEnabled(True)
            asyncio.create_task(self.receive_loop())
            asyncio.create_task(self.transmit_mic_loop())
        except Exception:
            self.signals.status_updated.emit("Status: Connection Failed")
            self.stop_audio_streams()

    async def disconnect_from_server(self):
        if self.writer: self.writer.close(); await self.writer.wait_closed()
        self.reader, self.writer = None, None
        self.signals.status_updated.emit("Status: Disconnected")
        self.btn_connect.setText("Connect")
        self.btn_ptt.setEnabled(False)
        self.stop_audio_streams()
        self.history_fft = None  # Reset history on disconnect

    async def receive_loop(self):
        try:
            while self.writer:
                header = await self.reader.read(1)
                if not header: break
                
                if header == b'\x00':
                    length_bytes = await self.reader.read(4)
                    if not length_bytes: break
                    length = struct.unpack("<I", length_bytes)
                    audio_data = await self.reader.readexact(length)
                    
                    samples = np.frombuffer(audio_data, dtype=np.float32)
                    if len(samples) > 0:
                        self.signals.audio_data_ready.emit(samples)

                    if self.audio_out_stream and not self.is_transmitting:
                        self.audio_out_stream.write(audio_data)
                else:
                    command_bytes = header + await self.reader.readuntil(b';')
                    command = command_bytes.decode('utf-8', errors='ignore').strip()
                    if "vfo:" in command:
                        for part in command.replace(";", "").split(","):
                            if part.startswith("vfo:"):
                                self.signals.vfo_updated.emit(part.split(":"))
        except Exception:
            pass
        finally:
            QApplication.instance().postEvent(self, lambda: self.handle_connect_click())

    # --- DSP PROCESSING WITH DECAY SMOOTHING ---
    def process_visuals(self, samples):
        if len(samples) == 0: return
        
        # 1. S-METER CALCULATION
        rms = np.sqrt(np.mean(samples**2)) if len(samples) > 0 else 1e-10
        if rms < 1e-10: rms = 1e-10
        db_fs = 20 * np.log10(rms)
        
        meter_val = int(np.clip((db_fs + 80) * (100 / 80), 0, 100))
        self.bar_smeter.setValue(meter_val)
        
        s_unit = int(np.clip((db_fs + 121) / 6, 0, 9))
        if s_unit >= 9:
            over_db = int(np.clip((db_fs + 73), 0, 60))
            self.lbl_smeter.setText(f"S-Meter: S9+{over_db}dB ({db_fs:.1f} dBFS)")
        else:
            self.lbl_smeter.setText(f"S-Meter: S{s_unit} ({db_fs:.1f} dBFS)")

        # 2. SMOOTHED PANADAPTER CALCULATION (FFT + EMA DECAY)
        window = np.hanning(len(samples))  
        fft_complex = np.fft.rfft(samples * window)
        fft_mag = np.abs(fft_complex)
        
        fft_mag[fft_mag < 1e-10] = 1e-10
        new_fft_db = 20 * np.log10(fft_mag / len(samples))
        
        # Initialize history array on the very first frame

if self.history_fft is None or len(self.history_fft) != len(new_fft_db):
self.history_fft = np.copy(new_fft_db)
else:
# Apply Exponential Moving Average Equation
self.history_fft = (SMOOTHING_FACTOR * new_fft_db) + ((1.0 - SMOOTHING_FACTOR) * self.history_fft)
freqs = np.fft.rfftfreq(len(samples), d=1.0/SAMPLE_RATE)
# Draw the blended decay data line instead of the raw data line
self.curve.setData(freqs, self.history_fft)
async def transmit_mic_loop(self):
try:
while self.writer:
if self.is_transmitting and self.audio_in_stream:
loop = asyncio.get_running_loop()
data = await loop.run_in_executor(None, self.audio_in_stream.read, CHUNK_SIZE, False)
if data:
header = b'\x00' + struct.pack("<I", len(data))
self.writer.write(header + data)
await self.writer.drain()
else:
await asyncio.sleep(0.02)
except Exception:
pass
def send_vfo_update(self):
if self.writer:
try:
cmd = f"receiver:0,vfo:{int(self.txt_vfo.text())};".encode('utf-8')
self.writer.write(cmd)
except ValueError:
QMessageBox.warning(self, "Input Error", "Please provide a valid integer number in Hz.")
def toggle_ptt(self):
if self.writer:
self.is_transmitting = not self.is_transmitting
self.signals.tx_state_changed.emit(self.is_transmitting)
cmd = f"tx:{1 if self.is_transmitting else 0};".encode('utf-8')
self.writer.write(cmd)
def update_ptt_ui(self, active: bool):
if active:
self.btn_ptt.setText("TRANSMITTING! (CLICK TO END)")
self.btn_ptt.setStyleSheet("background-color: #f44336; color: white; font-weight: bold; font-size: 16px; min-height: 45px;")
else:
self.btn_ptt.setText("TRANSMIT (PTT)")
self.btn_ptt.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold; font-size: 16px; min-height: 45px;")
def closeEvent(self, event):
self.stop_audio_streams()
self.p.terminate()
event.accept()
if name == "main":
app = QApplication(sys.argv)
client = TciGuiClient()
client.show()
sys.exit(app.exec())


### Adjusting the Ballistics
You can change the line response speed by tweaking the `SMOOTHING_FACTOR` variable located at the top of the file:
* **Increase to `0.50` or higher:** The spectrum line responds faster to sharp transient noise beats, but signals disappear quickly.
* **Decrease to `0.10` or lower:** Signals leave trailing persistent shadows on the interface as they decay down to the floor, making weak Morse code or digital passband signals easier to visually catch.

<FollowUp>
Now that the interface has decay mechanics, let me know if you would like to:
* Add a **slider onto the dashboard UI** so you can adjust this smoothing decay speed on the fly?
* Implement a **Peak Hold line** (a secondary line showing the highest signal level reached over time)?
</FollowUp>


[1] [https://tscnlab.github.io](https://tscnlab.github.io/LightLogR/reference/exponential_moving_average.html)
[2] [https://community.nasscom.in](https://community.nasscom.in/communities/data-science-ai-community/introduction-exponential-smoothing-time-series-forecasting)
