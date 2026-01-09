import sys
import os
import json
import time
import cv2
import bcrypt
import face_recognition
import mediapipe as mp
import numpy as np
from pynput import keyboard
from PIL import Image, ImageDraw

# PyQt6 Imports
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
    QLabel, QLineEdit, QPushButton, QSystemTrayIcon, QMenu, 
    QMessageBox, QStackedWidget, QGraphicsDropShadowEffect, QFrame,
    QGridLayout
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QPoint, QPropertyAnimation, QEasingCurve
from PyQt6.QtGui import QIcon, QColor, QAction, QPainter, QRadialGradient, QBrush, QPen

# --- Global Settings ---

# Handle paths for both development and PyInstaller builds
if getattr(sys, 'frozen', False):
    BASE_DIR = os.path.dirname(sys.executable)
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_FILE = os.path.join(BASE_DIR, "user_profiles.json")
ICON_FILE = os.path.join(BASE_DIR, "shield_icon.png")
APP_TITLE = "Privacy Shutter Enterprise"

# --- Helpers ---

class AssetHelper:
    """
    Generates a default icon if one is missing, so the app doesn't look broken on first run.
    """
    @staticmethod
    def ensure_icon_exists():
        if not os.path.exists(ICON_FILE):
            try:
                size = 256
                img = Image.new('RGBA', (size, size), (0, 0, 0, 0))
                draw = ImageDraw.Draw(img)
                # Draw a simple blue shield and lock
                draw.polygon([(128, 20), (230, 60), (230, 160), (128, 240), (26, 160), (26, 60)], fill="#007AFF")
                draw.rectangle([90, 90, 166, 166], fill="white")
                draw.arc([90, 60, 166, 120], 180, 0, fill="white", width=10)
                img.save(ICON_FILE)
            except Exception as e:
                print(f"Warning: Could not generate icon. {e}")

# --- Core Logic ---

class FaceMonitorThread(QThread):
    """
    Runs face detection in the background. 
    Crucial fix: Releases the camera when not active so other parts of the app can use it.
    """
    trigger_overlay = pyqtSignal(bool) 
    update_ui_state = pyqtSignal(bool)

    def __init__(self, auth_backend):
        super().__init__()
        self.auth = auth_backend
        self.is_monitoring = False
        self.is_running = True
        
        # MediaPipe is faster than face_recognition for simple detection
        self.detector = mp.solutions.face_detection.FaceDetection(min_detection_confidence=0.5)
        self.cap = None

    def toggle_state(self):
        self.is_monitoring = not self.is_monitoring
        self.update_ui_state.emit(self.is_monitoring)

    def run(self):
        while self.is_running:
            # If monitoring is off or nobody is logged in, we don't need the camera.
            # We MUST release it so the Registration screen can access it.
            if not self.is_monitoring or not self.auth.current_user:
                self.trigger_overlay.emit(False)
                
                if self.cap is not None:
                    self.cap.release()
                    self.cap = None
                
                time.sleep(0.5) # Sleep to save CPU
                continue

            # If we are monitoring but camera is closed, open it now
            if self.cap is None:
                self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

            # Standard frame processing
            time.sleep(0.05) # Limit FPS slightly
            ret, frame = self.cap.read()
            if not ret: continue

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.detector.process(rgb_frame)
            
            user_verified = False
            
            if results.detections:
                h, w, _ = frame.shape
                for detection in results.detections:
                    bbox = detection.location_data.relative_bounding_box
                    
                    # Ignore background noise/tiny faces
                    if bbox.width * w > 30:
                        try:
                            # Convert relative coords to absolute
                            top = int(bbox.ymin * h)
                            left = int(bbox.xmin * w)
                            height = int(bbox.height * h)
                            width = int(bbox.width * w)
                            
                            # Clamp to frame
                            top, left = max(0, top), max(0, left)
                            
                            # Check against the logged-in user's face data
                            known_enc = self.auth.get_current_face_encoding()
                            if known_enc is not None:
                                unknown_enc = face_recognition.face_encodings(
                                    rgb_frame, 
                                    [(top, left+width, top+height, left)]
                                )[0]
                                
                                matches = face_recognition.compare_faces([known_enc], unknown_enc, tolerance=0.5)
                                if True in matches:
                                    user_verified = True
                                    break
                        except:
                            # Face detection hiccups happen, just ignore the frame
                            pass
            
            # If we didn't find the user, tell GUI to blackout screen
            self.trigger_overlay.emit(not user_verified)

    def stop(self):
        self.is_running = False
        if self.cap:
            self.cap.release()
        self.wait()

class UserManager:
    """Handles saving/loading users and password hashing."""
    def __init__(self):
        self.users = self._load_from_disk()
        self.current_user = None

    def _load_from_disk(self):
        if not os.path.exists(DATA_FILE): return {}
        try:
            with open(DATA_FILE, 'r') as f: return json.load(f)
        except: return {}

    def _save_to_disk(self):
        with open(DATA_FILE, 'w') as f: json.dump(self.users, f)

    def register(self, username, password, face_encoding):
        if username in self.users: return False, "Username taken."
        
        # Securely hash the password
        hashed = bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt())
        
        self.users[username] = {
            "password": hashed.decode('utf-8'),
            "face_data": face_encoding.tolist() # Numpy arrays aren't JSON serializable
        }
        self._save_to_disk()
        return True, "Success"

    def login(self, username, password):
        if username not in self.users: return False, "User not found."
        
        stored_hash = self.users[username]["password"].encode('utf-8')
        if bcrypt.checkpw(password.encode('utf-8'), stored_hash):
            self.current_user = username
            return True, "Success"
        return False, "Invalid password"

    def get_current_face_encoding(self):
        if self.current_user:
            return np.array(self.users[self.current_user]["face_data"])
        return None

# --- UI Components ---

class ModernInput(QLineEdit):
    def __init__(self, placeholder, is_password=False):
        super().__init__()
        self.setPlaceholderText(placeholder)
        if is_password: self.setEchoMode(QLineEdit.EchoMode.Password)
        self.setFixedHeight(55)
        self.setStyleSheet("""
            QLineEdit {
                background-color: #1a1a1a; border: 1px solid #333;
                border-radius: 8px; color: #e0e0e0; padding: 0 20px;
                font-family: 'Segoe UI'; font-size: 15px;
            }
            QLineEdit:focus { border: 1px solid #007AFF; background-color: #222; }
        """)

class ModernButton(QPushButton):
    def __init__(self, text, variant="primary"):
        super().__init__(text)
        self.setFixedHeight(55)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        if variant == "primary":
            self.setStyleSheet("""
                QPushButton {
                    background-color: #007AFF; color: white; border: none;
                    border-radius: 8px; font-weight: 600; font-size: 15px;
                }
                QPushButton:hover { background-color: #0066CC; }
            """)
        else:
            self.setStyleSheet("""
                QPushButton {
                    background: transparent; color: #888; border: 1px solid #444;
                    border-radius: 8px; font-size: 14px;
                }
                QPushButton:hover { color: white; border-color: #666; }
            """)

class FloatingCard(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet("QFrame { background-color: #111; border: 1px solid #222; border-radius: 16px; }")
        shadow = QGraphicsDropShadowEffect()
        shadow.setBlurRadius(50)
        shadow.setColor(QColor(0,0,0,150))
        shadow.setOffset(0,10)
        self.setGraphicsEffect(shadow)

# --- Main App ---

class PrivacyApp(QMainWindow):
    def __init__(self):
        super().__init__()
        AssetHelper.ensure_icon_exists()
        
        self.auth_manager = UserManager()
        self.monitor_thread = FaceMonitorThread(self.auth_manager)
        
        # Signals
        self.monitor_thread.trigger_overlay.connect(self.handle_overlay)
        self.monitor_thread.update_ui_state.connect(self.sync_button_state)
        
        self.monitor_thread.start()
        
        # The Black Screen Overlay
        self.overlay = QWidget()
        self.overlay.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.Tool)
        self.overlay.setStyleSheet("background-color: black;")
        self.overlay.setGeometry(QApplication.primaryScreen().geometry())
        self.overlay.hide()
        
        self.setup_ui()
        self.setup_hotkeys()

    def setup_ui(self):
        self.setWindowTitle(APP_TITLE)
        self.setWindowIcon(QIcon(ICON_FILE))
        self.showFullScreen()
        
        # Background painting setup (simple dark gradient)
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.layout = QGridLayout(self.central_widget)
        
        self.stack = QStackedWidget()
        self.stack.setStyleSheet("background: transparent;")
        
        self.layout.addWidget(self.stack, 1, 1)
        # Centering spacers
        self.layout.setRowStretch(0, 1); self.layout.setRowStretch(2, 1)
        self.layout.setColumnStretch(0, 1); self.layout.setColumnStretch(2, 1)
        
        self.init_login_page()
        self.init_dashboard_page()
        self.init_bottom_bar()
        self.init_tray()

    def paintEvent(self, event):
        # Draw the cool background
        painter = QPainter(self)
        gradient = QRadialGradient(self.width()/2, self.height()/2, self.width()*0.8)
        gradient.setColorAt(0, QColor(20, 20, 30))
        gradient.setColorAt(1, QColor(5, 5, 5))
        painter.fillRect(self.rect(), QBrush(gradient))

    def init_login_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        card = FloatingCard()
        card.setFixedSize(420, 550)
        cl = QVBoxLayout(card)
        cl.setSpacing(20); cl.setContentsMargins(40,50,40,50)
        
        title = QLabel("Privacy Shutter")
        title.setStyleSheet("color: white; font-size: 26px; font-weight: 700;")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        self.user_input = ModernInput("Username")
        self.pass_input = ModernInput("Password", is_password=True)
        
        btn_login = ModernButton("Sign In")
        btn_login.clicked.connect(self.perform_login)
        
        btn_reg = ModernButton("Register New ID", "secondary")
        btn_reg.clicked.connect(self.perform_registration)
        
        cl.addWidget(title)
        cl.addWidget(QLabel("Identity Verification", styleSheet="color: #666; font-size: 14px; margin-bottom: 20px;", alignment=Qt.AlignmentFlag.AlignCenter))
        cl.addWidget(self.user_input)
        cl.addWidget(self.pass_input)
        cl.addSpacing(10)
        cl.addWidget(btn_login)
        cl.addWidget(btn_reg)
        cl.addStretch()
        
        layout.addWidget(card)
        self.stack.addWidget(page)

    def init_dashboard_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        card = FloatingCard()
        card.setFixedSize(600, 400)
        cl = QVBoxLayout(card)
        cl.setSpacing(25); cl.setContentsMargins(50,50,50,50)
        
        self.lbl_welcome = QLabel("Command Center")
        self.lbl_welcome.setStyleSheet("color: white; font-size: 24px; font-weight: 600;")
        self.lbl_welcome.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        self.lbl_status = QLabel("INACTIVE")
        self.lbl_status.setStyleSheet("color: #666; font-size: 14px; font-weight: 600; letter-spacing: 2px;")
        self.lbl_status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        self.btn_toggle = QPushButton("ACTIVATE PROTECTION")
        self.btn_toggle.setFixedSize(300, 70)
        self.btn_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_toggle.setStyleSheet("QPushButton { background-color: #111; border: 2px solid #333; border-radius: 35px; color: white; font-weight: bold; font-size: 16px; } QPushButton:hover { border-color: #007AFF; color: #007AFF; }")
        self.btn_toggle.clicked.connect(lambda: self.monitor_thread.toggle_state())
        
        btn_logout = ModernButton("Sign Out", "secondary")
        btn_logout.setFixedWidth(150)
        btn_logout.clicked.connect(self.perform_logout)
        
        cl.addWidget(self.lbl_welcome)
        cl.addWidget(self.lbl_status)
        cl.addStretch()
        cl.addWidget(self.btn_toggle, alignment=Qt.AlignmentFlag.AlignCenter)
        cl.addWidget(QLabel("Global Shortcut: Ctrl + Alt + P", styleSheet="color: #666;", alignment=Qt.AlignmentFlag.AlignCenter))
        cl.addStretch()
        cl.addWidget(btn_logout, alignment=Qt.AlignmentFlag.AlignCenter)
        
        layout.addWidget(card)
        self.stack.addWidget(page)

    def init_bottom_bar(self):
        bar = QFrame(self.central_widget)
        bar.setFixedSize(200, 60)
        bar.setStyleSheet("background-color: #111; border: 1px solid #333; border-radius: 30px;")
        layout = QHBoxLayout(bar)
        
        btn_hide = QPushButton("Hide")
        btn_hide.setStyleSheet("border: none; color: #aaa; font-weight: bold; background: transparent;")
        btn_hide.clicked.connect(self.hide)
        
        btn_exit = QPushButton("Exit")
        btn_exit.setStyleSheet("border: none; color: #ff3b30; font-weight: bold; background: transparent;")
        btn_exit.clicked.connect(self.clean_exit)
        
        layout.addWidget(btn_hide)
        layout.addWidget(QLabel("|", styleSheet="color:#333;"))
        layout.addWidget(btn_exit)
        self.layout.addWidget(bar, 2, 1, alignment=Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignHCenter)
        self.layout.setContentsMargins(0,0,0,40)

    # --- Actions ---

    def perform_login(self):
        u, p = self.user_input.text(), self.pass_input.text()
        if self.auth_manager.login(u, p):
            self.lbl_welcome.setText(f"Welcome, {u}")
            self.stack.setCurrentIndex(1)
        else:
            self.shake_anim(self.user_input)

    def perform_registration(self):
        u, p = self.user_input.text(), self.pass_input.text()
        if not u or not p:
            QMessageBox.warning(self, "Missing Info", "Please enter a username and password.")
            return

        # Warning: This would fail in your old code because the background thread held the camera.
        # Now it works because we release the camera in FaceMonitorThread.run()!
        QMessageBox.information(self, "Face Scan", "Look at the camera.\nScanning in 3 seconds...")
        QApplication.processEvents()
        
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        face_enc = None
        start = time.time()
        
        while time.time() - start < 4:
            ret, frame = cap.read()
            if not ret: break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            boxes = face_recognition.face_locations(rgb, model="hog")
            if len(boxes) == 1:
                try:
                    face_enc = face_recognition.face_encodings(rgb, boxes)[0]
                    break
                except: pass
        cap.release()
        
        if face_enc is not None:
            success, msg = self.auth_manager.register(u, p, face_enc)
            if success:
                # Auto-login for better UX
                self.auth_manager.current_user = u
                self.lbl_welcome.setText(f"Welcome, {u}")
                self.stack.setCurrentIndex(1)
                QMessageBox.information(self, "Success", "Profile created. You are now logged in.")
            else:
                QMessageBox.warning(self, "Error", msg)
        else:
            QMessageBox.warning(self, "Scan Failed", "Could not verify face. Please try again.")

    def perform_logout(self):
        self.auth_manager.current_user = None
        # Stop monitoring immediately
        if self.monitor_thread.is_monitoring:
            self.monitor_thread.toggle_state()
        
        self.stack.setCurrentIndex(0)
        self.user_input.clear(); self.pass_input.clear()

    def handle_overlay(self, show):
        if show: self.overlay.showFullScreen()
        else: self.overlay.hide()

    def sync_button_state(self, is_active):
        if is_active:
            self.btn_toggle.setText("DEACTIVATE")
            self.btn_toggle.setStyleSheet("QPushButton { background-color: #ff3b30; border: none; border-radius: 35px; color: white; font-weight: bold; font-size: 16px; } QPushButton:hover { background-color: #d63028; }")
            self.lbl_status.setText("MONITORING ACTIVE")
            self.lbl_status.setStyleSheet("color: #00ff00; font-size: 14px; font-weight: 600; letter-spacing: 2px;")
        else:
            self.btn_toggle.setText("ACTIVATE PROTECTION")
            self.btn_toggle.setStyleSheet("QPushButton { background-color: #111; border: 2px solid #333; border-radius: 35px; color: white; font-weight: bold; font-size: 16px; } QPushButton:hover { border-color: #007AFF; color: #007AFF; }")
            self.lbl_status.setText("INACTIVE")
            self.lbl_status.setStyleSheet("color: #666; font-size: 14px; font-weight: 600; letter-spacing: 2px;")

    def setup_hotkeys(self):
        self.hotkey = keyboard.GlobalHotKeys({'<ctrl>+<alt>+p': self.monitor_thread.toggle_state})
        self.hotkey.start()

    def init_tray(self):
        self.tray = QSystemTrayIcon(self)
        self.tray.setIcon(QIcon(ICON_FILE))
        menu = QMenu()
        menu.addAction("Show Interface", self.showFullScreen)
        menu.addAction("Exit", self.clean_exit)
        self.tray.setContextMenu(menu)
        self.tray.show()

    def clean_exit(self):
        self.monitor_thread.stop()
        self.hotkey.stop()
        QApplication.quit()

    def shake_anim(self, target):
        anim = QPropertyAnimation(target, b"pos")
        anim.setDuration(300); anim.setLoopCount(2)
        anim.setEasingCurve(QEasingCurve.Type.InOutBounce)
        start = target.pos()
        anim.setKeyValueAt(0, start)
        anim.setKeyValueAt(0.2, start + QPoint(-5,0))
        anim.setKeyValueAt(0.4, start + QPoint(5,0))
        anim.setKeyValueAt(1, start)
        anim.start()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = PrivacyApp()
    window.show()
    sys.exit(app.exec())