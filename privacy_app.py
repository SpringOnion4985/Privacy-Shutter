import sys
import os
import json
import time
import cv2
import bcrypt
import numpy as np
import mediapipe as mp
import face_recognition

# GUI stuff
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
    QLabel, QLineEdit, QPushButton, QSystemTrayIcon, QMenu, 
    QMessageBox, QStackedWidget, QGraphicsDropShadowEffect, QFrame,
    QGridLayout
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QPoint, QPropertyAnimation, QEasingCurve
from PyQt6.QtGui import QIcon, QColor, QAction, QPainter, QRadialGradient, QBrush

from pynput import keyboard
from PIL import Image, ImageDraw

# --- Config & Constants ---

# handling the path weirdness with pyinstaller
if getattr(sys, 'frozen', False):
    BASE_DIR = os.path.dirname(sys.executable)
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_FILE = os.path.join(BASE_DIR, "user_profiles.json")
ICON_FILE = os.path.join(BASE_DIR, "shield_icon.png")
APP_TITLE = "Privacy Shutter Enterprise"

# --- Utils ---

class AssetHelper:
    # Just makes a default icon so the app doesn't crash or look ugly if the file is missing
    @staticmethod
    def check_icon():
        if not os.path.exists(ICON_FILE):
            try:
                # generate a simple placeholder
                size = 256
                img = Image.new('RGBA', (size, size), (0, 0, 0, 0))
                draw = ImageDraw.Draw(img)
                
                # blue shield shape
                draw.polygon([(128, 20), (230, 60), (230, 160), (128, 240), (26, 160), (26, 60)], fill="#007AFF")
                # lock body
                draw.rectangle([90, 90, 166, 166], fill="white")
                # lock shackle
                draw.arc([90, 60, 166, 120], 180, 0, fill="white", width=10)
                
                img.save(ICON_FILE)
            except Exception as e:
                print(f"Icon gen failed: {e}") # shouldn't happen but whatever

# --- Backend Logic ---

class FaceMonitorThread(QThread):
    # Signals to talk to the main GUI thread
    trigger_overlay = pyqtSignal(bool) 
    update_ui_state = pyqtSignal(bool)

    def __init__(self, auth_backend):
        super().__init__()
        self.auth = auth_backend
        self.is_monitoring = False
        self.is_running = True
        
        # using mediapipe for detection because it's way lighter on CPU than face_rec
        self.detector = mp.solutions.face_detection.FaceDetection(min_detection_confidence=0.5)
        self.cap = None

    def toggle(self):
        self.is_monitoring = not self.is_monitoring
        self.update_ui_state.emit(self.is_monitoring)

    def run(self):
        while self.is_running:
            # logic: if we aren't monitoring, release the camera so other apps (or our own registration) can use it
            if not self.is_monitoring or not self.auth.current_user:
                self.trigger_overlay.emit(False)
                
                if self.cap:
                    self.cap.release()
                    self.cap = None
                
                time.sleep(0.5) # chill for a bit
                continue

            # start cam if needed
            if self.cap is None:
                self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
                # set res to keep it fast
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

            time.sleep(0.05) # ~20fps cap roughly
            
            ret, frame = self.cap.read()
            if not ret: continue

            # mediapipe needs RGB
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.detector.process(rgb)
            
            user_verified = False
            
            if results.detections:
                h, w, _ = frame.shape
                for detection in results.detections:
                    bbox = detection.location_data.relative_bounding_box
                    
                    # filter out super small faces/noise
                    if bbox.width * w > 30:
                        try:
                            # mapping relative coords to pixels
                            top = int(bbox.ymin * h)
                            left = int(bbox.xmin * w)
                            height = int(bbox.height * h)
                            width = int(bbox.width * w)
                            
                            # sanity check bounds
                            top, left = max(0, top), max(0, left)
                            
                            # now we actually verify the face identity
                            known_enc = self.auth.get_face_data()
                            if known_enc is not None:
                                # get encoding for the detected face area
                                unknown_enc = face_recognition.face_encodings(
                                    rgb, 
                                    [(top, left+width, top+height, left)]
                                )[0]
                                
                                # check match
                                matches = face_recognition.compare_faces([known_enc], unknown_enc, tolerance=0.5)
                                if True in matches:
                                    user_verified = True
                                    break # found them, good enough
                        except:
                            # sometimes face_recognition fails on partial faces, just skip frame
                            pass
            
            # if we didn't find the user, blackout screen
            self.trigger_overlay.emit(not user_verified)

    def stop(self):
        self.is_running = False
        if self.cap:
            self.cap.release()
        self.wait()

class UserManager:
    def __init__(self):
        self.users = self.load_users()
        self.current_user = None

    def load_users(self):
        if not os.path.exists(DATA_FILE): return {}
        try:
            with open(DATA_FILE, 'r') as f: return json.load(f)
        except: return {}

    def save_users(self):
        with open(DATA_FILE, 'w') as f: json.dump(self.users, f)

    def register(self, username, password, face_encoding):
        if username in self.users: 
            return False, "Username taken."
        
        # hash it, security first
        hashed = bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt())
        
        self.users[username] = {
            "password": hashed.decode('utf-8'),
            "face_data": face_encoding.tolist() # need list for json
        }
        self.save_users()
        return True, "Success"

    def login(self, username, password):
        if username not in self.users: 
            return False, "User not found."
        
        stored = self.users[username]["password"].encode('utf-8')
        if bcrypt.checkpw(password.encode('utf-8'), stored):
            self.current_user = username
            return True, "Success"
        return False, "Invalid password"

    def get_face_data(self):
        if self.current_user:
            return np.array(self.users[self.current_user]["face_data"])
        return None

# --- Custom UI Widgets ---

class ModernInput(QLineEdit):
    def __init__(self, placeholder, is_password=False):
        super().__init__()
        self.setPlaceholderText(placeholder)
        if is_password: 
            self.setEchoMode(QLineEdit.EchoMode.Password)
        self.setFixedHeight(55)
        # minimal dark theme styling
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
        
        # add a nice drop shadow
        shadow = QGraphicsDropShadowEffect()
        shadow.setBlurRadius(50)
        shadow.setColor(QColor(0,0,0,150))
        shadow.setOffset(0,10)
        self.setGraphicsEffect(shadow)

# --- Main Window ---

class PrivacyApp(QMainWindow):
    def __init__(self):
        super().__init__()
        AssetHelper.check_icon()
        
        self.auth = UserManager()
        self.thread = FaceMonitorThread(self.auth)
        
        # wire up signals
        self.thread.trigger_overlay.connect(self.toggle_overlay)
        self.thread.update_ui_state.connect(self.update_btn_ui)
        
        self.thread.start()
        
        # The blackout screen
        self.overlay = QWidget()
        self.overlay.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.Tool)
        self.overlay.setStyleSheet("background-color: black;")
        self.overlay.setGeometry(QApplication.primaryScreen().geometry())
        self.overlay.hide()
        
        self.setup_layout()
        self.setup_hotkeys()

    def setup_layout(self):
        self.setWindowTitle(APP_TITLE)
        self.setWindowIcon(QIcon(ICON_FILE))
        self.showFullScreen()
        
        # Using a grid layout to center the main content card
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.layout = QGridLayout(self.central_widget)
        
        self.stack = QStackedWidget()
        self.stack.setStyleSheet("background: transparent;")
        
        self.layout.addWidget(self.stack, 1, 1)
        # spacers to force center alignment
        self.layout.setRowStretch(0, 1); self.layout.setRowStretch(2, 1)
        self.layout.setColumnStretch(0, 1); self.layout.setColumnStretch(2, 1)
        
        self.create_login_ui()
        self.create_dash_ui()
        self.create_bottom_bar()
        self.create_tray()

    def paintEvent(self, event):
        # subtle gradient background
        p = QPainter(self)
        grad = QRadialGradient(self.width()/2, self.height()/2, self.width()*0.8)
        grad.setColorAt(0, QColor(20, 20, 30))
        grad.setColorAt(1, QColor(5, 5, 5))
        p.fillRect(self.rect(), QBrush(grad))

    def create_login_ui(self):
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
        
        self.user_field = ModernInput("Username")
        self.pass_field = ModernInput("Password", is_password=True)
        
        btn_login = ModernButton("Sign In")
        btn_login.clicked.connect(self.handle_login)
        
        btn_reg = ModernButton("Register New ID", "secondary")
        btn_reg.clicked.connect(self.handle_reg)
        
        cl.addWidget(title)
        cl.addWidget(QLabel("Identity Verification", styleSheet="color: #666; font-size: 14px; margin-bottom: 20px;", alignment=Qt.AlignmentFlag.AlignCenter))
        cl.addWidget(self.user_field)
        cl.addWidget(self.pass_field)
        cl.addSpacing(10)
        cl.addWidget(btn_login)
        cl.addWidget(btn_reg)
        cl.addStretch()
        
        layout.addWidget(card)
        self.stack.addWidget(page)

    def create_dash_ui(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        card = FloatingCard()
        card.setFixedSize(600, 400)
        cl = QVBoxLayout(card)
        cl.setSpacing(25); cl.setContentsMargins(50,50,50,50)
        
        self.welcome_txt = QLabel("Command Center")
        self.welcome_txt.setStyleSheet("color: white; font-size: 24px; font-weight: 600;")
        self.welcome_txt.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        self.status_txt = QLabel("INACTIVE")
        self.status_txt.setStyleSheet("color: #666; font-size: 14px; font-weight: 600; letter-spacing: 2px;")
        self.status_txt.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        self.toggle_btn = QPushButton("ACTIVATE PROTECTION")
        self.toggle_btn.setFixedSize(300, 70)
        self.toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        # default dark style
        self.toggle_btn.setStyleSheet("QPushButton { background-color: #111; border: 2px solid #333; border-radius: 35px; color: white; font-weight: bold; font-size: 16px; } QPushButton:hover { border-color: #007AFF; color: #007AFF; }")
        self.toggle_btn.clicked.connect(lambda: self.thread.toggle())
        
        btn_logout = ModernButton("Sign Out", "secondary")
        btn_logout.setFixedWidth(150)
        btn_logout.clicked.connect(self.handle_logout)
        
        cl.addWidget(self.welcome_txt)
        cl.addWidget(self.status_txt)
        cl.addStretch()
        cl.addWidget(self.toggle_btn, alignment=Qt.AlignmentFlag.AlignCenter)
        cl.addWidget(QLabel("Global Shortcut: Ctrl + Alt + P", styleSheet="color: #666;", alignment=Qt.AlignmentFlag.AlignCenter))
        cl.addStretch()
        cl.addWidget(btn_logout, alignment=Qt.AlignmentFlag.AlignCenter)
        
        layout.addWidget(card)
        self.stack.addWidget(page)

    def create_bottom_bar(self):
        bar = QFrame(self.central_widget)
        bar.setFixedSize(200, 60)
        bar.setStyleSheet("background-color: #111; border: 1px solid #333; border-radius: 30px;")
        layout = QHBoxLayout(bar)
        
        btn_hide = QPushButton("Hide")
        btn_hide.setStyleSheet("border: none; color: #aaa; font-weight: bold; background: transparent;")
        btn_hide.clicked.connect(self.hide)
        
        btn_exit = QPushButton("Exit")
        btn_exit.setStyleSheet("border: none; color: #ff3b30; font-weight: bold; background: transparent;")
        btn_exit.clicked.connect(self.quit_app)
        
        layout.addWidget(btn_hide)
        layout.addWidget(QLabel("|", styleSheet="color:#333;"))
        layout.addWidget(btn_exit)
        self.layout.addWidget(bar, 2, 1, alignment=Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignHCenter)
        self.layout.setContentsMargins(0,0,0,40)

    # --- Action Handlers ---

    def handle_login(self):
        u = self.user_field.text()
        p = self.pass_field.text()
        
        if self.auth.login(u, p):
            self.welcome_txt.setText(f"Welcome, {u}")
            self.stack.setCurrentIndex(1)
        else:
            self.shake_anim(self.user_field)

    def handle_reg(self):
        u = self.user_field.text()
        p = self.pass_field.text()
        
        if not u or not p:
            QMessageBox.warning(self, "Missing Info", "Gotta enter a username and password first.")
            return

        # Tell user what's happening
        QMessageBox.information(self, "Face Scan", "Look at the camera.\nScanning in 3 seconds...")
        QApplication.processEvents() # force UI update
        
        # Init local cam for registration
        # Note: monitor thread must release cam for this to work
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        face_enc = None
        start = time.time()
        
        # Try for 4 seconds to get a good read
        while time.time() - start < 4:
            ret, frame = cap.read()
            if not ret: break
            
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # using HOG here because it's more accurate for registration
            boxes = face_recognition.face_locations(rgb, model="hog")
            
            if len(boxes) == 1:
                try:
                    face_enc = face_recognition.face_encodings(rgb, boxes)[0]
                    break
                except: pass
        
        cap.release()
        
        if face_enc is not None:
            success, msg = self.auth.register(u, p, face_enc)
            if success:
                # log them in immediately
                self.auth.current_user = u
                self.welcome_txt.setText(f"Welcome, {u}")
                self.stack.setCurrentIndex(1)
                QMessageBox.information(self, "Success", "Profile created. You are now logged in.")
            else:
                QMessageBox.warning(self, "Error", msg)
        else:
            QMessageBox.warning(self, "Scan Failed", "Couldn't verify face. Check lighting and try again.")

    def handle_logout(self):
        self.auth.current_user = None
        
        # Kill monitoring if active
        if self.thread.is_monitoring:
            self.thread.toggle()
        
        self.stack.setCurrentIndex(0)
        self.user_field.clear()
        self.pass_field.clear()

    def toggle_overlay(self, show):
        if show: self.overlay.showFullScreen()
        else: self.overlay.hide()

    def update_btn_ui(self, is_active):
        if is_active:
            self.toggle_btn.setText("DEACTIVATE")
            self.toggle_btn.setStyleSheet("QPushButton { background-color: #ff3b30; border: none; border-radius: 35px; color: white; font-weight: bold; font-size: 16px; } QPushButton:hover { background-color: #d63028; }")
            self.status_txt.setText("MONITORING ACTIVE")
            self.status_txt.setStyleSheet("color: #00ff00; font-size: 14px; font-weight: 600; letter-spacing: 2px;")
        else:
            self.toggle_btn.setText("ACTIVATE PROTECTION")
            self.toggle_btn.setStyleSheet("QPushButton { background-color: #111; border: 2px solid #333; border-radius: 35px; color: white; font-weight: bold; font-size: 16px; } QPushButton:hover { border-color: #007AFF; color: #007AFF; }")
            self.status_txt.setText("INACTIVE")
            self.status_txt.setStyleSheet("color: #666; font-size: 14px; font-weight: 600; letter-spacing: 2px;")

    def setup_hotkeys(self):
        # Global hotkey listener
        self.hotkey = keyboard.GlobalHotKeys({'<ctrl>+<alt>+p': self.thread.toggle})
        self.hotkey.start()

    def create_tray(self):
        self.tray = QSystemTrayIcon(self)
        self.tray.setIcon(QIcon(ICON_FILE))
        
        menu = QMenu()
        menu.addAction("Show Interface", self.showFullScreen)
        menu.addAction("Exit", self.quit_app)
        
        self.tray.setContextMenu(menu)
        self.tray.show()

    def quit_app(self):
        self.thread.stop()
        self.hotkey.stop()
        QApplication.quit()

    def shake_anim(self, target):
        anim = QPropertyAnimation(target, b"pos")
        anim.setDuration(300)
        anim.setLoopCount(2)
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