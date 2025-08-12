#!/usr/bin/env python3
"""
Quick setup script for Lamaisah Canvas
"""

import subprocess
import sys
import os

def install_requirements():
    """Install required packages"""
    print("🚀 Installing required packages...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ All packages installed successfully!")
        return True
    except subprocess.CalledProcessError:
        print("❌ Failed to install packages")
        return False

def check_camera():
    """Check if camera is available"""
    print("📹 Checking camera availability...")
    try:
        import cv2
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            print("✅ Camera is available!")
            cap.release()
            return True
        else:
            print("❌ Camera not found")
            return False
    except ImportError:
        print("❌ OpenCV not installed")
        return False

def main():
    print("🎨 Lamaisah Canvas Setup")
    print("=" * 40)
    
    # Check Python version
    if sys.version_info < (3, 11):
        print("❌ Python 3.11+ required")
        return
    
    if sys.version_info >= (3, 13):
        print("⚠️  Warning: MediaPipe may not work with Python 3.13")
        print("   Recommended: Python 3.11 or 3.12")
    
    # Install requirements
    if not install_requirements():
        return
    
    # Check camera
    check_camera()
    
    print("\n🎉 Setup complete!")
    print("\nTo run the application:")
    print("python mycanvas.py")

if __name__ == "__main__":
    main()
