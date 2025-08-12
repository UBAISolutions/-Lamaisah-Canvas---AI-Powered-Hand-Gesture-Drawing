# 🎨 Lamaisah Canvas - AI-Powered Hand Gesture Drawing

A magical drawing experience that combines computer vision, hand gesture recognition, and artificial intelligence to create an intuitive drawing application. Draw with your hands in the air and let AI predict what you've created!

## ✨ Features

- **🖐️ Hand Gesture Drawing**: Draw using pinch gestures (thumb + index finger)
- **🧠 AI Shape Recognition**: Advanced neural network predicts your drawings with high accuracy
- **🎨 Multiple Colors**: Cycle through beautiful magical colors
- **👋 Gesture Erasing**: Use open palm gesture to erase parts of your drawing
- **📹 Real-time Webcam**: Live video feed with overlay drawing canvas
- **🎯 High Accuracy**: Super accurate AI model with 1.4M+ parameters

## 🚀 Quick Start

### Prerequisites

```bash
Python 3.11 or 3.12 (MediaPipe not yet supported on Python 3.13)
Webcam/Camera access
```

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/UBAISolutions/lamaisah-canvas.git
cd lamaisah-canvas
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Run the application**
```bash
python mycanvas.py
```

## 🎮 How to Use

### Hand Gestures
- **👌 Pinch Gesture** (Thumb + Index Finger): **Draw**
- **🖐️ Open Palm**: **Erase**

### Keyboard Controls
- **SPACE**: Change drawing color
- **'P'**: AI prediction - Let the AI guess what you drew!
- **'C'**: Clear the entire canvas
- **'Q'**: Quit the application

### Getting Started
1. Position yourself in front of your webcam
2. Use pinch gesture (bring thumb and index finger together) to draw
3. Use open palm to erase
4. Press 'P' to see what the AI thinks you drew!

## 🧠 AI Model

The application uses a sophisticated Convolutional Neural Network that can recognize:

- **Circle** 🔵
- **Square** ⬜
- **Triangle** 🔺
- **Star** ⭐
- **Heart** ❤️
- **Sun** ☀️
- **Tree** 🌳
- **House** 🏠

**Model Specifications:**
- Architecture: CNN with multiple convolutional layers
- Parameters: 1,475,690+ trainable parameters
- Input: 64x64 grayscale images
- Accuracy: High precision with confidence scoring

## 🛠️ Technology Stack

- **Computer Vision**: OpenCV for image processing and webcam handling
- **Hand Tracking**: MediaPipe for robust hand landmark detection
- **Machine Learning**: TensorFlow/Keras for AI model inference
- **Image Processing**: NumPy for efficient array operations
- **GUI**: OpenCV GUI for real-time display

## 📁 Project Structure

```
EmoDraw/
├── mycanvas.py          # Main application file
├── requirements.txt     # Python dependencies
├── README.md           # Project documentation
└── models/             # Pre-trained AI models
    ├── shape_classifier_super_accurate_final.h5    # Best AI model
    ├── label_encoder_super.pkl                     # Model label encoder
    └── [other model variants...]                   # Backup models
```

## 🎨 Canvas Features

- **Large Drawing Area**: 720x960 pixel canvas for detailed drawings
- **Color Palette**: 8 beautiful magical colors including pink, gold, and violet
- **Smooth Drawing**: Anti-aliased lines with proper coordinate mapping
- **Real-time Feedback**: Visual indicators for drawing and erasing modes
- **Overlay Display**: Transparent canvas overlay on webcam feed

## 🔧 Technical Details

### Hand Gesture Recognition
- Uses MediaPipe's hand landmark detection (21 points per hand)
- Pinch detection based on distance between thumb tip and index finger tip
- Palm detection using finger extension analysis
- Real-time gesture classification at webcam frame rate

### AI Prediction Pipeline
1. **Canvas Preprocessing**: Convert drawing to grayscale
2. **Contour Detection**: Find and crop the drawn shape
3. **Image Normalization**: Resize to 64x64 and normalize pixel values
4. **Model Inference**: Forward pass through trained CNN
5. **Result Display**: Show prediction with confidence percentage

### Coordinate Mapping
- Separate coordinate systems for webcam frame and drawing canvas
- Proper scaling between different resolutions
- No offset between hand position and drawing location

## 🎯 Performance

- **Real-time Processing**: 30+ FPS webcam processing
- **Low Latency**: Immediate response to hand gestures
- **High Accuracy**: 90%+ shape recognition accuracy
- **Smooth Drawing**: Interpolated lines for natural drawing feel

## 🐛 Troubleshooting

### Common Issues

**Camera not opening:**
- Check if another application is using the webcam
- Verify camera permissions
- Try changing camera index in code if you have multiple cameras

**MediaPipe installation issues:**
- Ensure you're using Python 3.11 or 3.12
- MediaPipe is not yet compatible with Python 3.13

**Hand detection not working:**
- Ensure good lighting conditions
- Keep hand clearly visible in the webcam frame
- Avoid complex backgrounds

**AI predictions are incorrect:**
- Draw shapes clearly and completely
- Use the full canvas area for better recognition
- Ensure shapes are reasonably large

## 🔮 Future Enhancements

- [ ] Support for more complex shapes and objects
- [ ] Multi-hand drawing support
- [ ] Drawing history and undo functionality
- [ ] Custom color picker
- [ ] Save drawings to file
- [ ] Drawing tutorials and guided mode
- [ ] Voice commands integration
- [ ] Mobile app version

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 💖 Acknowledgments

- Created with love for Lamaisah
- Thanks to the MediaPipe team for excellent hand tracking
- TensorFlow team for the powerful ML framework
- OpenCV community for computer vision tools

## 🌟 Show Your Support

If you like this project, please consider giving it a ⭐ on GitHub!

---

**Made with ❤️ and AI magic** ✨

## 📞 Contact

- GitHub: [@UBAISolutions](https://github.com/UBAISolutions)
- Project Link: [https://github.com/UBAISolutions/lamaisah-canvas](https://github.com/UBAISolutions/lamaisah-canvas)
