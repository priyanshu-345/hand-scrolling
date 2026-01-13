# Hand Gesture Alphabet Controller

A complete Python project for controlling all alphabets (A-Z) using hand gestures. This project uses MediaPipe for real-time hand tracking and recognizes American Sign Language (ASL) alphabet signs.

## Features

- ✅ Real-time hand gesture recognition for all 26 letters (A-Z)
- ✅ Visual feedback with hand skeleton overlay
- ✅ Text accumulation from detected gestures
- ✅ Alphabet reference guide displayed on screen
- ✅ Save detected text to file
- ✅ Clear text functionality
- ✅ Beginner-friendly code with extensive comments

## Requirements

- Python 3.7 or higher
- Webcam/Camera
- Windows/Mac/Linux

## Installation

1. **Clone or download this project**

2. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

   Or install manually:
   ```bash
   pip install opencv-python mediapipe numpy
   ```

## Usage

1. **Run the program:**
   ```bash
   python hand_gesture_alphabet.py
   ```

2. **Show your hand to the camera:**
   - Make alphabet gestures (A-Z) using American Sign Language
   - The detected letter will appear on screen
   - Your text will accumulate at the bottom

3. **Controls:**
   - **'q'** - Quit the program
   - **'c'** - Clear the current text
   - **'s'** - Save text to a file

## Gesture Guide

The program recognizes standard ASL alphabet signs:

- **A**: Fist (all fingers closed)
- **B**: All fingers extended, thumb in
- **C**: Curved hand (thumb and index form C)
- **D**: Only index finger extended
- **E**: All fingers down, thumb across
- **F**: Thumb and index touching, others extended
- **G**: Thumb extended, index pointing (gun shape)
- **H**: Index and middle fingers extended together
- **I**: Only pinky extended
- **J**: Pinky extended with curve
- **K**: Index and middle extended, spread apart
- **L**: Thumb and index at 90 degrees
- **M**: Three fingers down, thumb tucked
- **N**: Similar to M
- **O**: Thumb and fingers form circle
- **P**: Thumb and index touching, middle extended
- **Q**: Thumb and index extended, touching
- **R**: Middle finger crossed over index
- **S**: Fist with thumb over fingers
- **T**: Thumb tucked under index
- **U**: Index and middle extended together
- **V**: Index and middle extended, spread (peace sign)
- **W**: Three fingers extended (index, middle, ring)
- **X**: Index finger bent
- **Y**: Thumb and pinky extended
- **Z**: Index finger extended (drawing Z motion)

## Tips for Best Results

1. **Lighting**: Ensure good lighting so your hand is clearly visible
2. **Background**: Use a plain background for better detection
3. **Distance**: Keep your hand about 1-2 feet from the camera
4. **Stability**: Hold gestures steady for 0.5 seconds for detection
5. **One hand**: The program works best with one hand at a time

## Troubleshooting

### Camera not opening
- Make sure your camera is connected and not being used by another program
- Try changing the camera index in the code (change `cv2.VideoCapture(0)` to `cv2.VideoCapture(1)`)

### Gestures not detected
- Ensure your hand is fully visible in the frame
- Check lighting conditions
- Try adjusting `min_detection_confidence` in the code (line with `mp_hands.Hands`)

### Performance issues
- Lower the camera resolution in the code
- Reduce `model_complexity` from 1 to 0

## Project Structure

```
hand-gesture-alphabet/
│
├── hand_gesture_alphabet.py  # Main application file
├── requirements.txt          # Python dependencies
└── README.md                # This file
```

## Code Overview

The project consists of several key functions:

- `count_fingers_up()` - Counts extended fingers
- `recognize_alphabet_gesture()` - Maps hand shape to letter
- `draw_gesture_info()` - Displays detected letter
- `draw_alphabet_reference()` - Shows alphabet guide
- `main()` - Main application loop

## Future Enhancements

Possible improvements:
- Support for numbers (0-9)
- Two-hand gestures
- Gesture training mode
- Better accuracy with machine learning
- Word prediction
- Voice output

## License

This project is open source and available for educational purposes.

## Credits

Built using:
- **MediaPipe** by Google for hand tracking
- **OpenCV** for computer vision
- **NumPy** for numerical operations

## Support

For issues or questions, please check:
1. MediaPipe documentation: https://google.github.io/mediapipe/
2. OpenCV documentation: https://docs.opencv.org/

---

**Enjoy controlling alphabets with hand gestures!** 🖐️✨

