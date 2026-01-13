"""
Hand Gesture Alphabet Controller
=================================
A complete Python project for controlling all alphabets (A-Z) using hand gestures.
Uses MediaPipe for hand tracking and recognizes ASL (American Sign Language) alphabet signs.

Requirements:
- Python 3.7+
- Webcam/Camera
- MediaPipe library

Run: python hand_gesture_alphabet.py
"""

import cv2
import numpy as np
from collections import deque
import time
from typing import List, Tuple, Optional
import math

# Initialize MediaPipe Hands
import mediapipe as mp
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# ============================ GESTURE RECOGNITION FUNCTIONS ============================ #

def count_fingers_up(landmarks: List) -> int:
    """
    Count how many fingers are extended (up).
    
    MediaPipe hand landmarks:
    - Thumb: 4
    - Index: 8
    - Middle: 12
    - Ring: 16
    - Pinky: 20
    
    Returns: Number of fingers up (0-5)
    """
    fingers = []
    
    # Thumb (check x-coordinate for right hand)
    if landmarks[4].x > landmarks[3].x:  # Thumb tip is to the right
        fingers.append(1)
    else:
        fingers.append(0)
    
    # Other fingers (check y-coordinate)
    finger_tips = [8, 12, 16, 20]  # Index, Middle, Ring, Pinky
    finger_pips = [6, 10, 14, 18]  # PIP joints
    
    for tip, pip in zip(finger_tips, finger_pips):
        if landmarks[tip].y < landmarks[pip].y:  # Tip is above PIP
            fingers.append(1)
        else:
            fingers.append(0)
    
    return sum(fingers)


def get_hand_landmarks(image, hands) -> Optional[List]:
    """
    Extract hand landmarks from the image.
    
    Returns: List of landmark objects or None if no hand detected
    """
    results = hands.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    
    if results.multi_hand_landmarks:
        return results.multi_hand_landmarks[0].landmark
    return None


def recognize_alphabet_gesture(landmarks: List) -> str:
    """
    Recognize alphabet letter (A-Z) based on hand gesture.
    Uses finger count and hand shape patterns.
    
    Returns: Detected letter (A-Z) or '?' if unknown
    """
    fingers_up = count_fingers_up(landmarks)
    
    # Get key landmark positions
    thumb_tip = landmarks[4]
    index_tip = landmarks[8]
    middle_tip = landmarks[12]
    ring_tip = landmarks[16]
    pinky_tip = landmarks[20]
    
    thumb_ip = landmarks[3]
    index_pip = landmarks[6]
    middle_pip = landmarks[10]
    ring_pip = landmarks[14]
    pinky_pip = landmarks[18]
    
    # Calculate distances between fingertips
    def distance(p1, p2):
        return np.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)
    
    # A: Fist (0 fingers up)
    if fingers_up == 0:
        return 'A'
    
    # B: All fingers extended, thumb in (4 fingers)
    if fingers_up == 4 and thumb_tip.x < thumb_ip.x:
        return 'B'
    
    # C: Curved hand (thumb and index form C shape)
    if fingers_up >= 1:
        thumb_index_dist = distance(thumb_tip, index_tip)
        if 0.05 < thumb_index_dist < 0.15 and index_tip.y > landmarks[5].y:
            return 'C'
    
    # D: Only index finger up
    if fingers_up == 1 and index_tip.y < index_pip.y:
        if middle_tip.y > middle_pip.y and ring_tip.y > ring_pip.y and pinky_tip.y > pinky_pip.y:
            return 'D'
    
    # E: All fingers down, thumb across
    if fingers_up == 0 and thumb_tip.x < landmarks[2].x:
        return 'E'
    
    # F: Thumb and index touching, others extended
    if fingers_up == 3:
        thumb_index_dist = distance(thumb_tip, index_tip)
        if thumb_index_dist < 0.05:
            return 'F'
    
    # G: Thumb extended, index pointing (gun shape)
    if fingers_up == 2:
        if thumb_tip.x > thumb_ip.x and index_tip.y < index_pip.y:
            if middle_tip.y > middle_pip.y:
                return 'G'
    
    # H: Index and middle fingers extended together
    if fingers_up == 2:
        if index_tip.y < index_pip.y and middle_tip.y < middle_pip.y:
            index_middle_dist = distance(index_tip, middle_tip)
            if index_middle_dist < 0.03:
                return 'H'
    
    # I: Only pinky up
    if fingers_up == 1:
        if pinky_tip.y < pinky_pip.y and index_tip.y > index_pip.y:
            return 'I'
    
    # J: Pinky extended, moving (drawing J motion)
    # For static detection, we'll use pinky up with slight curve
    if fingers_up == 1:
        if pinky_tip.y < pinky_pip.y and pinky_tip.x < landmarks[17].x:
            return 'J'
    
    # K: Index and middle extended, spread apart
    if fingers_up == 2:
        if index_tip.y < index_pip.y and middle_tip.y < middle_pip.y:
            index_middle_dist = distance(index_tip, middle_tip)
            if index_middle_dist > 0.05:
                return 'K'
    
    # L: Thumb and index extended at 90 degrees
    if fingers_up == 2:
        if thumb_tip.x > thumb_ip.x and index_tip.y < index_pip.y:
            if middle_tip.y > middle_pip.y:
                return 'L'
    
    # M: Three fingers down, thumb tucked
    if fingers_up == 0:
        if thumb_tip.x < thumb_ip.x and middle_tip.y > middle_pip.y:
            return 'M'
    
    # N: Similar to M but index and middle together
    if fingers_up == 0:
        if thumb_tip.x < thumb_ip.x:
            index_middle_dist = distance(index_tip, middle_tip)
            if index_middle_dist < 0.03:
                return 'N'
    
    # O: Thumb and fingers form circle
    if fingers_up >= 1:
        thumb_index_dist = distance(thumb_tip, index_tip)
        thumb_middle_dist = distance(thumb_tip, middle_tip)
        if thumb_index_dist < 0.05 and thumb_middle_dist < 0.08:
            return 'O'
    
    # P: Thumb and index touching, middle extended
    if fingers_up == 1:
        thumb_index_dist = distance(thumb_tip, index_tip)
        if thumb_index_dist < 0.05 and middle_tip.y < middle_pip.y:
            return 'P'
    
    # Q: Thumb and index extended, touching
    if fingers_up == 2:
        thumb_index_dist = distance(thumb_tip, index_tip)
        if thumb_index_dist < 0.03:
            return 'Q'
    
    # R: Middle finger crossed over index
    if fingers_up == 2:
        if index_tip.y < index_pip.y and middle_tip.y < middle_pip.y:
            if middle_tip.x < index_tip.x:  # Crossed
                return 'R'
    
    # S: Fist with thumb over fingers
    if fingers_up == 0:
        if thumb_tip.y > thumb_ip.y:
            return 'S'
    
    # T: Thumb tucked under index finger
    if fingers_up == 0:
        if thumb_tip.x < thumb_ip.x and index_tip.y < landmarks[5].y:
            return 'T'
    
    # U: Index and middle extended together
    if fingers_up == 2:
        if index_tip.y < index_pip.y and middle_tip.y < middle_pip.y:
            index_middle_dist = distance(index_tip, middle_tip)
            if 0.02 < index_middle_dist < 0.05:
                return 'U'
    
    # V: Index and middle extended, spread (peace sign)
    if fingers_up == 2:
        if index_tip.y < index_pip.y and middle_tip.y < middle_pip.y:
            index_middle_dist = distance(index_tip, middle_tip)
            if index_middle_dist > 0.05:
                return 'V'
    
    # W: Three fingers extended (index, middle, ring)
    if fingers_up == 3:
        if index_tip.y < index_pip.y and middle_tip.y < middle_pip.y and ring_tip.y < ring_pip.y:
            return 'W'
    
    # X: Index finger bent
    if fingers_up == 0:
        if index_tip.y > index_pip.y and index_tip.x < index_pip.x:
            return 'X'
    
    # Y: Thumb and pinky extended
    if fingers_up == 2:
        if thumb_tip.x > thumb_ip.x and pinky_tip.y < pinky_pip.y:
            if index_tip.y > index_pip.y and middle_tip.y > middle_pip.y:
                return 'Y'
    
    # Z: Index finger drawing Z shape (hard to detect statically, use index extended)
    if fingers_up == 1:
        if index_tip.y < index_pip.y:
            return 'Z'
    
    # Default: return based on finger count if no specific match
    finger_map = {1: 'D', 2: 'V', 3: 'W', 4: 'B', 5: 'B'}
    return finger_map.get(fingers_up, '?')


# ============================ HAND POSITION & ROTATION FUNCTIONS ============================ #

def get_hand_center(landmarks: List, image_width: int, image_height: int) -> Tuple[int, int]:
    """
    Calculate the center position of the hand (using wrist).
    
    Returns: (x, y) coordinates in pixels
    """
    wrist = landmarks[0]  # Wrist landmark
    x = int(wrist.x * image_width)
    y = int(wrist.y * image_height)
    return (x, y)


def get_hand_rotation(landmarks: List) -> float:
    """
    Calculate hand rotation angle based on finger direction.
    Uses wrist to middle finger direction.
    
    Returns: Rotation angle in radians
    """
    wrist = landmarks[0]
    middle_finger_mcp = landmarks[9]  # Middle finger MCP
    
    # Calculate angle from wrist to middle finger
    dx = middle_finger_mcp.x - wrist.x
    dy = middle_finger_mcp.y - wrist.y
    
    # Calculate angle in radians
    angle = math.atan2(dy, dx)
    
    return angle


def get_pointing_direction(landmarks: List) -> Tuple[float, float]:
    """
    Get the direction the index finger is pointing.
    
    Returns: (dx, dy) normalized direction vector
    """
    index_tip = landmarks[8]
    index_pip = landmarks[6]
    
    dx = index_tip.x - index_pip.x
    dy = index_tip.y - index_pip.y
    
    # Normalize
    length = math.sqrt(dx*dx + dy*dy)
    if length > 0:
        dx /= length
        dy /= length
    
    return (dx, dy)


# ============================ CIRCULAR ALPHABET DISPLAY FUNCTIONS ============================ #

def create_transparent_overlay(image, alpha: float = 0.3):
    """
    Create a transparent overlay layer for beautiful effects.
    """
    overlay = image.copy()
    return overlay, alpha


def draw_glow_circle(image, center: Tuple[int, int], radius: int, color: Tuple[int, int, int], 
                     glow_radius: int = 10, alpha: float = 0.3):
    """
    Draw a circle with glow effect using multiple layers.
    """
    overlay = image.copy()
    cx, cy = center
    
    # Draw multiple circles for glow effect
    for r in range(glow_radius, 0, -2):
        intensity = alpha * (1 - r / glow_radius)
        cv2.circle(overlay, (cx, cy), radius + r, color, -1)
    
    cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)
    # Draw main circle border
    cv2.circle(image, (cx, cy), radius, color, 2)


def draw_gradient_circle(image, center: Tuple[int, int], radius: int, 
                          inner_color: Tuple[int, int, int], 
                          outer_color: Tuple[int, int, int], alpha: float = 0.2):
    """
    Draw a circle with gradient effect.
    """
    overlay = image.copy()
    cx, cy = center
    
    # Draw gradient by drawing multiple circles
    for r in range(radius, 0, -5):
        ratio = r / radius
        color = tuple(int(inner_color[i] * (1 - ratio) + outer_color[i] * ratio) for i in range(3))
        cv2.circle(overlay, (cx, cy), r, color, -1)
    
    cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)


def draw_rotating_alphabet_circle(image, hand_center: Optional[Tuple[int, int]], 
                                   rotation_angle: float, 
                                   pointing_direction: Tuple[float, float],
                                   radius: int = 100,
                                   circle_center: Optional[Tuple[int, int]] = None) -> Optional[str]:
    """
    Draw all 26 letters in a stable, transparent, beautiful rotating circle.
    Circle rotates based on hand rotation. Letter at top position is selected.
    Simply rotate your hand to select letters!
    
    Returns: Selected letter (letter at top position)
    """
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    h, w = image.shape[:2]
    
    # Use fixed center position (center of screen) if not provided
    if circle_center is None:
        cx, cy = w // 2, h // 2
    else:
        cx, cy = circle_center
    
    # Calculate angle per letter
    angle_step = 2 * math.pi / 26
    
    # Select letter at top position (0 degrees / -90 from start)
    # Normalize rotation angle to 0-2π
    normalized_angle = rotation_angle % (2 * math.pi)
    if normalized_angle < 0:
        normalized_angle += 2 * math.pi
    
    # Top position is at -π/2 (or 3π/2)
    top_angle = 3 * math.pi / 2  # Top of circle
    
    # Find which letter is closest to top position
    selected_letter = None
    min_angle_diff = float('inf')
    
    for i, letter in enumerate(alphabet):
        base_angle = i * angle_step - math.pi / 2  # Start A at top
        letter_angle = (base_angle + rotation_angle) % (2 * math.pi)
        if letter_angle < 0:
            letter_angle += 2 * math.pi
        
        # Calculate angle difference from top
        angle_diff = abs(letter_angle - top_angle)
        # Handle wrap-around
        angle_diff = min(angle_diff, 2 * math.pi - angle_diff)
        
        if angle_diff < min_angle_diff:
            min_angle_diff = angle_diff
            selected_letter = letter
    
    # Create transparent overlay for background
    overlay = image.copy()
    
    # Draw beautiful transparent gradient circle background (smaller for reduced size)
    draw_gradient_circle(overlay, (cx, cy), radius + 25, 
                        (100, 50, 200), (20, 20, 50), alpha=0.25)
    
    # Draw outer glow ring (reduced size)
    draw_glow_circle(overlay, (cx, cy), radius + 20, (150, 100, 255), glow_radius=10, alpha=0.2)
    
    # Draw inner transparent circle
    cv2.circle(overlay, (cx, cy), radius + 20, (30, 30, 60), -1)
    cv2.addWeighted(overlay, 0.3, image, 0.7, 0, image)
    
    # Draw decorative outer rings (reduced size)
    for r_offset in [20, 25]:
        cv2.circle(image, (cx, cy), radius + r_offset, (150, 100, 255), 2)
    
    # Draw inner ring with pulsing effect
    pulse = int(3 * math.sin(time.time() * 3))
    cv2.circle(image, (cx, cy), radius - 8 + pulse, (100, 200, 255), 1)
    
    # Draw top indicator arrow (points upward to show selected position)
    arrow_start_y = cy - radius - 10
    arrow_end_y = cy - radius - 35
    cv2.arrowedLine(image, (cx, arrow_start_y), (cx, arrow_end_y), 
                   (0, 255, 200), 5, tipLength=0.4)
    # Draw small circle at top indicator
    cv2.circle(image, (cx, arrow_end_y), 5, (0, 255, 200), -1)
    
    # Draw letters in circle with beautiful effects
    for i, letter in enumerate(alphabet):
        # Calculate base angle for this letter (A starts at top)
        base_angle = i * angle_step - math.pi / 2  # Start A at top (-90 degrees)
        
        # Apply rotation
        letter_angle = base_angle + rotation_angle
        
        # Calculate position
        letter_x = int(cx + radius * math.cos(letter_angle))
        letter_y = int(cy + radius * math.sin(letter_angle))
        
        # Determine if this letter is selected (at top position)
        is_selected = (selected_letter == letter)
        
        # Single color for all letters (white/cyan)
        if is_selected:
            color = (0, 255, 200)  # Bright cyan for selected
            font_scale = 1.3
            thickness = 3
        else:
            # All letters same color - bright white/cyan
            color = (200, 200, 255)  # Light cyan-white for all letters
            font_scale = 0.85
            thickness = 2
        
        # Get text size for centering
        font = cv2.FONT_HERSHEY_SIMPLEX
        text_size = cv2.getTextSize(letter, font, font_scale, thickness)[0]
        text_x = letter_x - text_size[0] // 2
        text_y = letter_y + text_size[1] // 2
        
        # Draw shadow/glow for letters
        if is_selected:
            # Draw glow effect
            for offset in [(2, 2), (-2, -2), (2, -2), (-2, 2)]:
                cv2.putText(image, letter, (text_x + offset[0], text_y + offset[1]), 
                           font, font_scale, (0, 100, 50), thickness + 2, cv2.LINE_AA)
        
        # Draw letter
        cv2.putText(image, letter, (text_x, text_y), 
                   font, font_scale, color, thickness, cv2.LINE_AA)
        
        # Draw beautiful effects for selected letter
        if is_selected:
            # Draw animated glow circle (smaller for reduced circle)
            pulse_size = int(15 + 8 * math.sin(time.time() * 5))
            cv2.circle(image, (letter_x, letter_y), pulse_size, (0, 255, 200), 2)
            cv2.circle(image, (letter_x, letter_y), pulse_size - 4, (0, 255, 255), 1)
            
            # Draw connecting line with gradient
            overlay_line = image.copy()
            cv2.line(overlay_line, (cx, cy), (letter_x, letter_y), (0, 255, 200), 2)
            cv2.addWeighted(overlay_line, 0.6, image, 0.4, 0, image)
            
            # Draw particles/sparks effect (reduced)
            for angle in range(0, 360, 45):
                spark_x = int(letter_x + pulse_size * math.cos(math.radians(angle)))
                spark_y = int(letter_y + pulse_size * math.sin(math.radians(angle)))
                cv2.circle(image, (spark_x, spark_y), 2, (0, 255, 255), -1)
    
    # Draw beautiful center point with glow
    center_glow = int(8 + 3 * math.sin(time.time() * 4))
    cv2.circle(image, (cx, cy), center_glow, (255, 200, 100), -1)
    cv2.circle(image, (cx, cy), center_glow + 3, (255, 150, 50), 2)
    
    return selected_letter


def draw_gesture_info(image, letter: str, confidence: float = 1.0):
    """
    Draw detected letter and information on the image.
    """
    # Create overlay for text
    overlay = image.copy()
    
    # Draw semi-transparent rectangle
    cv2.rectangle(overlay, (10, 10), (350, 100), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, image, 0.3, 0, image)
    
    # Draw detected letter (large)
    font = cv2.FONT_HERSHEY_SIMPLEX
    if letter and letter != "No Hand":
        status_text = f"Selected: {letter}"
        color = (0, 255, 200)
    else:
        status_text = "Rotate hand to select letter"
        color = (200, 200, 255)
    
    cv2.putText(image, status_text, (20, 50), 
                font, 1.3, color, 2, cv2.LINE_AA)
    
    # Draw instructions
    cv2.putText(image, "Rotate hand to spin circle", (20, 75), 
                font, 0.6, (200, 200, 255), 1, cv2.LINE_AA)
    cv2.putText(image, "Letter at top arrow is selected", (20, 95), 
                font, 0.6, (200, 200, 255), 1, cv2.LINE_AA)


# ============================ MAIN APPLICATION ============================ #

def main():
    """
    Main function to run the hand gesture alphabet controller.
    """
    print("=" * 60)
    print(" Hand Gesture Alphabet Controller - Rotate & Write ")
    print("=" * 60)
    print("\nInstructions:")
    print("- Show your hand to the camera")
    print("- Rotate your hand to spin the alphabet circle")
    print("- Letter at the TOP arrow is automatically selected")
    print("- Selected letters are added to your text immediately")
    print("- Simply rotate to write your name!")
    print("- Press 'q' to quit")
    print("- Press 'c' to clear text")
    print("- Press 's' to save text to file")
    print("\nStarting camera...")
    
    # Initialize camera
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open camera!")
        return
    
    # Set camera resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    # Initialize MediaPipe Hands
    with mp_hands.Hands(
        model_complexity=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5,
        max_num_hands=1
    ) as hands:
        
        # Text buffer to store detected letters
        detected_text = deque(maxlen=100)  # Store last 100 letters
        current_text = ""
        last_letter_time = time.time()
        letter_cooldown = 0.3  # Small cooldown to prevent rapid duplicates
        last_selected_letter = None
        
        print("\nCamera started! Show your hand gestures...\n")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame!")
                break
            
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Get hand landmarks
            landmarks = get_hand_landmarks(frame, hands)
            
            # Draw hand landmarks if detected
            results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Draw hand skeleton
                    mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        mp_drawing_styles.get_default_hand_landmarks_style(),
                        mp_drawing_styles.get_default_hand_connections_style()
                    )
                    
                    # Get hand center position (for pointing detection)
                    hand_center = get_hand_center(hand_landmarks.landmark, 
                                                  frame.shape[1], frame.shape[0])
                    
                    # Get hand rotation angle
                    rotation_angle = get_hand_rotation(hand_landmarks.landmark)
                    
                    # Draw rotating alphabet circle (fixed at screen center)
                    # Circle center is fixed at screen center, not following hand
                    circle_center = (frame.shape[1] // 2, frame.shape[0] // 2)
                    # Pointing direction not needed for rotation-based selection
                    pointing_direction = (0, 0)
                    selected_letter = draw_rotating_alphabet_circle(
                        frame, hand_center, rotation_angle, pointing_direction,
                        circle_center=circle_center
                    )
                    
                    # Simple letter selection - add letter immediately when selected
                    current_time = time.time()
                    
                    if selected_letter:
                        # Add letter if it's different from last selected and cooldown passed
                        if selected_letter != last_selected_letter:
                            if (current_time - last_letter_time) > letter_cooldown:
                                # Only add if different from last letter in text (prevent duplicates)
                                if selected_letter != current_text[-1:] or len(current_text) == 0:
                                    current_text += selected_letter
                                    detected_text.append(selected_letter)
                                    last_letter_time = current_time
                                    print(f"Added: {selected_letter} | Text: {current_text}")
                            last_selected_letter = selected_letter
                    
                    # Draw gesture info
                    display_letter = selected_letter if selected_letter else "No Hand"
                    draw_gesture_info(frame, display_letter)
            
            else:
                # No hand detected
                draw_gesture_info(frame, "No Hand")
            
            # Draw current text at bottom
            if current_text:
                text_y = frame.shape[0] - 30
                cv2.rectangle(frame, (10, text_y - 30), (frame.shape[1] - 220, text_y + 10), 
                             (0, 0, 0), -1)
                cv2.putText(frame, f"Text: {current_text}", (20, text_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
            
            # Display frame
            cv2.imshow('Hand Gesture Alphabet Controller', frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c'):
                current_text = ""
                detected_text.clear()
                print("Text cleared!")
            elif key == ord('s'):
                # Save text to file
                filename = f"gesture_text_{int(time.time())}.txt"
                with open(filename, 'w') as f:
                    f.write(current_text)
                print(f"Text saved to {filename}!")
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("\nProgram ended. Goodbye!")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nProgram interrupted by user.")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()

