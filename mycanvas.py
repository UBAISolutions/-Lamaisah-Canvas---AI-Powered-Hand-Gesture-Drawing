# mycanvas.py - Lamaisah Canvas
# A special AI-powered drawing application for Lamaisah
# Features: Hand gesture drawing, AI shape recognition, and magical drawing experience

import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
from tensorflow import keras
import os
from sklearn.preprocessing import LabelEncoder
import joblib

class LamaisahCanvas:
    def __init__(self):
        """Initialize Lamaisah's magical drawing canvas"""
        print("Welcome to Lamaisah Canvas!")
        print("A magical drawing experience created with love for Lamaisah!")
        
        # MediaPipe setup
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils
        
        # Drawing canvas - Increased size for better drawing experience
        self.canvas = np.zeros((720, 960, 3), dtype=np.uint8)
        self.drawing = False
        self.erasing = False
        self.prev_x, self.prev_y = 0, 0
        
        # AI Model
        self.model = None
        self.label_encoder = None
        self.load_ai_model()
        
        # Special messages for Lamaisah
        self.encouraging_messages = [
            "Beautiful drawing, Lamaisah!",
            "You're such a talented artist!",
            "Amazing creativity, my dear!",
            "Wow! That's incredible!",
            "Keep drawing, you're doing great!",
            "Your imagination is wonderful!",
            "What a beautiful creation!",
            "You make daddy so proud!"
        ]
        
        # Colors for Lamaisah
        self.magical_colors = [
            (255, 192, 203),  # Pink
            (255, 20, 147),   # Deep Pink
            (138, 43, 226),   # Blue Violet
            (75, 0, 130),     # Indigo
            (255, 215, 0),    # Gold
            (255, 105, 180),  # Hot Pink
            (218, 112, 214),  # Orchid
            (255, 182, 193)   # Light Pink
        ]
        self.current_color_idx = 0
        
        print("Canvas is ready! Use your magical hand gestures:")
        print("Pinch thumb + index finger to draw")
        print("Open palm to erase")
        print("Press SPACE to change colors")
        print("Press 'p' to predict your drawing")
        print("Press 'c' to clear canvas")
        print("Press 'q' to quit")
    
    def load_ai_model(self):
        """Load the trained AI model for shape recognition"""
        try:
            # Try to load models in order of preference (most accurate first)
            if os.path.exists('models/shape_classifier_super_accurate_final.h5'):
                self.model = keras.models.load_model('models/shape_classifier_super_accurate_final.h5')
                print("Super Accurate AI Model loaded successfully!")
                # Load the corresponding label encoder
                if os.path.exists('models/label_encoder_super.pkl'):
                    self.label_encoder = joblib.load('models/label_encoder_super.pkl')
                    print("Super Label encoder loaded!")
            elif os.path.exists('models/shape_classifier_quick_accurate_final.h5'):
                self.model = keras.models.load_model('models/shape_classifier_quick_accurate_final.h5')
                print("Quick Accurate AI Model loaded successfully!")
                # Load the corresponding label encoder
                if os.path.exists('models/label_encoder_quick.pkl'):
                    self.label_encoder = joblib.load('models/label_encoder_quick.pkl')
                    print("Quick Label encoder loaded!")
            elif os.path.exists('models/shape_classifier_improved_final.h5'):
                self.model = keras.models.load_model('models/shape_classifier_improved_final.h5')
                print("AI Model loaded successfully!")
            elif os.path.exists('models/shape_classifier_advanced.h5'):
                self.model = keras.models.load_model('models/shape_classifier_advanced.h5')
                print("Advanced AI Model loaded!")
            elif os.path.exists('models/shape_classifier.h5'):
                self.model = keras.models.load_model('models/shape_classifier.h5')
                print("Basic AI Model loaded!")
            else:
                print("No AI model found. AI prediction will not be available.")
                
            # Load label encoder if available (for non-super models)
            if self.label_encoder is None and os.path.exists('models/label_encoder.pkl'):
                self.label_encoder = joblib.load('models/label_encoder.pkl')
                print("Label encoder loaded!")
                
        except Exception as e:
            print(f"Error loading AI model: {e}")
            self.model = None
    
    def get_current_color(self):
        """Get current magical color"""
        return self.magical_colors[self.current_color_idx]
    
    def change_color(self):
        """Change to next magical color"""
        self.current_color_idx = (self.current_color_idx + 1) % len(self.magical_colors)
        color_names = ["Pink", "Deep Pink", "Blue Violet", "Indigo", "Gold", "Hot Pink", "Orchid", "Light Pink"]
        print(f"Color changed to: {color_names[self.current_color_idx]}")
    
    def is_pinch_gesture(self, landmarks):
        """Detect if thumb and index finger are pinched together"""
        if not landmarks:
            return False
            
        # Get thumb tip and index finger tip positions
        thumb_tip = landmarks[4]
        index_tip = landmarks[8]
        
        # Calculate distance between thumb and index finger tips
        distance = np.sqrt((thumb_tip.x - index_tip.x)**2 + (thumb_tip.y - index_tip.y)**2)
        
        # If distance is small, it's a pinch gesture
        return distance < 0.05
    
    def is_palm_gesture(self, landmarks):
        """Detect if all fingers are extended (open palm)"""
        if not landmarks:
            return False
        
        # Check if all fingertips are above their respective joints
        finger_tips = [4, 8, 12, 16, 20]  # Thumb, Index, Middle, Ring, Pinky tips
        finger_joints = [3, 6, 10, 14, 18]  # Corresponding joints
        
        extended_fingers = 0
        
        # Special check for thumb (horizontal movement)
        if landmarks[4].x > landmarks[3].x:  # Thumb extended
            extended_fingers += 1
        
        # Check other fingers (vertical movement)
        for tip, joint in zip(finger_tips[1:], finger_joints[1:]):
            if landmarks[tip].y < landmarks[joint].y:  # Finger extended
                extended_fingers += 1
        
        # If 4 or more fingers are extended, it's an open palm
        return extended_fingers >= 4
    
    def get_gesture_position(self, landmarks):
        """Get the position for drawing (midpoint between thumb and index)"""
        if not landmarks:
            return None
            
        thumb_tip = landmarks[4]
        index_tip = landmarks[8]
        
        # Calculate midpoint
        mid_x = (thumb_tip.x + index_tip.x) / 2
        mid_y = (thumb_tip.y + index_tip.y) / 2
        
        return mid_x, mid_y
    
    def preprocess_canvas_for_prediction(self):
        """Prepare canvas for AI prediction"""
        # Convert to grayscale
        gray = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
        
        # Find contours to crop the drawing
        contours, _ = cv2.findContours(gray, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # Get bounding box of all contours
            all_contours = np.vstack(contours)
            x, y, w, h = cv2.boundingRect(all_contours)
            
            # Add padding
            padding = 10
            x = max(0, x - padding)
            y = max(0, y - padding)
            w = min(gray.shape[1] - x, w + 2 * padding)
            h = min(gray.shape[0] - y, h + 2 * padding)
            
            # Crop the region
            cropped = gray[y:y+h, x:x+w]
        else:
            cropped = gray
        
        # Resize to model input size
        resized = cv2.resize(cropped, (64, 64))
        
        # Normalize
        normalized = resized.astype('float32') / 255.0
        
        # Reshape for model input
        return normalized.reshape(1, 64, 64, 1)
    
    def predict_drawing(self):
        """Use AI to predict what Lamaisah drew"""
        if self.model is None:
            print("AI model not available for prediction")
            return None
            
        try:
            # Preprocess canvas
            processed_image = self.preprocess_canvas_for_prediction()
            
            # Make prediction
            prediction = self.model.predict(processed_image, verbose=0)
            predicted_class = np.argmax(prediction)
            confidence = prediction[0][predicted_class]
            
            # Get class name
            if self.label_encoder:
                shape_names = self.label_encoder.classes_
                predicted_shape = shape_names[predicted_class]
            else:
                # Fallback shape names
                shape_names = ['circle', 'square', 'triangle', 'star', 'heart', 'sun', 'tree', 'house']
                predicted_shape = shape_names[predicted_class] if predicted_class < len(shape_names) else 'unknown'
            
            return predicted_shape, confidence
            
        except Exception as e:
            print(f"Error during prediction: {e}")
            return None
    
    def draw_ui_elements(self, frame, prediction_result=None):
        """Draw beautiful UI elements for Lamaisah"""
        h, w = frame.shape[:2]
        
        # Title with sparkles
        title = "** Lamaisah's Magical Canvas **"
        cv2.putText(frame, title, (w//2 - 200, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Instructions without emojis
        instructions = [
            "PINCH: thumb + index to draw",
            "PALM: open hand to erase", 
            "SPACE: change color",
            "P: predict drawing",
            "C: clear canvas"
        ]
        
        for i, instruction in enumerate(instructions):
            cv2.putText(frame, instruction, (10, h - 120 + i * 25), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Current color indicator
        current_color = self.get_current_color()
        cv2.circle(frame, (w - 50, 50), 20, current_color, -1)
        cv2.putText(frame, "Color", (w - 80, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        # Drawing status
        if self.drawing:
            cv2.putText(frame, "DRAWING", (w - 150, h - 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        elif self.erasing:
            cv2.putText(frame, "ERASING", (w - 150, h - 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        # Prediction result
        if prediction_result:
            shape, confidence = prediction_result
            text = f"AI sees: {shape}! ({confidence:.1%} sure)"
            cv2.putText(frame, text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            # Show encouraging message
            import random
            message = random.choice(self.encouraging_messages)
            cv2.putText(frame, message, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 182, 193), 2)
    
    def run(self):
        """Run Lamaisah's magical drawing canvas"""
        cap = cv2.VideoCapture(0)
        prediction_result = None
        prediction_timer = 0
        
        print("\nStarting Lamaisah's Canvas! Have fun drawing!")
        
        while True:
            success, frame = cap.read()
            if not success:
                continue
            
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process hand landmarks
            results = self.hands.process(rgb_frame)
            
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Draw hand landmarks
                    self.mp_draw.draw_landmarks(frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
                    
                    # Get landmark positions
                    landmarks = hand_landmarks.landmark
                    h, w, _ = frame.shape
                    
                    # Canvas dimensions for proper coordinate mapping
                    canvas_h, canvas_w = self.canvas.shape[:2]
                    
                    # Check gestures
                    is_pinch = self.is_pinch_gesture(landmarks)
                    is_palm = self.is_palm_gesture(landmarks)
                    
                    if is_pinch:
                        # Drawing mode
                        self.drawing = True
                        self.erasing = False
                        
                        # Get drawing position
                        pos = self.get_gesture_position(landmarks)
                        if pos:
                            # Map to frame coordinates for visual feedback
                            frame_x = int(pos[0] * w)
                            frame_y = int(pos[1] * h)
                            
                            # Map to canvas coordinates for actual drawing
                            canvas_x = int(pos[0] * canvas_w)
                            canvas_y = int(pos[1] * canvas_h)
                            
                            # Draw on canvas using canvas coordinates
                            if self.prev_x != 0 and self.prev_y != 0:
                                current_color = self.get_current_color()
                                cv2.line(self.canvas, (self.prev_x, self.prev_y), (canvas_x, canvas_y), current_color, 5)
                            
                            self.prev_x, self.prev_y = canvas_x, canvas_y
                            
                            # Visual feedback on frame using frame coordinates
                            cv2.circle(frame, (frame_x, frame_y), 10, (0, 255, 0), 2)
                    
                    elif is_palm:
                        # Erasing mode
                        self.erasing = True
                        self.drawing = False
                        
                        # Get erasing position
                        pos = self.get_gesture_position(landmarks)
                        if pos:
                            # Map to frame coordinates for visual feedback
                            frame_x = int(pos[0] * w)
                            frame_y = int(pos[1] * h)
                            
                            # Map to canvas coordinates for actual erasing
                            canvas_x = int(pos[0] * canvas_w)
                            canvas_y = int(pos[1] * canvas_h)
                            
                            # Erase from canvas using canvas coordinates
                            cv2.circle(self.canvas, (canvas_x, canvas_y), 30, (0, 0, 0), -1)
                            
                            # Visual feedback on frame using frame coordinates
                            cv2.circle(frame, (frame_x, frame_y), 30, (0, 0, 255), 3)
                            cv2.putText(frame, "ERASING", (frame_x - 40, frame_y - 40), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                        
                        self.prev_x, self.prev_y = 0, 0
                    
                    else:
                        # No gesture
                        self.drawing = False
                        self.erasing = False
                        self.prev_x, self.prev_y = 0, 0
            else:
                # No hand detected
                self.drawing = False
                self.erasing = False
                self.prev_x, self.prev_y = 0, 0
            
            # Combine frame and canvas
            canvas_resized = cv2.resize(self.canvas, (frame.shape[1], frame.shape[0]))
            combined = cv2.addWeighted(frame, 0.7, canvas_resized, 0.3, 0)
            
            # Draw UI elements
            self.draw_ui_elements(combined, prediction_result)
            
            # Update prediction timer
            if prediction_result:
                prediction_timer += 1
                if prediction_timer > 150:  # Show prediction for ~5 seconds
                    prediction_result = None
                    prediction_timer = 0
            
            # Display the result
            cv2.imshow("Lamaisah's Magical Canvas", combined)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                print("Goodbye Lamaisah! Keep being creative!")
                break
            elif key == ord('c'):
                self.canvas = np.zeros((720, 960, 3), dtype=np.uint8)
                print("Canvas cleared! Ready for a new masterpiece!")
            elif key == ord(' '):  # Space bar
                self.change_color()
            elif key == ord('p'):
                print("AI is analyzing your beautiful drawing...")
                result = self.predict_drawing()
                if result:
                    prediction_result = result
                    prediction_timer = 0
                    shape, confidence = result
                    print(f"Prediction: {shape} (confidence: {confidence:.1%})")
                    print(f"{np.random.choice(self.encouraging_messages)}")
        
        cap.release()
        cv2.destroyAllWindows()


# Special training function for Lamaisah's shapes
class LamaisahShapeGenerator:
    def __init__(self, image_size=(64, 64)):
        self.image_size = image_size
        # Lamaisah's favorite shapes
        self.shapes = ['heart', 'star', 'sun', 'flower', 'butterfly', 'rainbow', 'house', 'tree', 'circle', 'princess_crown']
    
    def generate_heart(self, size=64):
        """Generate a beautiful heart for Lamaisah"""
        img = np.zeros((size, size), dtype=np.uint8)
        center_x = size // 2
        center_y = size // 2
        scale = np.random.uniform(0.8, 1.2)
        thickness = np.random.choice([2, 3, 4], p=[0.2, 0.6, 0.2])
        
        # Heart shape using parametric equations
        t = np.linspace(0, 2*np.pi, 100)
        x = 16 * np.sin(t)**3 * scale
        y = -(13 * np.cos(t) - 5 * np.cos(2*t) - 2 * np.cos(3*t) - np.cos(4*t)) * scale
        
        # Convert to integer coordinates
        points = []
        for i in range(len(t)):
            px = int(center_x + x[i])
            py = int(center_y + y[i])
            if 0 <= px < size and 0 <= py < size:
                points.append((px, py))
        
        # Draw heart
        for i in range(len(points)-1):
            cv2.line(img, points[i], points[i+1], 255, thickness)
        
        return img
    
    def generate_star(self, size=64):
        """Generate a magical star"""
        img = np.zeros((size, size), dtype=np.uint8)
        center = (size // 2, size // 2)
        outer_radius = np.random.randint(18, size // 2 - 3)
        inner_radius = outer_radius * 0.4
        thickness = np.random.choice([2, 3], p=[0.4, 0.6])
        
        # Generate 5-pointed star
        points = []
        for i in range(10):
            angle = (i * 36 - 90) * np.pi / 180
            radius = outer_radius if i % 2 == 0 else inner_radius
            x = int(center[0] + radius * np.cos(angle))
            y = int(center[1] + radius * np.sin(angle))
            points.append((x, y))
        
        # Draw star
        for i in range(len(points)):
            cv2.line(img, points[i], points[(i+1) % len(points)], 255, thickness)
        
        return img
    
    def generate_princess_crown(self, size=64):
        """Generate a special princess crown for Lamaisah"""
        img = np.zeros((size, size), dtype=np.uint8)
        center_x = size // 2
        base_y = size - 15
        thickness = 2
        
        # Crown base
        crown_width = size - 20
        cv2.line(img, (10, base_y), (size-10, base_y), 255, thickness)
        
        # Crown points (5 points)
        point_width = crown_width // 5
        for i in range(5):
            x = 10 + i * point_width + point_width // 2
            height = 15 if i % 2 == 0 else 10  # Alternating heights
            y = base_y - height
            
            # Draw triangle point
            cv2.line(img, (x - point_width//4, base_y), (x, y), 255, thickness)
            cv2.line(img, (x, y), (x + point_width//4, base_y), 255, thickness)
        
        # Add jewels (small circles)
        for i in range(3):
            x = center_x + (i-1) * 15
            y = base_y - 5
            cv2.circle(img, (x, y), 3, 255, -1)
        
        return img


def train_lamaisah_model():
    """Train a special AI model with Lamaisah's favorite shapes"""
    print("Training a special AI model for Lamaisah's drawings...")
    
    # This function can be expanded to train a custom model
    # For now, it will use the existing training infrastructure
    from train_model_improved import train_improved_shape_classifier
    
    print("Training completed! Lamaisah's Canvas is ready!")
    return train_improved_shape_classifier()


if __name__ == "__main__":
    print("Welcome to Lamaisah Canvas!")
    print("Created with love for my beautiful daughter Lamaisah")
    print()
    
    # Create and run Lamaisah's canvas
    canvas = LamaisahCanvas()
    canvas.run()
