import cv2
import numpy as np

def create_dummy_video(filename="input.mp4", duration=2, fps=30):
    width, height = 640, 480
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(filename, fourcc, fps, (width, height))

    for i in range(duration * fps):
        # Create a blank gray background
        frame = np.full((height, width, 3), 127, dtype=np.uint8)
        
        # Draw a moving white circle
        x = int(50 + (i * 10) % (width - 100))
        y = height // 2
        cv2.circle(frame, (x, y), 30, (255, 255, 255), -1)
        
        # Add some "noise" movement
        x2 = width // 2
        y2 = int(50 + (i * 5) % (height - 100))
        cv2.rectangle(frame, (x2-20, y2-20), (x2+20, y2+20), (200, 200, 200), -1)

        out.write(frame)

    out.release()
    print(f"Dummy video created: {filename}")

if __name__ == "__main__":
    create_dummy_video()
