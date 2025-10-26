import cv2
import numpy as np

def process_state_image(state):
    # Convert to uint8 as gymnasium returns float32
    state = (state * 255).astype(np.uint8)
    # The state shape is (96, 96, 3) RGB format
    state = cv2.cvtColor(state, cv2.COLOR_RGB2GRAY)
    # Normalize back to float
    state = state.astype(float) / 255.0
    return state

def generate_state_frame_stack_from_queue(deque):
    frame_stack = np.array(deque)
    # Move stack dimension to the channel dimension (stack, x, y) -> (x, y, stack)
    return np.transpose(frame_stack, (1, 2, 0))