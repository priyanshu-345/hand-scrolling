"""
Wrapper script to run hand gesture alphabet controller
with proper environment setup to avoid protobuf conflicts.
"""
import os
import sys

# Set environment variables before any imports
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION'] = 'python'

# Monkey patch to avoid TensorFlow import in MediaPipe
import importlib.util

# Try to patch protobuf runtime_version if needed
try:
    import google.protobuf
    if not hasattr(google.protobuf, 'runtime_version'):
        # Add a dummy runtime_version if missing
        google.protobuf.runtime_version = lambda: None
except:
    pass

# Now import and run the main script
if __name__ == "__main__":
    try:
        from hand_gesture_alphabet import main
        main()
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

