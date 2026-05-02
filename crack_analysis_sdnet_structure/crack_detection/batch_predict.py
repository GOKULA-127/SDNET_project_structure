import os
import subprocess

folder = "data/sdnet/crack"

for img in os.listdir(folder):

    path = os.path.join(folder,img)

    print("Processing:",path)

    subprocess.run([
        "python",
        "-m",
        "crack_detection.predict"
    ])