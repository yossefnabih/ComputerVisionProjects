"""Download the three public test clips (Udacity CarND-LaneLines-P1, MIT licence) into videos/."""
import os
import urllib.request

BASE = "https://raw.githubusercontent.com/udacity/CarND-LaneLines-P1/master/test_videos/"
os.makedirs("videos", exist_ok=True)
for name in ("solidWhiteRight.mp4", "solidYellowLeft.mp4", "challenge.mp4"):
    dst = os.path.join("videos", name)
    if not os.path.exists(dst):
        print("downloading", name)
        urllib.request.urlretrieve(BASE + name, dst)
print("videos ready in videos/")
