import base64
import io
import re

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from pedpy import TrajectoryData, animate_trajectories, animation_to_jshtml

_FRAME = re.compile(r'data:image/png;base64,([^"]+)')


def test_animation_to_jshtml_reduces_frames_to_256_colors():
    data = pd.DataFrame(
        [(ped_id, frame, 0.1 * frame, float(ped_id)) for ped_id in range(5) for frame in range(4)],
        columns=["id", "frame", "x", "y"],
    )
    traj = TrajectoryData(data=data, frame_rate=10)
    color_data = data[["id", "frame"]].assign(speed=data["x"])
    anim = animate_trajectories(traj=traj, color_data=color_data, color_column="speed", trail_length=2)
    plt.close()

    original = anim.to_jshtml()
    reduced = animation_to_jshtml(anim)

    frames = _FRAME.findall(reduced)
    assert len(frames) == len(_FRAME.findall(original)) == 4
    for frame in frames:
        with Image.open(io.BytesIO(base64.b64decode(frame))) as image:
            assert image.mode == "P"
            assert len(image.getcolors()) <= 256
    assert len(reduced) < len(original)
    # the player around the frames is unchanged
    assert _FRAME.sub("", reduced) == _FRAME.sub("", original)
