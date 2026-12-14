import numpy as np
import pandas as pd
import pytest
from shapely import Polygon, box

from pedpy import MeasurementArea, TrajectoryData, compute_individual_acceleration, compute_voronoi_acceleration
from pedpy.column_identifier import ACC_COL, A_X_COL, A_Y_COL, FRAME_COL, ID_COL, INTERSECTION_COL, X_COL, Y_COL
from pedpy.errors import AccelerationError


@pytest.fixture
def acceleration_trajectories():
    frame_rate = 4.0
    rows = []
    for frame in range(10, 20):
        time = (frame - 10) / frame_rate
        # Person 1 moves at constant velocity. Person 2 accelerates at (3, -4) m/s².
        rows.append((1, frame, 2 * time, -time))
        rows.append((2, frame, 10 + time + 1.5 * time**2, 5 - 2 * time**2))

    return TrajectoryData(
        data=pd.DataFrame(rows, columns=[ID_COL, FRAME_COL, X_COL, Y_COL]),
        frame_rate=frame_rate,
    )


@pytest.mark.parametrize(("frame_step", "expected_frames"), [(1, range(12, 18)), (2, range(14, 16))])
def test_compute_individual_acceleration_components(acceleration_trajectories, frame_step, expected_frames):
    result = compute_individual_acceleration(
        traj_data=acceleration_trajectories,
        frame_step=frame_step,
        compute_acceleration_components=True,
    )

    assert result.columns.tolist() == [ID_COL, FRAME_COL, ACC_COL, A_X_COL, A_Y_COL]
    expected_keys = [(pedestrian, frame) for pedestrian in (1, 2) for frame in expected_frames]
    actual_keys = sorted(result[[ID_COL, FRAME_COL]].itertuples(index=False, name=None))
    assert actual_keys == expected_keys

    acceleration_columns = [ACC_COL, A_X_COL, A_Y_COL]
    constant_velocity = result.loc[result[ID_COL] == 1, acceleration_columns]
    constant_acceleration = result.loc[result[ID_COL] == 2, acceleration_columns]
    np.testing.assert_allclose(constant_velocity, 0.0, atol=1e-12)
    np.testing.assert_allclose(constant_acceleration, [(5.0, 3.0, -4.0)] * len(expected_frames))


def test_compute_individual_acceleration_omits_components_by_default(acceleration_trajectories):
    result = compute_individual_acceleration(traj_data=acceleration_trajectories, frame_step=1)

    assert result.columns.tolist() == [ID_COL, FRAME_COL, ACC_COL]
    np.testing.assert_allclose(result.sort_values(ID_COL)[ACC_COL], [0.0] * 6 + [5.0] * 6, atol=1e-12)


def test_compute_individual_acceleration_projects_onto_movement_direction(acceleration_trajectories):
    result = compute_individual_acceleration(
        traj_data=acceleration_trajectories,
        frame_step=1,
        movement_direction=np.array([0.8, -0.6]),
        compute_acceleration_components=True,
    )

    # The dot product of (3, -4) with (0.8, -0.6) is 4.8 m/s².
    projected = result.loc[result[ID_COL] == 2, [ACC_COL, A_X_COL, A_Y_COL]]
    np.testing.assert_allclose(projected, [(4.8, 3.84, -2.88)] * 6)


@pytest.mark.parametrize(("stop_frame", "expected_frames"), [(18, []), (19, [14, 14])])
def test_compute_individual_acceleration_requires_complete_window(
    acceleration_trajectories, stop_frame, expected_frames
):
    result = compute_individual_acceleration(traj_data=acceleration_trajectories[:stop_frame], frame_step=2)

    assert result.columns.tolist() == [ID_COL, FRAME_COL, ACC_COL]
    assert result[FRAME_COL].tolist() == expected_frames


@pytest.fixture
def voronoi_acceleration_inputs(acceleration_trajectories):
    measurement_area = MeasurementArea(box(0, 0, 4, 1))
    intersections = pd.DataFrame(
        [
            (1, 11, box(0, 0, 1, 1)),
            (2, 11, box(1, 0, 3, 1)),
            (1, 12, Polygon()),
            (1, 13, box(0, 0, 2, 1)),
            (2, 13, box(2, 0, 3, 1)),
        ],
        columns=[ID_COL, FRAME_COL, INTERSECTION_COL],
    )
    accelerations = pd.DataFrame(
        [(2, 13, 4.0), (1, 12, 16.0), (1, 11, 4.0), (1, 13, 12.0), (2, 11, 8.0)],
        columns=[ID_COL, FRAME_COL, ACC_COL],
    )
    return {
        "traj_data": acceleration_trajectories[:16],
        "individual_acceleration": accelerations,
        "individual_voronoi_intersection": intersections,
        "measurement_area": measurement_area,
    }


def test_compute_voronoi_acceleration_weights_by_intersection_area(voronoi_acceleration_inputs):
    result = compute_voronoi_acceleration(**voronoi_acceleration_inputs)

    # Frame 11: (1 * 4 + 2 * 8) / 4. Frame 13: (2 * 12 + 1 * 4) / 4.
    expected = pd.DataFrame({FRAME_COL: range(10, 16), ACC_COL: [0.0, 5.0, 0.0, 7.0, 0.0, 0.0]})
    pd.testing.assert_frame_equal(result, expected)


def test_compute_voronoi_acceleration_without_intersections(voronoi_acceleration_inputs):
    voronoi_acceleration_inputs["individual_voronoi_intersection"] = voronoi_acceleration_inputs[
        "individual_voronoi_intersection"
    ].iloc[:0]

    result = compute_voronoi_acceleration(**voronoi_acceleration_inputs)

    expected = pd.DataFrame({FRAME_COL: range(10, 16), ACC_COL: 0.0})
    pd.testing.assert_frame_equal(result, expected)


def test_compute_voronoi_acceleration_raises_when_acceleration_data_is_shorter(voronoi_acceleration_inputs):
    voronoi_acceleration_inputs["individual_acceleration"] = voronoi_acceleration_inputs[
        "individual_acceleration"
    ].iloc[:-1]

    with pytest.raises(AccelerationError, match=r"acceleration data \(rows=4\).*Voronoi intersection data \(rows=5\)"):
        compute_voronoi_acceleration(**voronoi_acceleration_inputs)
