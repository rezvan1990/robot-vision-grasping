import numpy as np

from vggrasp.grasp import antipodal_score, build_candidates, choose_centroid
from vggrasp.segment import Cluster, Segmentation, label_components, segment_points


def _cloud_with_boxes():
    height, width = 40, 50
    ys, xs = np.mgrid[0:height, 0:width]
    # Spread the grid across the workspace.
    x = 0.40 + xs / (width - 1) * 0.28
    y = -0.20 + ys / (height - 1) * 0.40
    z = np.full((height, width), 0.40)
    z[8:16, 10:18] = 0.47
    z[22:30, 30:38] = 0.52
    points = np.stack([x, y, z], axis=-1)
    depth = np.full((height, width), 0.6)
    return points, depth


def test_two_boxes_become_two_clusters():
    points, depth = _cloud_with_boxes()
    segmentation = segment_points(points, depth)
    assert segmentation.table_z_source == "mode"
    assert abs(segmentation.table_z - 0.40) < 0.02
    assert len(segmentation.clusters) == 2
    assert segmentation.clusters[0].top_z > segmentation.clusters[1].top_z


def test_components_do_not_merge_a_gap():
    mask = np.zeros((12, 12), dtype=bool)
    mask[1:4, 1:4] = True
    mask[1:4, 8:11] = True
    labels = label_components(mask)
    assert len(set(labels[labels > 0])) == 2


def test_antipodal_prefers_the_short_side_of_a_long_box():
    # 12 cm along x, 3 cm along y, sitting in the workspace.
    xs = np.linspace(-0.06, 0.06, 25)
    ys = np.linspace(-0.015, 0.015, 8)
    grid = np.array([[x, y, 0.46] for x in xs for y in ys])
    grid[:, 0] += 0.52
    cluster = Cluster(points=grid, pixels=np.zeros((len(grid), 2), dtype=np.int32), label=1)
    segmentation = Segmentation(
        table_z=0.40,
        table_z_source="mode",
        labels=np.zeros((4, 4), dtype=np.int32),
        clusters=[cluster],
        valid=np.ones((4, 4), dtype=bool),
    )
    candidates = build_candidates(segmentation, grid)
    along_x = next(c for c in candidates if abs(c.jaw_angle) < 1e-6)
    along_y = next(c for c in candidates if abs(c.jaw_angle - np.pi / 2) < 1e-6)
    assert along_x.width > 0.09
    assert 0.02 < along_y.width < 0.05
    assert antipodal_score(along_x, segmentation) < 0
    assert antipodal_score(along_y, segmentation) > 0
    chosen = choose_centroid(segmentation)
    assert abs(chosen.jaw_angle - np.pi / 2) < 1e-6
