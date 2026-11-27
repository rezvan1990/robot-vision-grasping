import numpy as np

from vggrasp.quality import QualityNet, bce_with_logits, train_quality_net


def test_conv_gradient_matches_finite_difference():
    rng = np.random.default_rng(1)
    net = QualityNet(rng)
    crops = rng.normal(size=(3, 1, 16, 16))
    labels = np.array([1.0, 0.0, 1.0])
    logit = net.forward(crops)
    net.backward((1.0 / (1.0 + np.exp(-logit)) - labels) / len(labels))
    analytic = float(net.d_conv_w[0, 0, 0, 0])
    eps = 1e-5
    net.conv_w[0, 0, 0, 0] += eps
    plus = bce_with_logits(net.forward(crops), labels)
    net.conv_w[0, 0, 0, 0] -= 2 * eps
    minus = bce_with_logits(net.forward(crops), labels)
    net.conv_w[0, 0, 0, 0] += eps
    numeric = (plus - minus) / (2 * eps)
    assert abs(analytic - numeric) < 1e-4


def test_net_fits_a_left_right_pattern():
    rng = np.random.default_rng(2)
    crops = []
    labels = []
    for _ in range(24):
        positive = rng.random() < 0.5
        image = rng.normal(0.0, 0.02, size=(16, 16))
        if positive:
            image[:, 6:10] += 1.0
        else:
            image[:, 0:4] += 1.0
        crops.append(image)
        labels.append(1.0 if positive else 0.0)
    net, info = train_quality_net(
        np.stack(crops),
        np.array(labels),
        epochs=40,
        lr=0.05,
        l2=1e-4,
        seed=2,
    )
    pred = net.predict_proba(np.stack(crops)[:, None])
    accuracy = float(np.mean((pred > 0.5) == (np.array(labels) > 0.5)))
    assert info["train_nll"] < info["baseline_nll"]
    assert accuracy > 0.9
