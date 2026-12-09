import numpy as np
import pytest

from optimizer.optimizer_trajectory import (
    make_batch_schedule,
    make_dataset,
    make_optimizer_specs,
    parse_args,
    predict_numpy,
    predict_torch,
    run_optimizer,
)


@pytest.mark.parametrize("optimizer_index", range(5))
def test_optimizer_trajectory(optimizer_index, monkeypatch):
    monkeypatch.setattr("sys.argv", ["optimizer_trajectory.py"])
    config = parse_args()
    x, y, _, _ = make_dataset(config)
    schedule = make_batch_schedule(config)
    spec = make_optimizer_specs(config.lr)[optimizer_index]
    result = run_optimizer(spec, x, y, schedule, config.steps, 4.0, 1.0)
    assert result["trajectory"].shape == (config.steps + 1, 2)
    assert np.isfinite(result["trajectory"]).all()
    assert np.isfinite(result["losses"]).all()
    assert result["losses"][-1] < result["losses"][0]
    # The plotted NumPy surface must represent the same model being trained.
    a, b = result["trajectory"][-1]
    np.testing.assert_allclose(
        predict_numpy(a, b, x.numpy()), predict_torch(a, b, x).numpy(), atol=1e-6, rtol=1e-6
    )
