"""Сохранение прогнозов в формате сабмита House Prices."""

import pandas as pd

from config import Config


def save_submission(test_ids, predictions, filename):
    """Сохраняет ID домов и прогнозы цен в CSV и возвращает таблицу."""
    submission = pd.DataFrame({
        Config.ID_COLUMN: test_ids,
        Config.TARGET_COLUMN: predictions,
    })
    submission_dir = Config.PROJECT_ROOT / "submission"
    submission_dir.mkdir(parents=True, exist_ok=True)
    submission_path = submission_dir / filename
    submission.to_csv(submission_path, index=False)
    print(f"Submission shape: {submission.shape}")
    return submission
