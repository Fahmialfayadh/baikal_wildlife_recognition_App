"""Training augmentations for Stage 2 classifiers (Path A & Path B).

Requires ``albumentations>=2.0.8,<2.1`` (uses v2.x ``std_range``,
``num_holes_range``, ``fill``, and ``Compose(seed=...)``).
"""

from __future__ import annotations

import albumentations as A


def build_train_augmentation(
    use_rgb_isonoise: bool = False,
    path: str | None = None,
    seed: int | None = None,
) -> A.Compose:
    """Build an Albumentations training pipeline for a Stage 2 classifier.

    Args:
        use_rgb_isonoise: ``True`` for daytime RGB frames (``ISONoise`` + symmetric
            brightness/contrast); ``False`` for IR grayscale frames (``GaussNoise`` +
            conservative brightness/contrast to avoid black-clipping). Pass
            ``not row["is_ir_grayscale"]`` from preprocessed ``index.parquet``.
        path: Routing branch, ``"a"`` (Path A ROI crop) or ``"b"`` (Path B full-frame).
            Path B uses lower blur and dropout probabilities (``0.10`` vs ``0.20``).
        seed: Optional RNG seed passed to ``A.Compose``. Keep ``None`` (default)
            for multi-worker training loaders; set an int for reproducible previews.

    Returns:
        An ``albumentations.Compose`` transform expecting and returning a ``uint8``
        RGB NumPy array ``(H, W, 3)``. Apply backbone ``Normalize`` and tensor
        conversion downstream in the ``Dataset``.
    """
    if path is None or path.lower() not in ("a", "b"):
        raise ValueError(f"Invalid path: {path}. Must be 'a' or 'b'.")

    path_b = path.lower() == "b"

    # Photometric & sensor noise settings depend on RGB vs IR representation.
    if use_rgb_isonoise:
        brightness_limit = (-0.15, 0.15)
        contrast_limit = (-0.15, 0.15)
        sensor_noise = A.ISONoise(
            color_shift=(0.005, 0.02),
            intensity=(0.05, 0.15),
            p=0.15,
        )
    else:
        # Avoid black-clipping already-dark IR frames.
        brightness_limit = (-0.05, 0.15)
        contrast_limit = (-0.08, 0.08)
        sensor_noise = A.GaussNoise(
            std_range=(0.04, 0.07),
            mean_range=(0.0, 0.0),
            per_channel=False,
            p=0.15,
        )

    # Path B gets more conservative occlusion and blur.
    blur_p = 0.10 if path_b else 0.20
    dropout_p = 0.10 if path_b else 0.20

    dropout = A.CoarseDropout(
        num_holes_range=(1, 2),
        hole_height_range=(0.01, 0.025),
        hole_width_range=(0.01, 0.025),
        fill=114,
        p=dropout_p,
    )

    return A.Compose(
        [
            # Geometric
            A.HorizontalFlip(p=0.5),
            # Illumination and color invariance
            A.RandomBrightnessContrast(
                brightness_limit=brightness_limit,
                contrast_limit=contrast_limit,
                brightness_by_max=False,
                p=0.40,
            ),
            # Camera degradation: choose one blur
            A.OneOf(
                [
                    A.MotionBlur(
                        blur_limit=(3, 3),
                        p=1.0,
                    ),
                    A.Defocus(
                        radius=(2, 3),
                        alias_blur=(0.1, 0.2),
                        p=1.0,
                    ),
                ],
                p=blur_p,
            ),
            # Sensor degradation
            sensor_noise,
            A.ToGray(
                num_output_channels=3,
                p=0.25,
            ),
            # Environmental occlusion
            dropout,
        ],
        seed=seed,
    )
