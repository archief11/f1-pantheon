"""Posterior sampling through the supported PyMC/Nutpie interface.

This module performs inference only. Checkpoint management, posterior
validation and convergence diagnostics are separate responsibilities.
"""

import pymc as pm
import xarray as xr

from pantheon.inference.settings import SamplingConfig


def sample_posterior(
    model: pm.Model,
    *,
    config: SamplingConfig,
) -> xr.DataTree:
    """Sample an explicitly supplied model using validated settings.

    Parameters
    ----------
    model
        Constructed PyMC model containing free random variables.
    config
        Immutable sampling configuration for the supported
        Nutpie/JAX inference pathway.

    Returns
    -------
    xarray.DataTree
        Posterior sampling result returned directly by PyMC.

    Notes
    -----
    The model is passed explicitly to PyMC. No ambient model context
    is required. This function does not construct a model, manage
    checkpoints, retry failed sampling or select a fallback backend.

    Backend exceptions propagate to the caller. Structural posterior
    validation and convergence diagnostics are performed separately.
    """

    if not isinstance(model, pm.Model):
        raise TypeError("model must be a PyMC Model.")

    if not isinstance(config, SamplingConfig):
        raise TypeError("config must be a SamplingConfig.")

    if not model.free_RVs:
        raise ValueError("model must contain free random variables.")

    posterior = pm.sample(
        model=model,
        **config.to_sample_kwargs(),
    )

    if not isinstance(posterior, xr.DataTree):
        raise TypeError(
            "PyMC sampling must return an xarray.DataTree."
        )

    return posterior
