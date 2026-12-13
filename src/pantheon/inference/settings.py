"""Immutable configuration for Pantheon posterior inference.

Sampling settings are independent of the statistical model configuration.
This module does not import or initialize numerical inference backends.
"""

from dataclasses import dataclass
import math


def _validate_integer(
    name: str,
    value: int,
    *,
    minimum: int,
    maximum: int | None = None,
) -> None:
    """Validate a built-in integer without accepting Boolean values."""

    if type(value) is not int:
        raise TypeError(f"{name} must be an integer.")

    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")

    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be at most {maximum}.")


def _validate_choice(
    name: str,
    value: str,
    expected: str,
) -> None:
    """Require the currently supported inference implementation."""

    if type(value) is not str:
        raise TypeError(f"{name} must be a string.")

    if value != expected:
        raise ValueError(
            f"{name} must be {expected!r}; received {value!r}."
        )


@dataclass(frozen=True)
class SamplingConfig:
    """Settings for the supported Nutpie/JAX inference pathway.

    Defaults reproduce the intended production sampling configuration.
    Draws and tuning iterations are specified per chain.

    The JAX compilation backend is distinct from the PyTensor gradient
    backend. Alternative sampler or backend combinations are not yet
    supported by this interface.

    A configuration can be constructed without importing PyMC, compiling
    a model, initializing a numerical backend or performing sampling.
    """

    draws: int = 1000
    tune: int = 1000
    chains: int = 4
    random_seed: int = 42
    target_accept: float = 0.92

    sampler: str = "nutpie"
    backend: str = "jax"
    gradient_backend: str = "pytensor"

    cores: int | None = None
    progressbar: bool = True

    def __post_init__(self) -> None:
        """Validate sampling settings at construction time."""

        _validate_integer("draws", self.draws, minimum=1)
        _validate_integer("tune", self.tune, minimum=1)
        _validate_integer("chains", self.chains, minimum=1)

        _validate_integer(
            "random_seed",
            self.random_seed,
            minimum=0,
            maximum=2**32 - 1,
        )

        if type(self.target_accept) not in (int, float):
            raise TypeError("target_accept must be a real number.")

        if not 0 < self.target_accept < 1:
            raise ValueError(
                "target_accept must be strictly between zero and one."
            )

        if not math.isfinite(self.target_accept):
            raise ValueError("target_accept must be finite.")

        _validate_choice("sampler", self.sampler, "nutpie")
        _validate_choice("backend", self.backend, "jax")

        _validate_choice(
            "gradient_backend",
            self.gradient_backend,
            "pytensor",
        )

        if self.cores is not None:
            _validate_integer("cores", self.cores, minimum=1)

        if type(self.progressbar) is not bool:
            raise TypeError("progressbar must be a Boolean.")

    def to_sample_kwargs(self) -> dict:
        """Return fresh keyword arguments for the supported PyMC API.

        The caller supplies the model explicitly. Compiler options and
        sampler options are kept separate, and warmup draws are excluded
        from the returned posterior.

        This method does not construct, compile or sample a model.
        Each invocation returns independent dictionaries.
        """

        return {
            "draws": self.draws,
            "tune": self.tune,
            "chains": self.chains,
            "cores": self.cores,
            "random_seed": self.random_seed,
            "progressbar": self.progressbar,
            "nuts_sampler": self.sampler,
            "return_inferencedata": True,
            "discard_tuned_samples": True,
            "compile_kwargs": {
                "backend": self.backend,
                "gradient_backend": self.gradient_backend,
            },
            "nuts": {
                "target_accept": self.target_accept,
            },
        }
