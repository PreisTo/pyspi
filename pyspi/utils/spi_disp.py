import logging
import os
import numpy as np

from astromodels.functions.priors import Cosine_Prior, Uniform_prior
from threeML import DispersionSpectrumLike
from threeML.utils.spectrum.binned_spectrum import BinnedSpectrumWithDispersion

from pyspi.utils.cluster_fit_core import extract_pointing_info
from pyspi.utils.function_utils import find_response_version
from pyspi.utils.response.spi_drm import SPIDRM
from pyspi.utils.response.spi_response import ResponseRMFGenerator
from pyspi.utils.rsp_bases import get_base_rsp

log = logging.getLogger(__name__)


class SPIPointingPlugin(DispersionSpectrumLike):
    def __init__(
        self,
        name,
        data,
        background=None,
        verbose=True,
        use_cache=True,
        **kwargs,
    ):
        self._use_cache = use_cache
        self._positions = None
        self._free_positons = None

        assert isinstance(data.response, SPIDRM), "Response is not a SPI response"
        super().__init__(name, data, background, verbose, **kwargs)

    def set_model(self, likelihoodModel):
        assert (
            len(likelihoodModel.extended_sources) == 0
        ), "Can not use extended sources with pyspi yet"

        super().set_model(likelihoodModel)
        self._free_positions = np.zeros(len(self._like_model.point_sources), dtype=bool)
        for i, key in enumerate(self._like_model.point_sources):
            if (
                self._like_model.point_sources[key].position.ra.free
                or self._like_model.point_sources[key].position.dec.free
            ):
                self._free_positons[i] = True

        self._drm_cache = {i: None for i in np.argwhere(self._free_positons)}

    def get_log_like(self):
        raise RuntimeError("You must not use singular SPI pointings")

    @property
    def positions(self):
        return self._positions

    @positions.setter
    def positions(self, positions):
        self._positions = positions

    def get_model(self, precalc_fluxes):
        # precalc must never be empty ... not implemented currently
        # needs to be calculated in the DispersionSpectrumSetLike
        # no rebinner currently
        model = (
            self._evaluate_model(precalc_fluxes=precalc_fluxes)
            * self._observed_spectrum.exposure
        )
        return self._nuisance_parameter.value * model

    def _evaluate_model(self, precalc_fluxes):
        # fold one source after the other and update the response
        if 0 in self._drm_cache:
            if self._drm_cache[0] is None:
                self._response.set_location(*self.positions[0])
                self._drm_cache[0] = self._response.matrix.copy()
            else:
                self._response.replace_matrix(self._drm_cache[0])

        else:
            self._response.set_location(*self.positions[0])
        res = self._response.convolve(precalc_fluxes=precalc_fluxes[0])

        for i in range(len(precalc_fluxes) - 1):
            if i + 1 in self._drm_cache:
                if self._drm_cache[i + 1] is None:
                    self._response.set_location(*self.positions[i + 1])
                    self._drm_cache[i + 1] = self._response.matrix.copy()
                else:
                    self._response.replace_matrix(self._drm_cache[i + 1])
            else:
                self._response.set_location(*self.positions[i + 1])
            res += self._response.convolve(precalc_fluxes=precalc_fluxes[i + 1])
        return res

    def rebin_on_source(self, *args, **kwargs):
        raise NotImplementedError(
            "This function can not be called on singular SPI plugins - use the set"
        )

    def rebin_on_background(self, *args, **kwargs):
        raise NotImplementedError(
            "This function can not be called on singular SPI plugins - use the set"
        )

    @classmethod
    def from_pointing_number(cls, pointing_number, det, energy_bins, mc_energies):
        # TODO: this only works for singles currently
        path = os.path.join(
            os.environ.get("PYSPI", None),
            "pointing_data",
            pointing_number,
        )

        time_start, time_elapsed, energy_bins, counts_f = extract_pointing_info(
            path, pointing_number, energy_bins=energy_bins
        )
        version = find_response_version(time_start)
        rsp_base = get_base_rsp(version)
        rsp_gen = ResponseRMFGenerator.from_time(
            time_start, det, energy_bins, mc_energies, rsp_base
        )

        rsp = SPIDRM(rsp_gen, 0, 0)

        bsp = BinnedSpectrumWithDispersion(
            counts=counts_f[det],
            exposure=time_elapsed[det],
            response=rsp,
            is_poisson=True,
            mission="INTEGRAL",
            instrument=f"SPI{det}",
            # tstart=datetime.strptime(time_start, "%y%m%d %H%M%S"),
        )
        return cls(name=f"SPIID{pointing_number}det{det}", data=bsp)

    @classmethod
    def from_data(
        cls,
        time_start,
        time_elapsed,
        counts,
        energy_bins,
        mc_energies,
        pointing_number,
        det,
        pointing_pos=None,
    ):
        version = find_response_version(time_start)
        rsp_base = get_base_rsp(version)
        rsp_gen = ResponseRMFGenerator.from_time(
            time_start, det, energy_bins, mc_energies, rsp_base
        )
        if pointing_pos is None:
            rsp = SPIDRM(rsp_gen, 0, 0)
        else:
            rsp = SPIDRM(rsp_gen, pointing_pos[0], pointing_pos[1])

        bsp = BinnedSpectrumWithDispersion(
            counts=counts,
            exposure=time_elapsed,
            response=rsp,
            is_poisson=True,
            mission="INTEGRAL",
            instrument=f"SPI{det}",
            # tstart=datetime.strptime(time_start, "%y%m%d %H%M%S"),
        )
        return cls(name=f"SPIID{pointing_number}det{det}", data=bsp)
